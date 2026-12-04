use crate::cache::{CacheStats, PrefixState};

use crate::engine::{
    ElephantEngine, EngineInfo, MAX_MICROBATCH_BRANCHES, PrefillBatchOutcome, PreparedRequest,
    SuffixBranch,
};
use crate::schema::{SystemOneRequest, SystemOneResponse};
use anyhow::{Result, anyhow};
use parking_lot::Mutex;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::{mpsc, oneshot};
use tracing::{error, info, warn};

enum WorkerMsg {
    Decide {
        req: SystemOneRequest,
        debias: usize,
        debug: bool,
        reply: oneshot::Sender<Result<(SystemOneResponse, Value)>>,
    },
}

/// Snapshot taken on the GPU worker thread (CUDA's current device is per-thread) after every
/// batch, so `/health` and `/metrics` never wait behind a running batch.
#[derive(Debug, Clone, Copy)]
pub struct WorkerStats {
    pub cache: CacheStats,
    pub gpu_free_bytes: usize,
    pub gpu_total_bytes: usize,
}

fn worker_stats(engine: &ElephantEngine) -> WorkerStats {
    let (gpu_free_bytes, gpu_total_bytes) =
        crate::gpu::mem_info_raw().unwrap_or((0, engine.gpu.total_bytes));
    WorkerStats {
        cache: engine.cache_stats(),
        gpu_free_bytes,
        gpu_total_bytes,
    }
}

const QUEUE_CAPACITY: usize = 256;

/// Async continuous-batching handle to the dedicated GPU worker thread.
/// Coalesces concurrent requests, deduplicates identical prefixes in-flight, and packs all
/// branches across queued requests into a SINGLE ragged GPU forward pass.
#[derive(Clone)]
pub struct BatchScheduler {
    tx: mpsc::Sender<WorkerMsg>,
    pub info: Arc<EngineInfo>,
    stats: Arc<Mutex<WorkerStats>>,
}

impl BatchScheduler {
    pub fn spawn(
        mut engine: ElephantEngine,
        max_batch_requests: usize,
        max_batch_suffix_tokens: usize,
    ) -> Self {
        let info = Arc::new(engine.info.clone());
        let (tx, mut rx) = mpsc::channel::<WorkerMsg>(QUEUE_CAPACITY);
        // Taken on the loading thread, which has the engine's device selected.
        let stats = Arc::new(Mutex::new(worker_stats(&engine)));
        let worker_snapshot = stats.clone();

        std::thread::Builder::new()
            .name("tusk-gpu-worker".to_string())
            .spawn(move || {
                // The current CUDA device is per-thread and defaults to 0; select the engine's.
                let device_id = engine.gpu.device_id;
                if let Err(e) = crate::gpu::context() {
                    error!("GPU worker could not select device {device_id}: {e:#}");
                    return;
                }
                info!(
                    "GPU continuous batcher started (max_batch_requests={max_batch_requests}, \
                     max_batch_suffix_tokens={max_batch_suffix_tokens})"
                );
                while let Some(first) = rx.blocking_recv() {
                    let mut decide_batch = Vec::new();
                    let WorkerMsg::Decide {
                        req,
                        debias,
                        debug,
                        reply,
                    } = first;
                    decide_batch.push((req, debias, debug, reply));

                    // Non-blocking drain of any concurrent requests already queued
                    while decide_batch.len() < max_batch_requests {
                        match rx.try_recv() {
                            Ok(WorkerMsg::Decide {
                                req,
                                debias,
                                debug,
                                reply,
                            }) => decide_batch.push((req, debias, debug, reply)),
                            Err(_) => break,
                        }
                    }

                    run_coalesced_batch(&mut engine, decide_batch, max_batch_suffix_tokens);
                    *worker_snapshot.lock() = worker_stats(&engine);
                }
            })
            .expect("failed to spawn tusk GPU worker thread");

        Self { tx, info, stats }
    }

    pub async fn decide(
        &self,
        req: SystemOneRequest,
        debias: usize,
        debug: bool,
    ) -> Result<(SystemOneResponse, Value)> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(WorkerMsg::Decide {
                req,
                debias,
                debug,
                reply: reply_tx,
            })
            .await
            .map_err(|_| anyhow!("GPU worker shut down"))?;
        reply_rx
            .await
            .map_err(|_| anyhow!("GPU worker dropped reply channel"))?
    }

    /// Messages queued for the GPU worker and not yet picked up.
    pub fn queue_depth(&self) -> usize {
        self.tx.max_capacity() - self.tx.capacity()
    }

    pub async fn cache_stats(&self) -> Result<CacheStats> {
        Ok(self.worker_stats().await?.cache)
    }

    /// Latest worker snapshot; an error once the worker thread has exited (inference unavailable).
    pub async fn worker_stats(&self) -> Result<WorkerStats> {
        if self.tx.is_closed() {
            return Err(anyhow!("GPU worker shut down"));
        }
        Ok(*self.stats.lock())
    }
}

type Reply = oneshot::Sender<Result<(SystemOneResponse, Value)>>;
type Sharers = Vec<(PreparedRequest, Reply)>;

/// A prepared request whose prefix state is resident on the GPU.
struct Resolved {
    prep: PreparedRequest,
    reply: Reply,
    prefix: Arc<PrefixState>,
    cache_hit: bool,
}

#[derive(Debug, PartialEq, Eq)]
enum ColdStep {
    /// Prefill one cold prefix solo. `flush_before` is set for long prefixes (`len > prefill_cap`)
    /// so already-resolved shorter requests reply and release their slab pins before a long
    /// prefill begins.
    Solo { key: [u8; 32], flush_before: bool },
    /// Pack 2+ short non-empty cold prefixes (sum <= `prefill_cap`) into one ragged prefill pass.
    Packed(Vec<[u8; 32]>),
}

/// Orders unique cold prefixes shortest-first (stable, preserving arrival order on ties) and packs
/// consecutive short non-empty prefixes whose lengths sum to `<= prefill_cap` (up to
/// `max_prefill_batch`). Because every item in a coalesced batch completes before the scheduler
/// drains the next batch, shortest-first ordering eliminates intra-batch head-of-line blocking and
/// prevents long documents from fragmenting short packed batches without starving long requests
/// across batches.
fn plan_cold_steps(
    mut cold: Vec<([u8; 32], usize)>,
    prefill_cap: usize,
    max_prefill_batch: usize,
) -> Vec<ColdStep> {
    cold.sort_by_key(|&(_, len)| len);

    let mut steps = Vec::new();
    let mut cursor = 0usize;
    while cursor < cold.len() {
        let mut end = cursor;
        let mut tok_sum = 0usize;
        while end < cold.len() {
            let p_len = cold[end].1;
            if end > cursor
                && (p_len == 0
                    || tok_sum == 0
                    || tok_sum + p_len > prefill_cap
                    || end - cursor >= max_prefill_batch)
            {
                break;
            }
            tok_sum += p_len;
            end += 1;
            if p_len == 0 || tok_sum >= prefill_cap {
                break;
            }
        }

        if end - cursor == 1 {
            let (key, p_len) = cold[cursor];
            steps.push(ColdStep::Solo {
                key,
                flush_before: p_len > prefill_cap,
            });
        } else {
            steps.push(ColdStep::Packed(
                cold[cursor..end].iter().map(|&(k, _)| k).collect(),
            ));
        }
        cursor = end;
    }
    steps
}

fn run_coalesced_batch(
    engine: &mut ElephantEngine,
    items: Vec<(SystemOneRequest, usize, bool, Reply)>,
    max_batch_suffix_tokens: usize,
) {
    // 1. Prepare every request independently; immediately return validation/media errors.
    //    Requests sharing a prefix are grouped so they always run together (one prefill).
    let mut key_order: Vec<[u8; 32]> = Vec::new();
    let mut by_key: HashMap<[u8; 32], Vec<(PreparedRequest, Reply)>> = HashMap::new();
    for (req, debias, debug, reply) in items {
        match engine.prepare_request(req, debias, debug) {
            Ok(p) => {
                let sharers = by_key.entry(p.cache_key).or_default();
                if sharers.is_empty() {
                    key_order.push(p.cache_key);
                }
                sharers.push((p, reply));
            }
            Err(e) => {
                let _ = reply.send(Err(e));
            }
        }
    }

    // 2. Pin all cache hits immediately so subsequent cold reservations cannot evict them, then
    //    answer them right away before any cold prefill runs. This avoids holding ~15 ms warm
    //    replies behind cold documents and releases their slab pins before cold prefills allocate.
    let mut group: Vec<Resolved> = Vec::new();
    let mut cold_keys: Vec<[u8; 32]> = Vec::new();
    for key in key_order {
        if let Some(prefix) = engine.try_get_cached_prefix(&key) {
            let sharers = by_key.remove(&key).expect("key recorded above");
            for (prep, reply) in sharers {
                group.push(Resolved {
                    prep,
                    reply,
                    prefix: prefix.clone(),
                    cache_hit: true,
                });
            }
        } else {
            cold_keys.push(key);
        }
    }
    if !group.is_empty() {
        run_group(engine, std::mem::take(&mut group), max_batch_suffix_tokens);
    }

    // 3. Prefill cold prefixes shortest-first: pack consecutive short cold prefixes
    //    (sum <= prefill_cap) into a single ragged forward pass, while long prefixes
    //    (> prefill_cap) flush any already-resolved shorter requests before running solo via the
    //    untouched single-prefix path. Also flush `group` whenever slab space is needed to avoid
    //    exhausting VRAM on held pins.
    let prefill_cap = engine.prefill_batch_token_cap();
    let max_prefill_batch = if engine.fork_sequential() {
        1
    } else {
        engine.max_prefill_batch_size()
    };

    let cold_with_lens: Vec<([u8; 32], usize)> = cold_keys
        .into_iter()
        .map(|k| (k, by_key[&k][0].0.prefix_ids.len()))
        .collect();

    for step in plan_cold_steps(cold_with_lens, prefill_cap, max_prefill_batch) {
        match step {
            ColdStep::Solo { key, flush_before } => {
                if flush_before && !group.is_empty() {
                    run_group(engine, std::mem::take(&mut group), max_batch_suffix_tokens);
                }
                let sharers = by_key.remove(&key).expect("key recorded above");
                prefill_solo_key(engine, key, sharers, &mut group, max_batch_suffix_tokens);
            }
            ColdStep::Packed(keys) => {
                let chunk: Vec<([u8; 32], Sharers)> = keys
                    .into_iter()
                    .map(|k| (k, by_key.remove(&k).expect("key recorded above")))
                    .collect();
                let preps: Vec<&PreparedRequest> = chunk.iter().map(|(_, s)| &s[0].0).collect();

                let mut outcome = engine.prefill_cold_prefixes(&preps);
                if matches!(outcome, Ok(PrefillBatchOutcome::NeedSpace)) && !group.is_empty() {
                    run_group(engine, std::mem::take(&mut group), max_batch_suffix_tokens);
                    outcome = engine.prefill_cold_prefixes(&preps);
                }

                match outcome {
                    Ok(PrefillBatchOutcome::Ready(prefixes)) => {
                        for ((_, sharers), prefix) in chunk.into_iter().zip(prefixes) {
                            for (i, (prep, reply)) in sharers.into_iter().enumerate() {
                                group.push(Resolved {
                                    prep,
                                    reply,
                                    prefix: prefix.clone(),
                                    cache_hit: i > 0,
                                });
                            }
                        }
                    }
                    Ok(PrefillBatchOutcome::NeedSpace) => {
                        // Combined batch spans exceeded slab even when empty; fall back solo.
                        for (key, sharers) in chunk {
                            prefill_solo_key(
                                engine,
                                key,
                                sharers,
                                &mut group,
                                max_batch_suffix_tokens,
                            );
                        }
                    }
                    Err(e) => {
                        // Isolate errors per prefix so one bad request cannot fail its batch neighbors.
                        warn!("ragged prefix batch failed ({e:#}); retrying prefixes individually");
                        for (key, sharers) in chunk {
                            prefill_solo_key(
                                engine,
                                key,
                                sharers,
                                &mut group,
                                max_batch_suffix_tokens,
                            );
                        }
                    }
                }
            }
        }
    }

    if !group.is_empty() {
        run_group(engine, group, max_batch_suffix_tokens);
    }
}

fn prefill_solo_key(
    engine: &mut ElephantEngine,
    key: [u8; 32],
    sharers: Vec<(PreparedRequest, Reply)>,
    group: &mut Vec<Resolved>,
    max_batch_suffix_tokens: usize,
) {
    let prefix_len = sharers[0].0.prefix_ids.len();
    if !group.is_empty() && !engine.prefix_fits(&key, prefix_len) {
        run_group(engine, std::mem::take(group), max_batch_suffix_tokens);
    }

    let mut resolved = engine.prefill_cold_prefix(&sharers[0].0);
    if resolved.is_err() && !group.is_empty() {
        // The estimate was optimistic: finish the current group to free its prefixes, retry.
        run_group(engine, std::mem::take(group), max_batch_suffix_tokens);
        resolved = engine.prefill_cold_prefix(&sharers[0].0);
    }
    match resolved {
        Ok(prefix) => {
            for (i, (prep, reply)) in sharers.into_iter().enumerate() {
                group.push(Resolved {
                    prep,
                    reply,
                    prefix: prefix.clone(),
                    // Later sharers reuse the state prefilled for the first one.
                    cache_hit: i > 0,
                });
            }
        }
        Err(e) => {
            error!("prefix prefill failed: {e:#}");
            let msg = format!("{e:#}");
            for (_, reply) in sharers {
                let _ = reply.send(Err(anyhow!("{msg}")));
            }
        }
    }
}

/// Runs every branch of a group of resident-prefix requests in ragged suffix micro-batches
/// bounded by `max_batch_suffix_tokens`, then replies to each request.
fn run_group(engine: &mut ElephantEngine, group: Vec<Resolved>, max_batch_suffix_tokens: usize) {
    let t_fwd = Instant::now();

    let mut all_branches: Vec<SuffixBranch> = Vec::new();
    let mut req_slices: Vec<(usize, usize)> = Vec::with_capacity(group.len());
    let mut any_debug = false;
    for r in &group {
        let start = all_branches.len();
        any_debug |= r.prep.debug;
        for (suf, rq) in r.prep.suffixes.iter().zip(r.prep.rendered.iter()) {
            all_branches.push(SuffixBranch {
                prefix: r.prefix.clone(),
                suffix_ids: suf.clone(),
                n_slots: rq.n_slots,
            });
        }
        req_slices.push((start, all_branches.len()));
    }

    let mut all_logits: Vec<Vec<f64>> = Vec::with_capacity(all_branches.len());
    let mut all_hidden: Option<Vec<Vec<f32>>> = if any_debug {
        Some(Vec::with_capacity(all_branches.len()))
    } else {
        None
    };

    let sequential = engine.fork_sequential();
    let mut cursor = 0usize;
    while cursor < all_branches.len() {
        let mut end = cursor;
        let mut tok_sum = 0usize;
        while end < all_branches.len() {
            let l = all_branches[end].suffix_ids.len();
            if end > cursor
                && (sequential
                    || tok_sum + l > max_batch_suffix_tokens
                    || end - cursor >= MAX_MICROBATCH_BRANCHES)
            {
                break;
            }
            tok_sum += l;
            end += 1;
        }
        match engine.run_suffixes_batch(&all_branches[cursor..end], any_debug) {
            Ok((logits, hidden_opt)) => {
                all_logits.extend(logits);
                if let (Some(dst), Some(src)) = (all_hidden.as_mut(), hidden_opt) {
                    dst.extend(src);
                }
            }
            Err(e) => {
                error!("suffix batch forward failed: {e:#}");
                let msg = format!("{e:#}");
                for r in group {
                    let _ = r.reply.send(Err(anyhow!("{msg}")));
                }
                return;
            }
        }
        cursor = end;
    }
    let forward_s = t_fwd.elapsed().as_secs_f64();
    for (r, (s, e)) in group.into_iter().zip(req_slices) {
        let h_slice = all_hidden.as_deref().map(|v| &v[s..e]);
        let res =
            engine.assemble_response(&r.prep, &all_logits[s..e], h_slice, r.cache_hit, forward_s);
        let _ = r.reply.send(res);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(id: u8) -> [u8; 32] {
        let mut k = [0u8; 32];
        k[0] = id;
        k
    }

    #[test]
    fn cold_steps_sort_shortest_first_pack_shorts_and_flush_before_longs() {
        let steps = plan_cold_steps(
            vec![
                (key(1), 6000),
                (key(2), 300),
                (key(3), 8000),
                (key(4), 200),
                (key(5), 400),
            ],
            1024,
            8,
        );
        assert_eq!(
            steps,
            vec![
                ColdStep::Packed(vec![key(4), key(2), key(5)]),
                ColdStep::Solo {
                    key: key(1),
                    flush_before: true,
                },
                ColdStep::Solo {
                    key: key(3),
                    flush_before: true,
                },
            ]
        );
    }

    #[test]
    fn cold_steps_preserve_arrival_order_on_equal_lengths() {
        let steps = plan_cold_steps(
            vec![(key(10), 400), (key(20), 400), (key(30), 400)],
            1024,
            8,
        );
        assert_eq!(
            steps,
            vec![
                ColdStep::Packed(vec![key(10), key(20)]),
                // Leftover short prefix does not flush so its suffix coalesces with the first two.
                ColdStep::Solo {
                    key: key(30),
                    flush_before: false,
                },
            ]
        );
    }

    #[test]
    fn cold_steps_isolate_zero_length_prefixes_first() {
        let steps = plan_cold_steps(
            vec![(key(1), 5000), (key(2), 0), (key(3), 100), (key(4), 150)],
            1024,
            8,
        );
        assert_eq!(
            steps,
            vec![
                ColdStep::Solo {
                    key: key(2),
                    flush_before: false,
                },
                ColdStep::Packed(vec![key(3), key(4)]),
                ColdStep::Solo {
                    key: key(1),
                    flush_before: true,
                },
            ]
        );
    }

    #[test]
    fn cold_steps_respect_max_prefill_batch_and_sequential_mode() {
        let capped = plan_cold_steps(
            vec![(key(1), 100), (key(2), 100), (key(3), 100), (key(4), 100)],
            1024,
            2,
        );
        assert_eq!(
            capped,
            vec![
                ColdStep::Packed(vec![key(1), key(2)]),
                ColdStep::Packed(vec![key(3), key(4)]),
            ]
        );

        let seq = plan_cold_steps(vec![(key(1), 4000), (key(2), 200)], 1024, 1);
        assert_eq!(
            seq,
            vec![
                ColdStep::Solo {
                    key: key(2),
                    flush_before: false,
                },
                ColdStep::Solo {
                    key: key(1),
                    flush_before: true,
                },
            ]
        );
    }
}
