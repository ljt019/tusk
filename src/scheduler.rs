use crate::cache::{CacheStats, PrefixState};
use crate::cuda::{cuda_check, ffi};
use crate::engine::{ElephantEngine, EngineInfo, PreparedRequest, SuffixBranch};
use crate::schema::{SystemOneRequest, SystemOneResponse};
use anyhow::{Result, anyhow};
use parking_lot::Mutex;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::{mpsc, oneshot};
use tracing::{error, info};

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
    let (gpu_free_bytes, gpu_total_bytes) = crate::cuda::mem_info().unwrap_or((0, 0));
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
                if let Err(e) = cuda_check(
                    unsafe { ffi::cudaSetDevice(device_id) },
                    "cudaSetDevice(worker)",
                ) {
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

/// A prepared request whose prefix state is resident on the GPU.
struct Resolved {
    prep: PreparedRequest,
    reply: Reply,
    prefix: Arc<PrefixState>,
    cache_hit: bool,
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

    // 2. Prefill unique prefixes into a group until the next one would not fit in free VRAM,
    //    then run that group's suffixes and reply, releasing its prefix states before
    //    continuing. Prefix states held by a running group cannot be evicted, so without this
    //    a batch of long, distinct prefixes exhausts VRAM even when each request fits alone.
    let mut group: Vec<Resolved> = Vec::new();
    for key in key_order {
        let sharers = by_key.remove(&key).expect("key recorded above");
        let prefix_len = sharers[0].0.prefix_ids.len();
        let suffix_tokens = |p: &PreparedRequest| p.suffixes.iter().map(Vec::len).sum::<usize>();
        let group_suffix_tokens: usize =
            group.iter().map(|r| suffix_tokens(&r.prep)).sum::<usize>()
                + sharers.iter().map(|(p, _)| suffix_tokens(p)).sum::<usize>();
        let suffix_chunk_tokens = group_suffix_tokens.min(max_batch_suffix_tokens);
        if !group.is_empty() && !engine.prefix_fits(&key, prefix_len, suffix_chunk_tokens) {
            run_group(engine, std::mem::take(&mut group), max_batch_suffix_tokens);
        }

        let mut resolved = engine.get_or_prefill_prefix(&sharers[0].0);
        if resolved.is_err() && !group.is_empty() {
            // The estimate was optimistic: finish the current group to free its prefixes, retry.
            run_group(engine, std::mem::take(&mut group), max_batch_suffix_tokens);
            resolved = engine.get_or_prefill_prefix(&sharers[0].0);
        }
        match resolved {
            Ok((prefix, hit)) => {
                for (i, (prep, reply)) in sharers.into_iter().enumerate() {
                    group.push(Resolved {
                        prep,
                        reply,
                        prefix: prefix.clone(),
                        // Later sharers reuse the state prefilled for the first one.
                        cache_hit: hit || i > 0,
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
    if !group.is_empty() {
        run_group(engine, group, max_batch_suffix_tokens);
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
            if end > cursor && (sequential || tok_sum + l > max_batch_suffix_tokens) {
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
