use crate::cache::CacheStats;
use crate::engine::{ElephantEngine, EngineInfo, PreparedRequest, SuffixBranch};
use crate::schema::{SystemOneRequest, SystemOneResponse};
use anyhow::{Result, anyhow};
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
    Stats {
        reply: oneshot::Sender<CacheStats>,
    },
}

/// Async continuous-batching handle to the dedicated GPU worker thread.
/// Coalesces concurrent requests, deduplicates identical prefixes in-flight, and packs all
/// branches across queued requests into a SINGLE ragged GPU forward pass.
#[derive(Clone)]
pub struct BatchScheduler {
    tx: mpsc::Sender<WorkerMsg>,
    pub info: Arc<EngineInfo>,
}

impl BatchScheduler {
    pub fn spawn(
        mut engine: ElephantEngine,
        max_batch_requests: usize,
        max_batch_suffix_tokens: usize,
    ) -> Self {
        let info = Arc::new(engine.info.clone());
        let (tx, mut rx) = mpsc::channel::<WorkerMsg>(256);

        std::thread::Builder::new()
            .name("tusk-gpu-worker".to_string())
            .spawn(move || {
                info!(
                    "GPU continuous batcher started (max_batch_requests={max_batch_requests}, \
                     max_batch_suffix_tokens={max_batch_suffix_tokens})"
                );
                while let Some(first) = rx.blocking_recv() {
                    let mut decide_batch = Vec::new();
                    match first {
                        WorkerMsg::Stats { reply } => {
                            let _ = reply.send(engine.cache_stats());
                            continue;
                        }
                        WorkerMsg::Decide {
                            req,
                            debias,
                            debug,
                            reply,
                        } => decide_batch.push((req, debias, debug, reply)),
                    }

                    // Non-blocking drain of any concurrent requests already queued
                    while decide_batch.len() < max_batch_requests {
                        match rx.try_recv() {
                            Ok(WorkerMsg::Stats { reply }) => {
                                let _ = reply.send(engine.cache_stats());
                            }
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
                }
            })
            .expect("failed to spawn tusk GPU worker thread");

        Self { tx, info }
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

    pub async fn cache_stats(&self) -> Result<CacheStats> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(WorkerMsg::Stats { reply: reply_tx })
            .await
            .map_err(|_| anyhow!("GPU worker shut down"))?;
        reply_rx
            .await
            .map_err(|_| anyhow!("GPU worker dropped stats channel"))
    }
}

fn run_coalesced_batch(
    engine: &mut ElephantEngine,
    items: Vec<(
        SystemOneRequest,
        usize,
        bool,
        oneshot::Sender<Result<(SystemOneResponse, Value)>>,
    )>,
    max_batch_suffix_tokens: usize,
) {
    // 1. Prepare every request independently; immediately return validation/media errors
    let mut prepared: Vec<(
        PreparedRequest,
        oneshot::Sender<Result<(SystemOneResponse, Value)>>,
    )> = Vec::with_capacity(items.len());
    for (req, debias, debug, reply) in items {
        match engine.prepare_request(req, debias, debug) {
            Ok(p) => prepared.push((p, reply)),
            Err(e) => {
                let _ = reply.send(Err(e));
            }
        }
    }
    if prepared.is_empty() {
        return;
    }

    let t_fwd = Instant::now();

    // 2. Resolve/prefill unique prefixes once (deduplicating identical states across concurrent requests!)
    let mut resolved_prefixes = Vec::with_capacity(prepared.len());
    let mut in_batch_prefixes: HashMap<[u8; 32], (Arc<crate::cache::PrefixState>, bool)> =
        HashMap::new();

    let mut active = Vec::with_capacity(prepared.len());
    for (prep, reply) in prepared {
        if let Some((st, _)) = in_batch_prefixes.get(&prep.cache_key) {
            resolved_prefixes.push((st.clone(), true));
            active.push((prep, reply));
            continue;
        }
        match engine.get_or_prefill_prefix(&prep) {
            Ok((st, hit)) => {
                in_batch_prefixes.insert(prep.cache_key, (st.clone(), hit));
                resolved_prefixes.push((st, hit));
                active.push((prep, reply));
            }
            Err(e) => {
                error!("prefix prefill failed: {e:#}");
                let _ = reply.send(Err(e));
            }
        }
    }
    if active.is_empty() {
        return;
    }

    // 3. Pack branches into suffix micro-batches bounded by `max_batch_suffix_tokens`
    let mut all_branches: Vec<SuffixBranch> = Vec::new();
    let mut req_slices: Vec<(usize, usize)> = Vec::with_capacity(active.len());
    let mut any_debug = false;

    for ((prep, _), (pstate, _)) in active.iter().zip(resolved_prefixes.iter()) {
        let start = all_branches.len();
        any_debug |= prep.debug;
        for (suf, r) in prep.suffixes.iter().zip(prep.rendered.iter()) {
            all_branches.push(SuffixBranch {
                prefix: pstate.clone(),
                suffix_ids: suf.clone(),
                n_slots: r.n_slots,
            });
        }
        req_slices.push((start, all_branches.len()));
    }

    // Execute packed ragged suffix chunks
    let mut all_logits: Vec<Vec<f64>> = Vec::with_capacity(all_branches.len());
    let mut all_hidden: Option<Vec<Vec<f32>>> = if any_debug {
        Some(Vec::with_capacity(all_branches.len()))
    } else {
        None
    };

    let mut cursor = 0usize;
    let mut batch_err: Option<anyhow::Error> = None;
    while cursor < all_branches.len() {
        let mut end = cursor;
        let mut tok_sum = 0usize;
        while end < all_branches.len() {
            let l = all_branches[end].suffix_ids.len();
            if end > cursor && tok_sum + l > max_batch_suffix_tokens {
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
                batch_err = Some(e);
                break;
            }
        }
        cursor = end;
    }

    let forward_s = t_fwd.elapsed().as_secs_f64();

    if let Some(err) = batch_err {
        let msg = format!("{err:#}");
        for (_, reply) in active {
            let _ = reply.send(Err(anyhow!("{msg}")));
        }
        return;
    }

    // 4. Assemble and dispatch each request's typed SystemOneResponse
    for (((prep, reply), (_, cache_hit)), (s, e)) in active
        .into_iter()
        .zip(resolved_prefixes.into_iter())
        .zip(req_slices.into_iter())
    {
        let h_slice = all_hidden.as_deref().map(|v| &v[s..e]);
        let res = engine.assemble_response(&prep, &all_logits[s..e], h_slice, cache_hit, forward_s);
        let _ = reply.send(res);
    }
}
