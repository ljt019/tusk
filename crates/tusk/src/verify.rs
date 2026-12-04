use crate::engine::{ElephantEngine, PrefillBatchOutcome, SuffixBranch};
use crate::schema::{Answer, MediaItem, NoulCriteria, Question, SystemOneRequest};
use anyhow::{Context, Result, bail};
use base64::Engine as _;
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::io::Cursor;
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OracleCase {
    pub name: String,
    pub request: SystemOneRequest,
    #[serde(default = "default_debias")]
    pub debias: usize,
    /// Per rendered branch slot logits from the reference implementation (PyTorch / transformers / qev)
    #[serde(default)]
    pub expected_slot_logits: Vec<Vec<f64>>,
    /// Optional expected top-level answer map
    #[serde(default)]
    pub expected_answers: Option<IndexMap<String, Answer>>,
}

fn default_debias() -> usize {
    1
}

/// Generates an in-memory PNG solid-color image encoded as base64 data URI for multimodal self-tests.
pub fn make_solid_png_data_uri(width: u32, height: u32, rgb: [u8; 3]) -> Result<String> {
    let mut img = image::RgbImage::new(width, height);
    for px in img.pixels_mut() {
        *px = image::Rgb(rgb);
    }
    let mut bytes = Vec::new();
    img.write_to(&mut Cursor::new(&mut bytes), image::ImageFormat::Png)?;
    let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
    Ok(format!("data:image/png;base64,{b64}"))
}

pub(crate) fn sample_text_request() -> SystemOneRequest {
    let mut questions = IndexMap::new();
    questions.insert(
        "refund_needed".to_string(),
        Question::Noul {
            instructions: Some(json!("Does the customer explicitly ask for a refund?")),
            criteria: Some(NoulCriteria {
                r#true: Some(json!("The customer asks for their money back or a refund.")),
                r#false: Some(json!("The customer is not asking for a refund.")),
            }),
        },
    );
    let mut route_crit = IndexMap::new();
    route_crit.insert(
        "billing".to_string(),
        json!("Charges, invoices, refunds, or payment methods"),
    );
    route_crit.insert(
        "technical".to_string(),
        json!("Bugs, crashes, login failures, or API errors"),
    );
    route_crit.insert(
        "shipping".to_string(),
        json!("Delivery delays, tracking, or damaged packages"),
    );
    route_crit.insert(
        "other".to_string(),
        json!("General inquiry not covered above"),
    );
    questions.insert(
        "route".to_string(),
        Question::Choice {
            instructions: Some(json!("Which support team should handle this ticket?")),
            criteria: route_crit,
        },
    );
    questions.insert(
        "urgency".to_string(),
        Question::Score {
            instructions: Some(json!("How urgent is the customer's issue?")),
            criteria: vec![
                json!("Low urgency, casual question"),
                json!("Moderate urgency, normal support timeline"),
                json!("High urgency, customer blocked or frustrated about money"),
            ],
        },
    );
    SystemOneRequest {
        state: json!({
            "channel": "support_chat",
            "customer_message": "Hi, my card was charged twice for invoice #4821 this morning ($199 x 2). Please refund the duplicate charge right away!"
        }),
        model: "elephant-1".to_string(),
        questions,
        media: None,
    }
}

fn sample_large_choice_request(num_options: usize) -> SystemOneRequest {
    let mut crit = IndexMap::with_capacity(num_options);
    for i in 0..num_options {
        let name = if i == 27 {
            "duplicate_charge_refund".to_string()
        } else {
            format!("category_{i:02}")
        };
        let desc = if i == 27 {
            "Customer was billed twice and wants a refund for the duplicate charge".to_string()
        } else {
            format!("Unrelated internal workflow category number {i}")
        };
        crit.insert(name, json!(desc));
    }
    let mut questions = IndexMap::new();
    questions.insert(
        "fine_route".to_string(),
        Question::Choice {
            instructions: Some(json!("Pick the single best ticket category.")),
            criteria: crit,
        },
    );
    SystemOneRequest {
        state: json!(
            "My credit card was billed twice for the same subscription and I need the duplicate charge refunded."
        ),
        model: "elephant-1".to_string(),
        questions,
        media: None,
    }
}

fn extract_slot_logits_from_meta(meta: &Value) -> Vec<(String, Vec<Vec<f64>>)> {
    let mut out = Vec::new();
    if let Some(diag) = meta.get("diagnostics").and_then(|v| v.as_object()) {
        for (qid, obj) in diag {
            if let Some(arr) = obj.get("slot_logits").and_then(|v| v.as_array()) {
                let mut rows = Vec::new();
                for row in arr {
                    if let Some(nums) = row.as_array() {
                        rows.push(nums.iter().filter_map(|x| x.as_f64()).collect());
                    }
                }
                out.push((qid.clone(), rows));
            }
        }
    }
    out
}

pub fn run_verify(
    engine: &mut ElephantEngine,
    oracle_path: Option<&Path>,
    max_logit_tol: f64,
    max_prob_tol: f64,
) -> Result<()> {
    println!("=== tusk verify ===");
    // Every check runs even after an earlier one fails, so the oracle table is always printed;
    // the combined failures are reported at the end.
    let mut failed: Vec<String> = Vec::new();
    let mut fail = |msg: String| {
        println!("  FAILED: {msg}");
        failed.push(msg);
    };
    println!(
        "Engine: sm_{} | quant={} | attention={} | cpu_embed={} | vision={} | resident={:.3} GiB",
        engine.info.sm_code,
        engine.info.quant_mode,
        engine.info.attention,
        engine.info.cpu_embed,
        engine.info.multimodal,
        engine.info.resident_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
    );

    // 1. Cold vs Warm prefix cache determinism (exact 0.0 diff)
    println!(
        "\n[1/4] Prefix cache cold vs warm determinism (3 questions: noul + choice + score)..."
    );
    let req = sample_text_request();
    let (resp_cold, meta_cold) = engine.decide(req.clone(), 1, true)?;
    let (_resp_warm, meta_warm) = engine.decide(req.clone(), 1, true)?;
    let hit_cold = meta_cold["prefix_cache_hit"].as_bool().unwrap_or(false);
    let hit_warm = meta_warm["prefix_cache_hit"].as_bool().unwrap_or(false);
    if hit_cold {
        println!("  note: first call was already a cache hit");
    }
    if engine.prefix_cache.stats().max_bytes > 0 && !hit_warm {
        fail("expected second identical request to hit prefix cache, got miss".to_string());
    }
    let logits_cold = extract_slot_logits_from_meta(&meta_cold);
    let logits_warm = extract_slot_logits_from_meta(&meta_warm);
    let mut max_cache_diff = 0.0_f64;
    for ((_, rows_c), (_, rows_w)) in logits_cold.iter().zip(logits_warm.iter()) {
        for (rc, rw) in rows_c.iter().zip(rows_w.iter()) {
            for (&a, &b) in rc.iter().zip(rw.iter()) {
                max_cache_diff = max_cache_diff.max((a - b).abs());
            }
        }
    }
    println!(
        "  cold answers: {}",
        serde_json::to_string(&resp_cold.answers)?
    );
    println!(
        "  allowed_token_mass: refund={:.4}, route={:.4}, urgency={:.4}",
        meta_cold["diagnostics"]["refund_needed"]["allowed_token_mass"]
            .as_f64()
            .unwrap_or(f64::NAN),
        meta_cold["diagnostics"]["route"]["allowed_token_mass"]
            .as_f64()
            .unwrap_or(f64::NAN),
        meta_cold["diagnostics"]["urgency"]["allowed_token_mass"]
            .as_f64()
            .unwrap_or(f64::NAN),
    );
    println!(
        "  cold vs warm max |Δlogit| = {:.3e} (cache_hit_warm={hit_warm})",
        max_cache_diff
    );
    if max_cache_diff > 1e-6 {
        fail(format!(
            "prefix cache cold vs warm mismatch: {max_cache_diff}"
        ));
    }

    // 2. Ragged multi-branch batching vs single-branch equivalence
    println!("\n[2/4] Ragged multi-branch batching vs single-branch equivalence...");
    let prep = engine.prepare_request(req.clone(), 1, false)?;
    let (pstate, _) = engine.get_or_prefill_prefix(&prep)?;
    let all_branches: Vec<SuffixBranch> = prep
        .suffixes
        .iter()
        .zip(prep.rendered.iter())
        .map(|(s, r)| SuffixBranch {
            prefix: pstate.clone(),
            suffix_ids: s.clone(),
            n_slots: r.n_slots,
        })
        .collect();
    let (batched_logits, _) = engine.run_suffixes_batch(&all_branches, false)?;
    let mut max_batch_diff = 0.0_f64;
    for (bi, br) in all_branches.iter().enumerate() {
        let single = [SuffixBranch {
            prefix: br.prefix.clone(),
            suffix_ids: br.suffix_ids.clone(),
            n_slots: br.n_slots,
        }];
        let (solo_logits, _) = engine.run_suffixes_batch(&single, false)?;
        let mut br_diff = 0.0_f64;
        for (&a, &b) in batched_logits[bi].iter().zip(solo_logits[0].iter()) {
            br_diff = br_diff.max((a - b).abs());
        }
        println!(
            "  branch {bi} (len={:3}): max|Δlogit|={:.4e} | packed={:?} | solo={:?}",
            br.suffix_ids.len(),
            br_diff,
            batched_logits[bi],
            solo_logits[0]
        );
        max_batch_diff = max_batch_diff.max(br_diff);
    }
    println!(
        "  packed(3) vs solo(1) max |Δlogit| = {:.3e}",
        max_batch_diff
    );
    if max_batch_diff > 5e-2 {
        fail(format!(
            "ragged multi-branch batching diverged from solo forward: {max_batch_diff}"
        ));
    }

    // 2b. Ragged multi-prefix prefill vs solo prefix prefill equivalence (3 distinct unequal states)
    {
        let mut preps = Vec::with_capacity(3);
        let states = [
            json!({"id": "ragged_p0", "msg": "Quick billing question about invoice #101."}),
            json!({"id": "ragged_p1", "msg": "My package was supposed to arrive last Tuesday and the tracking link shows it stuck in Memphis for five days. Can someone check what happened?"}),
            json!({"id": "ragged_p2", "msg": "API returns HTTP 500 when uploading a 4MB JSON payload with nested UTF-8 keys."}),
        ];
        for st in states {
            let mut r = req.clone();
            r.state = st;
            preps.push(engine.prepare_request(r, 1, false)?);
        }
        let prep_refs: Vec<_> = preps.iter().collect();
        let batched_prefixes = match engine.prefill_cold_prefixes(&prep_refs)? {
            PrefillBatchOutcome::Ready(ps) => ps,
            PrefillBatchOutcome::NeedSpace => {
                bail!("ragged multi-prefix verify could not reserve 3 small prefixes");
            }
        };
        let mut batched_prefill_logits = Vec::with_capacity(3);
        for (p, pstate) in preps.iter().zip(batched_prefixes.iter()) {
            let brs = p.branches(pstate);
            let (l, _) = engine.run_branches(&brs, false)?;
            batched_prefill_logits.push(l);
        }
        drop(batched_prefixes);
        engine.prefix_cache.reset();

        let mut max_prefix_batch_diff = 0.0_f64;
        for (pi, p) in preps.iter().enumerate() {
            let solo_pstate = engine.prefill_cold_prefix(p)?;
            let brs = p.branches(&solo_pstate);
            let (solo_l, _) = engine.run_branches(&brs, false)?;
            for (row_b, row_s) in batched_prefill_logits[pi].iter().zip(solo_l.iter()) {
                for (&a, &b) in row_b.iter().zip(row_s.iter()) {
                    max_prefix_batch_diff = max_prefix_batch_diff.max((a - b).abs());
                }
            }
        }
        println!(
            "  ragged multi-prefix(3) vs solo(1) max |Δlogit| = {:.3e}",
            max_prefix_batch_diff
        );
        if max_prefix_batch_diff > 5e-2 {
            fail(format!(
                "ragged multi-prefix prefill diverged from solo prefill: {max_prefix_batch_diff}"
            ));
        }
    }

    // 3. Debiasing & two-letter slots (>26 options: A..Z + AA..AD)
    println!("\n[3/4] Two-letter slots (30 options: A..AD) + cyclic debiasing...");
    let req30 = sample_large_choice_request(30);
    let (resp30, meta30) = engine.decide(req30, 2, true)?;
    let mass30 = meta30["diagnostics"]["fine_route"]["allowed_token_mass"]
        .as_f64()
        .unwrap_or(f64::NAN);
    if let Some(Answer::Choice {
        choice, confidence, ..
    }) = resp30.answers.get("fine_route")
    {
        println!(
            "  30-way debias=2 -> choice={choice:?}, confidence={confidence:.4}, allowed_mass={mass30:.4}"
        );
    }

    // 4. Multimodal image smoke + cache hit determinism
    if engine.info.multimodal {
        println!("\n[4/4] Multimodal ViT + 3D M-RoPE smoke & cache determinism...");
        let red_png = make_solid_png_data_uri(224, 224, [235, 25, 25])?;
        let mut color_crit = IndexMap::new();
        color_crit.insert(
            "red".to_string(),
            json!("The image is predominantly bright red"),
        );
        color_crit.insert(
            "blue".to_string(),
            json!("The image is predominantly bright blue"),
        );
        color_crit.insert(
            "green".to_string(),
            json!("The image is predominantly bright green"),
        );
        let mut qs = IndexMap::new();
        qs.insert(
            "color".to_string(),
            Question::Choice {
                instructions: Some(json!("What color is the solid square shown in the image?")),
                criteria: color_crit,
            },
        );
        let mm_req = SystemOneRequest {
            state: json!({"prompt": "Look at <image:1> and identify its color."}),
            model: "elephant-1".to_string(),
            questions: qs,
            media: Some(vec![MediaItem::Image {
                path: None,
                url: None,
                data: Some(red_png),
            }]),
        };
        let (mm_cold, mm_meta_cold) = engine.decide(mm_req.clone(), 1, true)?;
        let (mm_warm, mm_meta_warm) = engine.decide(mm_req, 1, true)?;
        let mm_lc = extract_slot_logits_from_meta(&mm_meta_cold);
        let mm_lw = extract_slot_logits_from_meta(&mm_meta_warm);
        let mut mm_diff = 0.0_f64;
        for ((_, rc), (_, rw)) in mm_lc.iter().zip(mm_lw.iter()) {
            for (a, b) in rc.iter().zip(rw.iter()) {
                for (&x, &y) in a.iter().zip(b.iter()) {
                    mm_diff = mm_diff.max((x - y).abs());
                }
            }
        }
        println!(
            "  red 224x224 -> answer={} | prefix_tokens={} | cache_hit_warm={} | max |Δlogit|={:.3e}",
            serde_json::to_string(&mm_cold.answers["color"])?,
            mm_meta_cold["prefix_tokens"],
            mm_meta_warm["prefix_cache_hit"],
            mm_diff
        );
        let _ = mm_warm;
        if mm_diff > 1e-6 {
            fail(format!(
                "multimodal prefix cache cold vs warm mismatch: {mm_diff}"
            ));
        }
    } else {
        println!("\n[4/4] Multimodal skipped (--no-vision).");
    }

    // 5. Optional oracle parity verification
    if let Some(path) = oracle_path {
        println!(
            "\n[Oracle] Checking reference parity against {}...",
            path.display()
        );
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read oracle file {}", path.display()))?;
        let cases: Vec<OracleCase> = serde_json::from_str(&text)
            .with_context(|| format!("failed to parse oracle JSON {}", path.display()))?;

        let mut worst_logit_err = 0.0_f64;
        let mut worst_prob_err = 0.0_f64;
        let mut failures = 0usize;

        for case in &cases {
            let prep = engine.prepare_request(case.request.clone(), case.debias, false)?;
            let (pstate, _) = engine.get_or_prefill_prefix(&prep)?;
            let branches: Vec<SuffixBranch> = prep
                .suffixes
                .iter()
                .zip(prep.rendered.iter())
                .map(|(s, r)| SuffixBranch {
                    prefix: pstate.clone(),
                    suffix_ids: s.clone(),
                    n_slots: r.n_slots,
                })
                .collect();
            let (got_logits, _) = engine.run_suffixes_batch(&branches, false)?;
            let (got_resp, _) = engine.assemble_response(&prep, &got_logits, None, false, 0.0)?;

            let mut case_logit_err = 0.0_f64;
            let mut case_prob_err = 0.0_f64;
            let mut argmax_match = true;

            if !case.expected_slot_logits.is_empty() {
                if case.expected_slot_logits.len() != got_logits.len() {
                    bail!(
                        "oracle case {:?}: branch count mismatch (got {}, expected {})",
                        case.name,
                        got_logits.len(),
                        case.expected_slot_logits.len()
                    );
                }
                for (got, exp) in got_logits.iter().zip(case.expected_slot_logits.iter()) {
                    let g_prob = crate::schema::softmax(got, 1.0);
                    let e_prob = crate::schema::softmax(exp, 1.0);
                    for (&a, &b) in got.iter().zip(exp.iter()) {
                        case_logit_err = case_logit_err.max((a - b).abs());
                    }
                    for (&a, &b) in g_prob.iter().zip(e_prob.iter()) {
                        case_prob_err = case_prob_err.max((a - b).abs());
                    }
                    let ga = argmax(got);
                    let ea = argmax(exp);
                    if ga != ea {
                        argmax_match = false;
                    }
                }
            }

            if let Some(exp_ans) = &case.expected_answers {
                for (qid, ea) in exp_ans {
                    if let Some(ga) = got_resp.answers.get(qid) {
                        case_prob_err = case_prob_err.max(answer_prob_diff(ga, ea));
                    }
                }
            }

            worst_logit_err = worst_logit_err.max(case_logit_err);
            worst_prob_err = worst_prob_err.max(case_prob_err);

            let ok =
                case_logit_err <= max_logit_tol && case_prob_err <= max_prob_tol && argmax_match;
            if !ok {
                failures += 1;
            }
            println!(
                "  [{}] {:<28} max|Δlogit|={:.4}  max|Δprob|={:.4}  argmax_ok={}",
                if ok { "PASS" } else { "FAIL" },
                case.name,
                case_logit_err,
                case_prob_err,
                argmax_match
            );
        }

        println!(
            "Oracle summary: {} cases | worst |Δlogit|={:.4} (tol={:.4}) | worst |Δprob|={:.4} (tol={:.4})",
            cases.len(),
            worst_logit_err,
            max_logit_tol,
            worst_prob_err,
            max_prob_tol
        );
        if failures > 0 {
            fail(format!(
                "{failures} oracle parity case(s) exceeded tolerance"
            ));
        }
    }

    if !failed.is_empty() {
        bail!(
            "{} verify check(s) failed:\n  {}",
            failed.len(),
            failed.join("\n  ")
        );
    }
    println!("\nAll verify checks PASSED.");
    Ok(())
}

fn argmax(xs: &[f64]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f64::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

fn answer_prob_diff(a: &Answer, b: &Answer) -> f64 {
    match (a, b) {
        (Answer::Noul { noul: x }, Answer::Noul { noul: y }) => (x - y).abs(),
        (
            Answer::Choice {
                probabilities: pa, ..
            },
            Answer::Choice {
                probabilities: pb, ..
            },
        )
        | (
            Answer::Score {
                probabilities: pa, ..
            },
            Answer::Score {
                probabilities: pb, ..
            },
        ) => {
            let mut m = 0.0_f64;
            for (k, &va) in pa {
                if let Some(&vb) = pb.get(k) {
                    m = m.max((va - vb).abs());
                }
            }
            m
        }
        _ => 1.0,
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((p / 100.0) * ((sorted.len() - 1) as f64)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn build_synthetic_state(target_words: usize) -> Value {
    let sentence = "Customer account #91827 reported duplicate billing on invoice #4821 after upgrading their enterprise seat bundle on Tuesday morning and requested confirmation of credit reversal. ";
    let repeats = (target_words / 24).max(1);
    let mut s = String::with_capacity(sentence.len() * repeats);
    for i in 0..repeats {
        s.push_str(&format!("[log {i:03}] "));
        s.push_str(sentence);
    }
    json!({ "ticket_history": s })
}

fn build_n_questions(n: usize) -> IndexMap<String, Question> {
    let mut qs = IndexMap::with_capacity(n);
    for i in 0..n {
        if i % 3 == 0 {
            qs.insert(
                format!("q_noul_{i}"),
                Question::Noul {
                    instructions: Some(json!(format!(
                        "Check #{i}: Is the customer requesting a refund?"
                    ))),
                    criteria: None,
                },
            );
        } else if i % 3 == 1 {
            let mut crit = IndexMap::new();
            crit.insert("billing".to_string(), json!("Billing or refund issue"));
            crit.insert("tech".to_string(), json!("Technical issue"));
            crit.insert("sales".to_string(), json!("Sales inquiry"));
            crit.insert("other".to_string(), json!("Other"));
            qs.insert(
                format!("q_choice_{i}"),
                Question::Choice {
                    instructions: Some(json!(format!("Check #{i}: Route this ticket."))),
                    criteria: crit,
                },
            );
        } else {
            qs.insert(
                format!("q_score_{i}"),
                Question::Score {
                    instructions: Some(json!(format!("Check #{i}: Rate customer urgency."))),
                    criteria: vec![json!("low"), json!("medium"), json!("high")],
                },
            );
        }
    }
    qs
}

pub fn run_bench(
    engine: &mut ElephantEngine,
    iters: usize,
    warmup: usize,
    with_vision: bool,
) -> Result<()> {
    println!("=== tusk bench ===");
    println!(
        "GPU: sm_{} ({} SMs) | quant={} | fp8_outer_vec={} | cpu_embed={} | attn={} | resident={:.3} GiB",
        engine.info.sm_code,
        engine.gpu.sm_count,
        engine.info.quant_mode,
        engine.info.fp8_outer_vec,
        engine.info.cpu_embed,
        engine.info.attention,
        engine.info.resident_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
    );
    println!("Iterations: warmup={warmup}, timed={iters}\n");

    // 1. Cold prefix prefill scaling across prefix sizes
    println!("--- Cold Prefix Prefill + 1 Question ---");
    for words in [80usize, 350, 1200] {
        let mut req = SystemOneRequest {
            state: build_synthetic_state(words),
            model: "elephant-1".to_string(),
            questions: build_n_questions(1),
            media: None,
        };
        let prep_probe = engine.prepare_request(req.clone(), 1, false)?;
        let p_tok = prep_probe.prefix_ids.len();
        let s_tok = prep_probe.suffixes[0].len();

        for _ in 0..warmup {
            // Vary state slightly to force cold prefill without polluting cache
            req.state = json!({"v": rand_tag(), "body": build_synthetic_state(words)});
            let _ = engine.decide(req.clone(), 1, false)?;
        }
        let mut ms = Vec::with_capacity(iters);
        for i in 0..iters {
            req.state = json!({"run": i, "body": build_synthetic_state(words)});
            let t0 = Instant::now();
            let _ = engine.decide(req.clone(), 1, false)?;
            ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p50 = percentile(&ms, 50.0);
        let p95 = percentile(&ms, 95.0);
        let tok_s = ((p_tok + s_tok) as f64) / (p50 / 1000.0);
        println!(
            "  prefix={p_tok:4} tok, suffix={s_tok:3} tok | p50={p50:7.2} ms | p95={p95:7.2} ms | {:.0} tok/s",
            tok_s
        );
    }

    // 2. Warm prefix cache multi-question suffix scaling (1, 4, 8, 16 questions)
    println!("\n--- Warm Prefix Cache (512-tok shared state) Ragged Multi-Question Scaling ---");
    let shared_state = build_synthetic_state(350);
    for nq in [1usize, 4, 8, 16] {
        let req = SystemOneRequest {
            state: shared_state.clone(),
            model: "elephant-1".to_string(),
            questions: build_n_questions(nq),
            media: None,
        };
        // Prime prefix cache
        let (_, meta0) = engine.decide(req.clone(), 1, false)?;
        let p_tok = meta0["prefix_tokens"].as_u64().unwrap_or(0);
        for _ in 0..warmup {
            let _ = engine.decide(req.clone(), 1, false)?;
        }
        let mut ms = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            let _ = engine.decide(req.clone(), 1, false)?;
            ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p50 = percentile(&ms, 50.0);
        let p95 = percentile(&ms, 95.0);
        let q_per_s = (nq as f64) / (p50 / 1000.0);
        println!(
            "  prefix={p_tok:4} tok (HIT), questions={nq:2} | p50={p50:7.2} ms | p95={p95:7.2} ms | {q_per_s:6.1} questions/s"
        );
    }

    // 3. Multimodal benchmark (if enabled & loaded)
    if with_vision && engine.info.multimodal {
        println!("\n--- Multimodal (512x512 PNG + 1 Question) ---");
        let img_uri = make_solid_png_data_uri(512, 512, [40, 120, 210])?;
        let mm_req = SystemOneRequest {
            state: json!({"prompt": "Analyze image <image:1> for customer support routing."}),
            model: "elephant-1".to_string(),
            questions: build_n_questions(1),
            media: Some(vec![MediaItem::Image {
                path: None,
                url: None,
                data: Some(img_uri.clone()),
            }]),
        };

        // Cold multimodal
        let mut cold_ms = Vec::with_capacity(iters.min(5).max(1));
        let mut p_tok_mm = 0u64;
        for i in 0..iters.min(5).max(1) {
            let mut r = mm_req.clone();
            r.state =
                json!({"id": i, "prompt": "Analyze image <image:1> for customer support routing."});
            let t0 = Instant::now();
            let (_, m) = engine.decide(r, 1, false)?;
            cold_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            p_tok_mm = m["prefix_tokens"].as_u64().unwrap_or(0);
        }
        cold_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());

        // Warm multimodal (cache hit)
        let _ = engine.decide(mm_req.clone(), 1, false)?;
        let mut warm_ms = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            let _ = engine.decide(mm_req.clone(), 1, false)?;
            warm_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        warm_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());

        println!(
            "  512x512 (prefix={p_tok_mm} tok) | cold p50={:.2} ms | warm-cache p50={:.2} ms",
            percentile(&cold_ms, 50.0),
            percentile(&warm_ms, 50.0)
        );
    }

    Ok(())
}

fn rand_tag() -> u64 {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
mod gpu_tests {
    #![allow(unused_mut)]
    use crate::cuda::attention::{self, SuffixIn};
    use crate::cuda::gdn::{self, ConvOut, RecurrenceFinalState, RecurrenceIn};
    use crate::cuda::norm::{self, QuantOut};
    use crate::cuda::rope::{self, QkvPrepShape};
    use crate::cuda::{
        CublasContext, CudaSlice, Pod, PrefixLens, PtrPacker, SeqLensBuf, Stream, TokToBranch,
        gemm_w8a8, init_device, mlp, new_stream, quant, read,
    };
    use crate::weights::QuantMode;
    use half::bf16;

    /// A device copy of `data`.
    fn up<T: Pod>(stream: &Stream, data: &[T]) -> CudaSlice<T> {
        crate::cuda::upload(stream, data).unwrap()
    }

    /// `len` zeroed device elements.
    fn zeros<T: Pod>(stream: &Stream, len: usize) -> CudaSlice<T> {
        crate::cuda::alloc_zeros(stream, len).unwrap()
    }

    fn f32_to_bf16_vec(xs: &[f32]) -> Vec<bf16> {
        xs.iter().map(|&v| bf16::from_f32(v)).collect()
    }

    fn bf16_to_f32_vec(xs: &[bf16]) -> Vec<f32> {
        xs.iter().map(|&v| v.to_f32()).collect()
    }

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let u = ((s >> 40) as f32) / ((1u32 << 24) as f32); // [0, 1)
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    }

    #[test]
    fn test_gpu_quant_and_cublaslt_unaligned_m() {
        let gpu = init_device(0).expect("CUDA device 0 required for GPU tests");
        let stream = new_stream().unwrap();
        let cublas = CublasContext::new(0).unwrap();

        let n = 256usize;
        let k = 512usize;
        let w_f32 = det_vec(n * k, 11, 0.5);
        let w_bf16 = f32_to_bf16_vec(&w_f32);
        let mut d_w_bf16 = up(&stream, &w_bf16);

        // Quantize weights to INT8
        let mut d_w_i8 = zeros::<u8>(&stream, n * k);
        let mut d_sw_i8 = zeros::<f32>(&stream, n);
        quant::hadamard_quantize_rows_int8(
            d_w_bf16.as_view(),
            d_w_i8.as_view_mut(),
            d_sw_i8.as_view_mut(),
            n,
            n,
            k,
            &stream,
        )
        .expect("quantize_rows_int8");

        // Test arbitrary unaligned M values: 1, 3, 7, 16, 33
        for m in [1usize, 3, 7, 16, 33] {
            let x_f32 = det_vec(m * k, 100 + m as u64, 0.8);
            let x_bf16 = f32_to_bf16_vec(&x_f32);
            let mut d_x_bf16 = up(&stream, &x_bf16);
            let mut d_y_bf16 = zeros::<bf16>(&stream, m * n);

            // BF16 GEMM reference
            let rc = cublas.gemm_bf16(
                d_x_bf16.as_view(),
                d_w_bf16.as_view(),
                d_y_bf16.as_view_mut(),
                m,
                n,
                k,
                &stream,
            );
            rc.unwrap_or_else(|e| panic!("BF16 GEMM failed for M={m}: {e:#}"));

            // INT8 W8A8 GEMM (test both unpadded m_cap=m and pre-padded zero-copy m_cap=align16(m)!)
            let m_pad = (m + 15) & !15;
            let mut d_x_i8 = zeros::<u8>(&stream, m_pad * k);
            let mut d_sx_i8 = zeros::<f32>(&stream, m_pad);
            let mut d_y_i8 = zeros::<bf16>(&stream, m_pad * n);
            quant::hadamard_quantize_rows_int8(
                d_x_bf16.as_view(),
                d_x_i8.as_view_mut(),
                d_sx_i8.as_view_mut(),
                m,
                m_pad,
                k,
                &stream,
            )
            .expect("quantize_tokens_int8");
            let rc2 = cublas.gemm_w8a8(
                QuantMode::Int8,
                (d_x_i8.as_view(), d_sx_i8.as_view()),
                (d_w_i8.as_view(), d_sw_i8.as_view()),
                d_y_i8.as_view_mut(),
                m,
                m_pad,
                n,
                k,
                &stream,
            );
            rc2.unwrap_or_else(|e| panic!("INT8 W8A8 GEMM failed for M={m}: {e:#}"));

            stream.synchronize().unwrap();

            let mut h_bf16 = vec![bf16::ZERO; m * n];
            let mut h_i8 = vec![bf16::ZERO; m * n];
            read(&stream, d_y_bf16.as_view(), &mut h_bf16).unwrap();
            read(&stream, d_y_i8.as_view(), &mut h_i8).unwrap();

            // Check against CPU fp64 reference
            let x_b = bf16_to_f32_vec(&x_bf16);
            let w_b = bf16_to_f32_vec(&w_bf16);
            let mut max_bf16_err = 0.0_f64;
            let mut max_i8_err = 0.0_f64;
            for r in 0..m {
                for c in 0..n {
                    let mut acc = 0.0_f64;
                    for kk in 0..k {
                        acc += (x_b[r * k + kk] as f64) * (w_b[c * k + kk] as f64);
                    }
                    let gb = h_bf16[r * n + c].to_f32() as f64;
                    let gi = h_i8[r * n + c].to_f32() as f64;
                    max_bf16_err = max_bf16_err.max((gb - acc).abs());
                    max_i8_err = max_i8_err.max((gi - acc).abs());
                }
            }
            assert!(
                max_bf16_err < 0.08,
                "BF16 GEMM error too large for M={m}: {max_bf16_err}"
            );
            assert!(
                max_i8_err < 0.25,
                "INT8 W8A8 GEMM error too large for M={m}: {max_i8_err}"
            );

            // If Ada/Blackwell (sm >= 89), also test FP8 W8A8!
            if gpu.supports_native_fp8() {
                let mut d_w_fp8 = zeros::<u8>(&stream, n * k);
                let mut d_sw_fp8 = zeros::<f32>(&stream, n);
                let mut d_x_fp8 = zeros::<u8>(&stream, m_pad * k);
                let mut d_sx_fp8 = zeros::<f32>(&stream, m_pad);
                let mut d_y_fp8 = zeros::<bf16>(&stream, m_pad * n);
                quant::quantize_rows_fp8(
                    d_w_bf16.as_view(),
                    d_w_fp8.as_view_mut(),
                    d_sw_fp8.as_view_mut(),
                    n,
                    k,
                    &stream,
                )
                .expect("quantize_rows_fp8");
                quant::quantize_tokens_fp8(
                    d_x_bf16.as_view(),
                    d_x_fp8.as_view_mut(),
                    d_sx_fp8.as_view_mut(),
                    m,
                    m_pad,
                    k,
                    &stream,
                )
                .expect("quantize_tokens_fp8");
                let rc3 = cublas.gemm_w8a8(
                    QuantMode::Fp8,
                    (d_x_fp8.as_view(), d_sx_fp8.as_view()),
                    (d_w_fp8.as_view(), d_sw_fp8.as_view()),
                    d_y_fp8.as_view_mut(),
                    m,
                    m_pad,
                    n,
                    k,
                    &stream,
                );
                rc3.unwrap_or_else(|e| panic!("FP8 W8A8 GEMM (zero-copy) failed for M={m}: {e:#}"));
                // Also verify unpadded M_cap = M fallback path produces bit-identical output!
                let mut d_y_fp8_unpad = zeros::<bf16>(&stream, m * n);
                let rc4 = cublas.gemm_w8a8(
                    QuantMode::Fp8,
                    (d_x_fp8.as_view(), d_sx_fp8.as_view()),
                    (d_w_fp8.as_view(), d_sw_fp8.as_view()),
                    d_y_fp8_unpad.as_view_mut(),
                    m,
                    m,
                    n,
                    k,
                    &stream,
                );
                rc4.unwrap_or_else(|e| {
                    panic!("FP8 W8A8 GEMM (unpadded fallback) failed for M={m}: {e:#}")
                });
                stream.synchronize().unwrap();
                let mut h_fp8_a = vec![bf16::ZERO; m * n];
                let mut h_fp8_b = vec![bf16::ZERO; m * n];
                read(&stream, d_y_fp8.as_view(), &mut h_fp8_a).unwrap();
                read(&stream, d_y_fp8_unpad.as_view(), &mut h_fp8_b).unwrap();
                assert_eq!(
                    h_fp8_a, h_fp8_b,
                    "FP8 zero-copy vs unpadded mismatch for M={m}"
                );
                let mut h_fp8 = vec![bf16::ZERO; m * n];
                read(&stream, d_y_fp8.as_view(), &mut h_fp8).unwrap();
                let mut max_fp8_err = 0.0_f64;
                for idx in 0..(m * n) {
                    let diff = (h_fp8[idx].to_f32() - h_bf16[idx].to_f32()).abs() as f64;
                    max_fp8_err = max_fp8_err.max(diff);
                }
                assert!(
                    max_fp8_err < 0.6,
                    "FP8 W8A8 GEMM error too large for M={m}: {max_fp8_err}"
                );
            }
        }
    }

    #[test]
    fn test_gpu_rmsnorm_zc_and_gated() {
        let _ = init_device(0).unwrap();
        let stream = new_stream().unwrap();

        let m = 5usize;
        let h = 512usize;
        let eps = 1e-6_f32;
        let res = f32_to_bf16_vec(&det_vec(m * h, 1, 1.0));
        let delta = f32_to_bf16_vec(&det_vec(m * h, 2, 0.5));
        let w = f32_to_bf16_vec(&det_vec(h, 3, 0.2));

        let mut d_res = up(&stream, &res);
        let mut d_delta = up(&stream, &delta);
        let mut d_w = up(&stream, &w);
        let mut d_out = zeros::<bf16>(&stream, m * h);

        norm::rmsnorm_zc_fused(
            d_res.as_view_mut(),
            Some(d_delta.as_view()),
            d_w.as_view(),
            Some(d_out.as_view_mut()),
            None,
            m,
            m,
            h,
            eps,
            &stream,
        )
        .expect("rmsnorm_zc_fused");
        stream.synchronize().unwrap();
        let mut got = vec![bf16::ZERO; m * h];
        read(&stream, d_out.as_view(), &mut got).unwrap();

        for r in 0..m {
            let mut ss = 0.0_f64;
            let mut sum_row = vec![0.0_f64; h];
            for c in 0..h {
                let v = (res[r * h + c].to_f32() + delta[r * h + c].to_f32()) as f64;
                sum_row[c] = v;
                ss += v * v;
            }
            let rstd = 1.0 / (ss / (h as f64) + eps as f64).sqrt();
            for c in 0..h {
                let exp = sum_row[c] * rstd * (1.0 + w[c].to_f32() as f64);
                let g = got[r * h + c].to_f32() as f64;
                assert!(
                    (g - exp).abs() < 2e-2,
                    "rmsnorm_zc mismatch at ({r},{c}): got={g} exp={exp}"
                );
            }
        }

        // Now test GDN gated RMSNorm: plain weight * SiLU(z) (NOT 1 + w!)
        let vh = 4usize;
        let hd = 128usize;
        let x = f32_to_bf16_vec(&det_vec(m * vh * hd, 4, 1.0));
        let z = f32_to_bf16_vec(&det_vec(m * vh * hd, 5, 1.0));
        let gw = f32_to_bf16_vec(&det_vec(hd, 6, 0.5));
        let mut d_x = up(&stream, &x);
        let mut d_z = up(&stream, &z);
        let mut d_gw = up(&stream, &gw);
        let mut d_gout = zeros::<bf16>(&stream, m * vh * hd);

        norm::rmsnorm_gated_quant(
            d_x.as_view(),
            d_z.as_view(),
            d_gw.as_view(),
            Some(d_gout.as_view_mut()),
            None,
            m,
            m,
            vh,
            hd,
            eps,
            &stream,
        )
        .expect("rmsnorm_gated_quant");
        stream.synchronize().unwrap();
        let mut ggot = vec![bf16::ZERO; m * vh * hd];
        read(&stream, d_gout.as_view(), &mut ggot).unwrap();

        for r in 0..m {
            for hi in 0..vh {
                let base = (r * vh + hi) * hd;
                let mut ss = 0.0_f64;
                for c in 0..hd {
                    let xv = x[base + c].to_f32() as f64;
                    ss += xv * xv;
                }
                let rstd = 1.0 / (ss / (hd as f64) + eps as f64).sqrt();
                for c in 0..hd {
                    let xv = x[base + c].to_f32() as f64;
                    let zv = z[base + c].to_f32() as f64;
                    let silu = zv / (1.0 + (-zv).exp());
                    let exp = xv * rstd * (gw[c].to_f32() as f64) * silu;
                    let g = ggot[base + c].to_f32() as f64;
                    assert!(
                        (g - exp).abs() < 2e-2,
                        "rmsnorm_gated mismatch: got={g} exp={exp}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_gpu_gdn_prefix_plus_suffix_equals_full_sequence() {
        let _ = init_device(0).unwrap();
        let stream = new_stream().unwrap();

        let p_len = 13usize;
        let s_len = 9usize;
        let total = p_len + s_len;
        let kh = 2usize;
        let vh = 4usize;
        let kd = kh * 128;
        let vd = vh * 128;
        let cd = 2 * kd + vd;

        let qkvz_all = f32_to_bf16_vec(&det_vec(total * (cd + vd), 21, 0.4));
        let conv_w = f32_to_bf16_vec(&det_vec(cd * 4, 22, 0.3));
        let a_all = f32_to_bf16_vec(&det_vec(total * vh, 23, 0.4));
        let b_all = f32_to_bf16_vec(&det_vec(total * vh, 24, 0.4));
        let a_log = f32_to_bf16_vec(&det_vec(vh, 25, 0.5));
        let dt_bias = f32_to_bf16_vec(&det_vec(vh, 26, 0.2));

        let mut d_conv_w = up(&stream, &conv_w);
        let mut d_a_log = up(&stream, &a_log);
        let mut d_dt_bias = up(&stream, &dt_bias);

        // --- Path A: Full sequence [0 .. P+S) ---
        let mut d_qkvz_full = up(&stream, &qkvz_all);
        let mut d_a_full = up(&stream, &a_all);
        let mut d_b_full = up(&stream, &b_all);
        let mut d_conv_st_full = zeros::<bf16>(&stream, cd * 3);
        let mut d_q_full = zeros::<bf16>(&stream, total * kd);
        let mut d_k_full = zeros::<bf16>(&stream, total * kd);
        let mut d_v_full = zeros::<bf16>(&stream, total * vd);
        let mut d_z_full = zeros::<bf16>(&stream, total * vd);
        let d_cu_full = SeqLensBuf::upload(&stream, &[0i32, total as i32]).unwrap();
        let mut d_out_full = zeros::<bf16>(&stream, total * vd);

        gdn::gdn_conv1d_prefix(
            d_qkvz_full.as_view(),
            d_conv_w.as_view(),
            Some(d_conv_st_full.as_view_mut()),
            ConvOut {
                q: d_q_full.as_view_mut(),
                k: d_k_full.as_view_mut(),
                v: d_v_full.as_view_mut(),
                z: d_z_full.as_view_mut(),
            },
            total,
            kd,
            vd,
            &stream,
        )
        .expect("gdn_conv_full");
        gdn::gdn_recurrence(
            RecurrenceIn {
                q: d_q_full.as_view(),
                k: d_k_full.as_view(),
                v: d_v_full.as_view(),
                a_proj: d_a_full.as_view(),
                b_proj: d_b_full.as_view(),
                a_log: d_a_log.as_view(),
                dt_bias: d_dt_bias.as_view(),
            },
            &d_cu_full.as_view(),
            None,
            RecurrenceFinalState::None,
            d_out_full.as_view_mut(),
            kh,
            vh,
            &stream,
        )
        .expect("gdn_rec_full");

        // --- Path B: Split Prefix [0..P) -> cached conv_state + rec_state -> Ragged Suffix [P..P+S) ---
        let mut d_qkvz_p = up(&stream, &qkvz_all[..p_len * (cd + vd)]);
        let mut d_a_p = up(&stream, &a_all[..p_len * vh]);
        let mut d_b_p = up(&stream, &b_all[..p_len * vh]);
        let mut d_conv_st_p = zeros::<bf16>(&stream, cd * 3);
        let mut d_rec_st_p = zeros::<f32>(&stream, vh * 128 * 128);
        let mut d_q_p = zeros::<bf16>(&stream, p_len * kd);
        let mut d_k_p = zeros::<bf16>(&stream, p_len * kd);
        let mut d_v_p = zeros::<bf16>(&stream, p_len * vd);
        let mut d_z_p = zeros::<bf16>(&stream, p_len * vd);
        let d_cu_p = SeqLensBuf::upload(&stream, &[0i32, p_len as i32]).unwrap();
        let mut d_out_p = zeros::<bf16>(&stream, p_len * vd);

        let mut d_qkvz_s = up(&stream, &qkvz_all[p_len * (cd + vd)..]);
        let mut d_a_s = up(&stream, &a_all[p_len * vh..]);
        let mut d_b_s = up(&stream, &b_all[p_len * vh..]);
        let mut d_q_s = zeros::<bf16>(&stream, s_len * kd);
        let mut d_k_s = zeros::<bf16>(&stream, s_len * kd);
        let mut d_v_s = zeros::<bf16>(&stream, s_len * vd);
        let mut d_z_s = zeros::<bf16>(&stream, s_len * vd);
        let cu_s = [0i32, s_len as i32];
        let d_cu_s = SeqLensBuf::upload(&stream, &cu_s).unwrap();
        let mut d_t2b_buf = zeros::<i32>(&stream, s_len);
        let d_t2b =
            TokToBranch::write_into(&stream, &mut d_t2b_buf, &cu_s, &vec![0i32; s_len]).unwrap();
        let mut d_out_s = zeros::<bf16>(&stream, s_len * vd);

        gdn::gdn_conv1d_prefix(
            d_qkvz_p.as_view(),
            d_conv_w.as_view(),
            Some(d_conv_st_p.as_view_mut()),
            ConvOut {
                q: d_q_p.as_view_mut(),
                k: d_k_p.as_view_mut(),
                v: d_v_p.as_view_mut(),
                z: d_z_p.as_view_mut(),
            },
            p_len,
            kd,
            vd,
            &stream,
        )
        .expect("gdn_conv_p");
        gdn::gdn_recurrence(
            RecurrenceIn {
                q: d_q_p.as_view(),
                k: d_k_p.as_view(),
                v: d_v_p.as_view(),
                a_proj: d_a_p.as_view(),
                b_proj: d_b_p.as_view(),
                a_log: d_a_log.as_view(),
                dt_bias: d_dt_bias.as_view(),
            },
            &d_cu_p.as_view(),
            None,
            RecurrenceFinalState::Contiguous(d_rec_st_p.as_view_mut()),
            d_out_p.as_view_mut(),
            kh,
            vh,
            &stream,
        )
        .expect("gdn_rec_p");
        let mut ptr_buf = zeros::<u64>(&stream, 2);
        let mut packer = PtrPacker::with_capacity(2);
        let conv_slot = packer.push_fixed([d_conv_st_p.as_view()], cd * 3).unwrap();
        let rec_slot = packer
            .push_fixed([d_rec_st_p.as_view()], vh * 128 * 128)
            .unwrap();
        let packed = packer.write_into(&stream, &mut ptr_buf).unwrap();
        gdn::gdn_conv1d_suffix_ragged(
            d_qkvz_s.as_view(),
            d_conv_w.as_view(),
            &d_cu_s.as_view(),
            &d_t2b,
            packed.get(conv_slot),
            ConvOut {
                q: d_q_s.as_view_mut(),
                k: d_k_s.as_view_mut(),
                v: d_v_s.as_view_mut(),
                z: d_z_s.as_view_mut(),
            },
            kd,
            vd,
            &stream,
        )
        .expect("gdn_conv_s");
        gdn::gdn_recurrence(
            RecurrenceIn {
                q: d_q_s.as_view(),
                k: d_k_s.as_view(),
                v: d_v_s.as_view(),
                a_proj: d_a_s.as_view(),
                b_proj: d_b_s.as_view(),
                a_log: d_a_log.as_view(),
                dt_bias: d_dt_bias.as_view(),
            },
            &d_cu_s.as_view(),
            Some(packed.get(rec_slot)),
            RecurrenceFinalState::None,
            d_out_s.as_view_mut(),
            kh,
            vh,
            &stream,
        )
        .expect("gdn_rec_s");
        stream.synchronize().unwrap();

        let mut h_full = vec![bf16::ZERO; total * vd];
        let mut h_suf = vec![bf16::ZERO; s_len * vd];
        read(&stream, d_out_full.as_view(), &mut h_full).unwrap();
        read(&stream, d_out_s.as_view(), &mut h_suf).unwrap();

        let mut max_diff = 0.0_f32;
        for i in 0..(s_len * vd) {
            let a = h_full[p_len * vd + i].to_f32();
            let b = h_suf[i].to_f32();
            max_diff = max_diff.max((a - b).abs());
        }
        assert!(
            max_diff < 1e-4,
            "GDN split prefix+suffix vs full mismatch: {max_diff}"
        );
    }

    #[test]
    fn test_gpu_attn_block_bidirectional_splitkv_exact() {
        // 4:1 GQA takes the tensor-core kernels; 2:1 takes the generic fallbacks.
        attn_splitkv_vs_reference(8, 2);
        attn_splitkv_vs_reference(6, 3);
    }

    #[test]
    fn test_gpu_ragged_prefill_matches_solo() {
        let _ = init_device(0).unwrap();
        let stream = new_stream().unwrap();

        // Unequal prefix lengths including len=1 (< conv kernel width 4) and len=37 (> 32 KV tile).
        let lens = [1usize, 7, 37];
        let total: usize = lens.iter().sum();
        let mut cu = vec![0i32];
        let mut t2b = Vec::with_capacity(total);
        for (bi, &l) in lens.iter().enumerate() {
            t2b.resize(t2b.len() + l, bi as i32);
            cu.push(*cu.last().unwrap() + l as i32);
        }
        let d_cu = SeqLensBuf::upload(&stream, &cu).unwrap();
        let mut d_t2b_buf = zeros::<i32>(&stream, total);
        let d_t2b = TokToBranch::write_into(&stream, &mut d_t2b_buf, &cu, &t2b).unwrap();
        let plens_i32: Vec<i32> = lens.iter().map(|&l| l as i32).collect();
        let mut d_plens_buf = zeros::<i32>(&stream, lens.len());
        let d_plens = PrefixLens::write_into(&stream, &mut d_plens_buf, &plens_i32).unwrap();

        // 1. GDN conv1d_prefix_ragged + gdn_recurrence (Scattered) vs solo
        {
            let kh = 2usize;
            let vh = 4usize;
            let kd = kh * 128;
            let vd = vh * 128;
            let cd = 2 * kd + vd;
            let qkvz = f32_to_bf16_vec(&det_vec(total * (cd + vd), 101, 0.4));
            let conv_w = f32_to_bf16_vec(&det_vec(cd * 4, 102, 0.3));
            let a_proj = f32_to_bf16_vec(&det_vec(total * vh, 103, 0.4));
            let b_proj = f32_to_bf16_vec(&det_vec(total * vh, 104, 0.4));
            let a_log = f32_to_bf16_vec(&det_vec(vh, 105, 0.5));
            let dt_bias = f32_to_bf16_vec(&det_vec(vh, 106, 0.2));

            let d_qkvz = up(&stream, &qkvz);
            let d_conv_w = up(&stream, &conv_w);
            let d_a = up(&stream, &a_proj);
            let d_b = up(&stream, &b_proj);
            let d_a_log = up(&stream, &a_log);
            let d_dt_bias = up(&stream, &dt_bias);

            let mut d_q_rag = zeros::<bf16>(&stream, total * kd);
            let mut d_k_rag = zeros::<bf16>(&stream, total * kd);
            let mut d_v_rag = zeros::<bf16>(&stream, total * vd);
            let mut d_z_rag = zeros::<bf16>(&stream, total * vd);
            let mut d_out_rag = zeros::<bf16>(&stream, total * vd);
            let d_cs_rag: Vec<_> = (0..lens.len())
                .map(|_| zeros::<bf16>(&stream, cd * 3))
                .collect();
            let d_rs_rag: Vec<_> = (0..lens.len())
                .map(|_| zeros::<f32>(&stream, vh * 128 * 128))
                .collect();

            let mut ptr_buf = zeros::<u64>(&stream, 2 * lens.len());
            let mut packer = PtrPacker::with_capacity(2 * lens.len());
            let cs_slot = packer
                .push_fixed(d_cs_rag.iter().map(|b| b.as_view()), cd * 3)
                .unwrap();
            let rs_slot = packer
                .push_fixed(d_rs_rag.iter().map(|b| b.as_view()), vh * 128 * 128)
                .unwrap();
            let packed = packer.write_into(&stream, &mut ptr_buf).unwrap();

            gdn::gdn_conv1d_prefix_ragged(
                d_qkvz.as_view(),
                d_conv_w.as_view(),
                &d_cu.as_view(),
                &d_t2b,
                packed.get(cs_slot),
                ConvOut {
                    q: d_q_rag.as_view_mut(),
                    k: d_k_rag.as_view_mut(),
                    v: d_v_rag.as_view_mut(),
                    z: d_z_rag.as_view_mut(),
                },
                kd,
                vd,
                &stream,
            )
            .expect("gdn_conv1d_prefix_ragged");
            gdn::gdn_recurrence(
                RecurrenceIn {
                    q: d_q_rag.as_view(),
                    k: d_k_rag.as_view(),
                    v: d_v_rag.as_view(),
                    a_proj: d_a.as_view(),
                    b_proj: d_b.as_view(),
                    a_log: d_a_log.as_view(),
                    dt_bias: d_dt_bias.as_view(),
                },
                &d_cu.as_view(),
                None,
                RecurrenceFinalState::Scattered(packed.get(rs_slot)),
                d_out_rag.as_view_mut(),
                kh,
                vh,
                &stream,
            )
            .expect("gdn_recurrence scattered");
            stream.synchronize().unwrap();

            let mut h_out_rag = vec![bf16::ZERO; total * vd];
            let mut h_z_rag = vec![bf16::ZERO; total * vd];
            read(&stream, d_out_rag.as_view(), &mut h_out_rag).unwrap();
            read(&stream, d_z_rag.as_view(), &mut h_z_rag).unwrap();

            for (bi, &l) in lens.iter().enumerate() {
                let s = cu[bi] as usize;
                let mut d_q_s = zeros::<bf16>(&stream, l * kd);
                let mut d_k_s = zeros::<bf16>(&stream, l * kd);
                let mut d_v_s = zeros::<bf16>(&stream, l * vd);
                let mut d_z_s = zeros::<bf16>(&stream, l * vd);
                let mut d_cs_s = zeros::<bf16>(&stream, cd * 3);
                let mut d_rs_s = zeros::<f32>(&stream, vh * 128 * 128);
                let mut d_out_s = zeros::<bf16>(&stream, l * vd);
                let d_cu_s = SeqLensBuf::upload(&stream, &[0i32, l as i32]).unwrap();

                gdn::gdn_conv1d_prefix(
                    d_qkvz.slice(s * (cd + vd)..(s + l) * (cd + vd)),
                    d_conv_w.as_view(),
                    Some(d_cs_s.as_view_mut()),
                    ConvOut {
                        q: d_q_s.as_view_mut(),
                        k: d_k_s.as_view_mut(),
                        v: d_v_s.as_view_mut(),
                        z: d_z_s.as_view_mut(),
                    },
                    l,
                    kd,
                    vd,
                    &stream,
                )
                .unwrap();
                gdn::gdn_recurrence(
                    RecurrenceIn {
                        q: d_q_s.as_view(),
                        k: d_k_s.as_view(),
                        v: d_v_s.as_view(),
                        a_proj: d_a.slice(s * vh..(s + l) * vh),
                        b_proj: d_b.slice(s * vh..(s + l) * vh),
                        a_log: d_a_log.as_view(),
                        dt_bias: d_dt_bias.as_view(),
                    },
                    &d_cu_s.as_view(),
                    None,
                    RecurrenceFinalState::Contiguous(d_rs_s.as_view_mut()),
                    d_out_s.as_view_mut(),
                    kh,
                    vh,
                    &stream,
                )
                .unwrap();
                stream.synchronize().unwrap();

                let mut h_out_s = vec![bf16::ZERO; l * vd];
                let mut h_z_s = vec![bf16::ZERO; l * vd];
                let mut h_cs_s = vec![bf16::ZERO; cd * 3];
                let mut h_cs_r = vec![bf16::ZERO; cd * 3];
                let mut h_rs_s = vec![0.0f32; vh * 128 * 128];
                let mut h_rs_r = vec![0.0f32; vh * 128 * 128];
                read(&stream, d_out_s.as_view(), &mut h_out_s).unwrap();
                read(&stream, d_z_s.as_view(), &mut h_z_s).unwrap();
                read(&stream, d_cs_s.as_view(), &mut h_cs_s).unwrap();
                read(&stream, d_cs_rag[bi].as_view(), &mut h_cs_r).unwrap();
                read(&stream, d_rs_s.as_view(), &mut h_rs_s).unwrap();
                read(&stream, d_rs_rag[bi].as_view(), &mut h_rs_r).unwrap();

                assert_eq!(
                    h_out_rag[s * vd..(s + l) * vd],
                    h_out_s[..],
                    "GDN ragged output != solo for prefix {bi} (len={l})"
                );
                assert_eq!(
                    h_z_rag[s * vd..(s + l) * vd],
                    h_z_s[..],
                    "GDN ragged z != solo for prefix {bi}"
                );
                assert_eq!(
                    h_cs_r, h_cs_s,
                    "GDN ragged conv state != solo for prefix {bi}"
                );
                assert_eq!(
                    h_rs_r, h_rs_s,
                    "GDN ragged recurrent state != solo for prefix {bi}"
                );
            }
        }

        // 2. FullAttn QKV prep ragged + attn_prefill_d256_ragged across 4:1, 6:1, and 2:1 GQA
        let hd = 256usize;
        for (qh, kvh) in [(8usize, 2usize), (12, 2), (6, 3)] {
            let qkv_w = qh * 2 * hd + 2 * kvh * hd;
            let qkv_raw = f32_to_bf16_vec(&det_vec(total * qkv_w, 200 + qh as u64, 0.35));
            let q_nw = f32_to_bf16_vec(&det_vec(hd, 201, 0.2));
            let k_nw = f32_to_bf16_vec(&det_vec(hd, 202, 0.2));
            let pos_t: Vec<i32> = (0..total as i32).map(|i| i % 23).collect();
            let pos_h: Vec<i32> = (0..total as i32).map(|i| (i * 3) % 19).collect();
            let pos_w: Vec<i32> = (0..total as i32).map(|i| (i * 5) % 17).collect();

            let d_raw = up(&stream, &qkv_raw);
            let d_qnw = up(&stream, &q_nw);
            let d_knw = up(&stream, &k_nw);
            let d_pt = up(&stream, &pos_t);
            let d_ph = up(&stream, &pos_h);
            let d_pw = up(&stream, &pos_w);

            let mut d_q_rag = zeros::<bf16>(&stream, total * qh * hd);
            let mut d_g_rag = zeros::<bf16>(&stream, total * qh * hd);
            let mut d_o_rag = zeros::<bf16>(&stream, total * qh * hd);
            let d_k_rag: Vec<_> = lens
                .iter()
                .map(|&l| zeros::<bf16>(&stream, kvh * l * hd))
                .collect();
            let d_v_rag: Vec<_> = lens
                .iter()
                .map(|&l| zeros::<bf16>(&stream, kvh * l * hd))
                .collect();

            let mut ptr_buf = zeros::<u64>(&stream, 2 * lens.len());
            let mut packer = PtrPacker::with_capacity(2 * lens.len());
            let k_slot = packer
                .push_scaled(d_k_rag.iter().map(|b| b.as_view()), &d_plens, kvh * hd)
                .unwrap();
            let v_slot = packer
                .push_scaled(d_v_rag.iter().map(|b| b.as_view()), &d_plens, kvh * hd)
                .unwrap();
            let packed = packer.write_into(&stream, &mut ptr_buf).unwrap();

            let shape = QkvPrepShape {
                t: total,
                num_q_heads: qh,
                num_kv_heads: kvh,
                head_dim: hd,
                rotary_dim: 64,
                sec1: 11,
                sec2: 11,
                rope_theta: 10_000_000.0,
                eps: 1e-6,
                kv_head_major: true,
            };
            rope::attn_qkv_prep_ragged(
                &shape,
                d_raw.as_view(),
                d_qnw.as_view(),
                d_knw.as_view(),
                (d_pt.as_view(), d_ph.as_view(), d_pw.as_view()),
                &d_cu.as_view(),
                &d_t2b,
                d_q_rag.as_view_mut(),
                d_g_rag.as_view_mut(),
                packed.get(k_slot),
                packed.get(v_slot),
                &stream,
            )
            .expect("attn_qkv_prep_ragged");

            for causal in [false, true] {
                attention::attn_prefill_d256_ragged(
                    d_q_rag.as_view(),
                    d_g_rag.as_view(),
                    &d_cu.as_view(),
                    packed.get(k_slot),
                    packed.get(v_slot),
                    d_o_rag.as_view_mut(),
                    qh,
                    kvh,
                    causal,
                    &stream,
                )
                .expect("attn_prefill_d256_ragged");
                stream.synchronize().unwrap();

                let mut h_o_rag = vec![bf16::ZERO; total * qh * hd];
                read(&stream, d_o_rag.as_view(), &mut h_o_rag).unwrap();

                for (bi, &l) in lens.iter().enumerate() {
                    let s = cu[bi] as usize;
                    let mut d_q_s = zeros::<bf16>(&stream, l * qh * hd);
                    let mut d_g_s = zeros::<bf16>(&stream, l * qh * hd);
                    let mut d_k_s = zeros::<bf16>(&stream, kvh * l * hd);
                    let mut d_v_s = zeros::<bf16>(&stream, kvh * l * hd);
                    let mut d_o_s = zeros::<bf16>(&stream, l * qh * hd);
                    let solo_shape = QkvPrepShape { t: l, ..shape };
                    rope::attn_qkv_prep(
                        &solo_shape,
                        d_raw.slice(s * qkv_w..(s + l) * qkv_w),
                        d_qnw.as_view(),
                        d_knw.as_view(),
                        (
                            d_pt.slice(s..s + l),
                            d_ph.slice(s..s + l),
                            d_pw.slice(s..s + l),
                        ),
                        d_q_s.as_view_mut(),
                        d_g_s.as_view_mut(),
                        d_k_s.as_view_mut(),
                        d_v_s.as_view_mut(),
                        &stream,
                    )
                    .unwrap();
                    attention::attn_prefill_d256(
                        d_q_s.as_view(),
                        d_g_s.as_view(),
                        d_k_s.as_view(),
                        d_v_s.as_view(),
                        d_o_s.as_view_mut(),
                        l,
                        qh,
                        kvh,
                        causal,
                        &stream,
                    )
                    .unwrap();
                    stream.synchronize().unwrap();

                    let mut h_k_s = vec![bf16::ZERO; kvh * l * hd];
                    let mut h_k_r = vec![bf16::ZERO; kvh * l * hd];
                    let mut h_v_s = vec![bf16::ZERO; kvh * l * hd];
                    let mut h_v_r = vec![bf16::ZERO; kvh * l * hd];
                    let mut h_o_s = vec![bf16::ZERO; l * qh * hd];
                    read(&stream, d_k_s.as_view(), &mut h_k_s).unwrap();
                    read(&stream, d_k_rag[bi].as_view(), &mut h_k_r).unwrap();
                    read(&stream, d_v_s.as_view(), &mut h_v_s).unwrap();
                    read(&stream, d_v_rag[bi].as_view(), &mut h_v_r).unwrap();
                    read(&stream, d_o_s.as_view(), &mut h_o_s).unwrap();

                    assert_eq!(
                        h_k_r, h_k_s,
                        "attn_qkv_prep_ragged K != solo (qh={qh}, kvh={kvh}, bi={bi})"
                    );
                    assert_eq!(
                        h_v_r, h_v_s,
                        "attn_qkv_prep_ragged V != solo (qh={qh}, kvh={kvh}, bi={bi})"
                    );
                    assert_eq!(
                        h_o_rag[s * qh * hd..(s + l) * qh * hd],
                        h_o_s[..],
                        "attn_prefill_d256_ragged out != solo (qh={qh}, kvh={kvh}, causal={causal}, bi={bi})"
                    );
                }
            }
        }
    }

    fn attn_splitkv_vs_reference(qh: usize, kvh: usize) {
        let _ = init_device(0).unwrap();
        let stream = new_stream().unwrap();

        let p_len = 19usize;
        let s_len = 11usize;
        let hd = 256usize;
        let group = qh / kvh;
        let scale = 1.0_f64 / (hd as f64).sqrt();

        // Prefix KV in head-major [kvh, P, 256]
        let kp = f32_to_bf16_vec(&det_vec(kvh * p_len * hd, 31, 0.35));
        let vp = f32_to_bf16_vec(&det_vec(kvh * p_len * hd, 32, 0.35));
        let qp = f32_to_bf16_vec(&det_vec(p_len * qh * hd, 33, 0.35));
        let gp = f32_to_bf16_vec(&det_vec(p_len * qh * hd, 34, 0.5));

        // Suffix Q, Gate, K, V in token-major
        let qs = f32_to_bf16_vec(&det_vec(s_len * qh * hd, 35, 0.35));
        let gs = f32_to_bf16_vec(&det_vec(s_len * qh * hd, 36, 0.5));
        let ks = f32_to_bf16_vec(&det_vec(s_len * kvh * hd, 37, 0.35));
        let vs = f32_to_bf16_vec(&det_vec(s_len * kvh * hd, 38, 0.35));

        let mut d_kp = up(&stream, &kp);
        let mut d_vp = up(&stream, &vp);
        let mut d_qp = up(&stream, &qp);
        let mut d_gp = up(&stream, &gp);
        let mut d_op = zeros::<bf16>(&stream, p_len * qh * hd);

        let mut d_qs = up(&stream, &qs);
        let mut d_gs = up(&stream, &gs);
        let mut d_ks = up(&stream, &ks);
        let mut d_vs = up(&stream, &vs);
        let mut d_os = zeros::<bf16>(&stream, s_len * qh * hd);

        let d_cu = SeqLensBuf::upload(&stream, &[0i32, s_len as i32]).unwrap();
        let plens = [p_len as i32];
        let mut d_plens_buf = zeros::<i32>(&stream, 1);
        let d_plens = PrefixLens::write_into(&stream, &mut d_plens_buf, &plens).unwrap();
        let mut ptr_buf = zeros::<u64>(&stream, 2);
        let mut packer = PtrPacker::with_capacity(2);
        let k_slot = packer
            .push_scaled([d_kp.as_view()], &d_plens, kvh * hd)
            .unwrap();
        let v_slot = packer
            .push_scaled([d_vp.as_view()], &d_plens, kvh * hd)
            .unwrap();
        let packed = packer.write_into(&stream, &mut ptr_buf).unwrap();

        for is_causal in [0i32, 1i32] {
            attention::attn_prefill_d256(
                d_qp.as_view(),
                d_gp.as_view(),
                d_kp.as_view(),
                d_vp.as_view(),
                d_op.as_view_mut(),
                p_len,
                qh,
                kvh,
                is_causal != 0,
                &stream,
            )
            .expect("attn_prefill_d256");
            attention::attn_suffix_splitkv_d256(
                SuffixIn {
                    q: d_qs.as_view(),
                    gate: d_gs.as_view(),
                    k: d_ks.as_view(),
                    v: d_vs.as_view(),
                },
                &d_cu.as_view(),
                &d_plens,
                packed.get(k_slot),
                packed.get(v_slot),
                d_os.as_view_mut(),
                qh,
                kvh,
                is_causal != 0,
                &stream,
            )
            .expect("attn_suffix_splitkv_d256");
            stream.synchronize().unwrap();

            let mut hop = vec![bf16::ZERO; p_len * qh * hd];
            let mut hos = vec![bf16::ZERO; s_len * qh * hd];
            read(&stream, d_op.as_view(), &mut hop).unwrap();
            read(&stream, d_os.as_view(), &mut hos).unwrap();

            // Verify prefix output against CPU fp64 reference
            let mut max_p_err = 0.0_f64;
            for t in 0..p_len {
                let kv_limit = if is_causal != 0 { t + 1 } else { p_len };
                for h in 0..qh {
                    let kvh_i = h / group;
                    let mut scores = vec![0.0_f64; kv_limit];
                    let mut m = f64::NEG_INFINITY;
                    for j in 0..kv_limit {
                        let mut dot = 0.0_f64;
                        for d in 0..hd {
                            let qv = qp[(t * qh + h) * hd + d].to_f32() as f64;
                            let kv = kp[(kvh_i * p_len + j) * hd + d].to_f32() as f64;
                            dot += qv * kv;
                        }
                        scores[j] = dot * scale;
                        m = m.max(scores[j]);
                    }
                    let mut l = 0.0_f64;
                    for sc in &mut scores {
                        *sc = (*sc - m).exp();
                        l += *sc;
                    }
                    for d in 0..hd {
                        let mut acc = 0.0_f64;
                        for j in 0..kv_limit {
                            acc += (scores[j] / l)
                                * (vp[(kvh_i * p_len + j) * hd + d].to_f32() as f64);
                        }
                        let gval = gp[(t * qh + h) * hd + d].to_f32() as f64;
                        let sig = 1.0 / (1.0 + (-gval).exp());
                        let exp = acc * sig;
                        let got = hop[(t * qh + h) * hd + d].to_f32() as f64;
                        max_p_err = max_p_err.max((got - exp).abs());
                    }
                }
            }
            assert!(
                max_p_err < 1.5e-2,
                "attn prefill error (qh={qh}, kvh={kvh}, is_causal={is_causal}): {max_p_err}"
            );

            // Verify suffix output (attending to ALL prefix + (bidirectional or causal) suffix)
            let mut max_s_err = 0.0_f64;
            for t in 0..s_len {
                let suf_limit = if is_causal != 0 { t + 1 } else { s_len };
                for h in 0..qh {
                    let kvh_i = h / group;
                    let mut scores = Vec::with_capacity(p_len + suf_limit);
                    let mut m = f64::NEG_INFINITY;
                    for j in 0..p_len {
                        let mut dot = 0.0_f64;
                        for d in 0..hd {
                            dot += (qs[(t * qh + h) * hd + d].to_f32() as f64)
                                * (kp[(kvh_i * p_len + j) * hd + d].to_f32() as f64);
                        }
                        let sc = dot * scale;
                        scores.push(sc);
                        m = m.max(sc);
                    }
                    for j in 0..suf_limit {
                        let mut dot = 0.0_f64;
                        for d in 0..hd {
                            dot += (qs[(t * qh + h) * hd + d].to_f32() as f64)
                                * (ks[(j * kvh + kvh_i) * hd + d].to_f32() as f64);
                        }
                        let sc = dot * scale;
                        scores.push(sc);
                        m = m.max(sc);
                    }
                    let mut l = 0.0_f64;
                    for sc in &mut scores {
                        *sc = (*sc - m).exp();
                        l += *sc;
                    }
                    for d in 0..hd {
                        let mut acc = 0.0_f64;
                        for j in 0..p_len {
                            acc += (scores[j] / l)
                                * (vp[(kvh_i * p_len + j) * hd + d].to_f32() as f64);
                        }
                        for j in 0..suf_limit {
                            acc += (scores[p_len + j] / l)
                                * (vs[(j * kvh + kvh_i) * hd + d].to_f32() as f64);
                        }
                        let gval = gs[(t * qh + h) * hd + d].to_f32() as f64;
                        let sig = 1.0 / (1.0 + (-gval).exp());
                        let exp = acc * sig;
                        let got = hos[(t * qh + h) * hd + d].to_f32() as f64;
                        max_s_err = max_s_err.max((got - exp).abs());
                    }
                }
            }
            assert!(
                max_s_err < 1.5e-2,
                "attn suffix splitkv error (qh={qh}, kvh={kvh}, is_causal={is_causal}): {max_s_err}"
            );
        }
    }

    /// BF16 GEMM with weight `[n, k]`: all rows packed in one call vs each branch alone; returns per
    /// branch the max |packed - solo|.
    fn bf16_packed_vs_solo(
        stream: &Stream,
        cublas: &CublasContext,
        lens: &[usize],
        n: usize,
        k: usize,
    ) -> Vec<f32> {
        let total_t: usize = lens.iter().sum();
        let w_bf16 = f32_to_bf16_vec(&det_vec(n * k, 201, 0.2));
        let x_bf16 = f32_to_bf16_vec(&det_vec(total_t * k, 202, 1.0));
        let mut d_w = up(stream, &w_bf16);
        let run = |x: &[bf16], rows: usize| -> Vec<bf16> {
            let mut d_x = up(stream, x);
            let mut d_y = zeros::<bf16>(stream, rows * n);
            let rc = cublas.gemm_bf16(
                d_x.as_view(),
                d_w.as_view(),
                d_y.as_view_mut(),
                rows,
                n,
                k,
                stream,
            );
            rc.unwrap_or_else(|e| panic!("BF16 GEMM failed: {e:#}"));
            stream.synchronize().unwrap();
            let mut y = vec![bf16::ZERO; rows * n];
            read(stream, d_y.as_view(), &mut y).unwrap();
            y
        };
        let packed = run(&x_bf16, total_t);
        let mut off = 0usize;
        lens.iter()
            .map(|&blen| {
                let solo = run(&x_bf16[off * k..(off + blen) * k], blen);
                let d = solo
                    .iter()
                    .zip(&packed[off * n..(off + blen) * n])
                    .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
                    .fold(0.0_f32, f32::max);
                off += blen;
                d
            })
            .collect()
    }

    /// W8A8 GEMM with weight `[n, k]`: runs all rows packed in one call, then each branch alone, and
    /// returns per branch the max |packed - solo| over its outputs.
    fn w8a8_packed_vs_solo(
        fp8: bool,
        stream: &Stream,
        cublas: &CublasContext,
        lens: &[usize],
        n: usize,
        k: usize,
    ) -> Vec<f32> {
        let total_t: usize = lens.iter().sum();
        let (seed_w, seed_x) = if fp8 { (301, 302) } else { (101, 102) };
        let w_bf16 = f32_to_bf16_vec(&det_vec(n * k, seed_w, 0.2));
        let x_bf16 = f32_to_bf16_vec(&det_vec(total_t * k, seed_x, 1.0));
        let mut d_w = up(stream, &w_bf16);
        let mut d_wq = zeros::<u8>(stream, n * k);
        let mut d_sw = zeros::<f32>(stream, n);
        let st = if fp8 {
            quant::quantize_rows_fp8(
                d_w.as_view(),
                d_wq.as_view_mut(),
                d_sw.as_view_mut(),
                n,
                k,
                stream,
            )
        } else {
            quant::hadamard_quantize_rows_int8(
                d_w.as_view(),
                d_wq.as_view_mut(),
                d_sw.as_view_mut(),
                n,
                n,
                k,
                stream,
            )
        };
        st.expect("quantize weights");

        // Quantizes `rows` tokens of x and multiplies them by W, returning bf16 [rows, n].
        let run = |x: &[bf16], rows: usize| -> Vec<bf16> {
            let mut d_x = up(stream, x);
            let mut d_xq = zeros::<u8>(stream, rows * k);
            let mut d_sx = zeros::<f32>(stream, rows);
            let mut d_y = zeros::<bf16>(stream, rows * n);
            let st = if fp8 {
                quant::quantize_tokens_fp8(
                    d_x.as_view(),
                    d_xq.as_view_mut(),
                    d_sx.as_view_mut(),
                    rows,
                    rows,
                    k,
                    stream,
                )
            } else {
                quant::hadamard_quantize_rows_int8(
                    d_x.as_view(),
                    d_xq.as_view_mut(),
                    d_sx.as_view_mut(),
                    rows,
                    rows,
                    k,
                    stream,
                )
            };
            st.expect("quantize tokens");
            let rc = if fp8 {
                cublas.gemm_w8a8(
                    QuantMode::Fp8,
                    (d_xq.as_view(), d_sx.as_view()),
                    (d_wq.as_view(), d_sw.as_view()),
                    d_y.as_view_mut(),
                    rows,
                    rows,
                    n,
                    k,
                    stream,
                )
            } else {
                cublas.gemm_w8a8(
                    QuantMode::Int8,
                    (d_xq.as_view(), d_sx.as_view()),
                    (d_wq.as_view(), d_sw.as_view()),
                    d_y.as_view_mut(),
                    rows,
                    rows,
                    n,
                    k,
                    stream,
                )
            };
            rc.unwrap_or_else(|e| panic!("W8A8 GEMM failed (fp8={fp8}): {e:#}"));
            stream.synchronize().unwrap();
            let mut y = vec![bf16::ZERO; rows * n];
            read(stream, d_y.as_view(), &mut y).unwrap();
            y
        };

        let packed = run(&x_bf16, total_t);
        let mut off = 0usize;
        let mut diffs = Vec::with_capacity(lens.len());
        for &blen in lens {
            let solo = run(&x_bf16[off * k..(off + blen) * k], blen);
            let max_d = solo
                .iter()
                .zip(&packed[off * n..(off + blen) * n])
                .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
                .fold(0.0_f32, f32::max);
            diffs.push(max_d);
            off += blen;
        }
        diffs
    }

    /// Throughput of the fused Hadamard rotate+INT8-quantize kernel at elephant-1's shapes, against a
    /// device-to-device copy of the same traffic (read bf16 + write int8) as the practical
    /// memory-bandwidth ceiling. Timing only; run with `cargo test --release -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn bench_hadamard_quantize_bandwidth() {
        let _ = init_device(0).unwrap();
        let stream = new_stream().unwrap();
        let time = |f: &mut dyn FnMut()| {
            for _ in 0..5 {
                f();
            }
            stream.synchronize().unwrap();
            let iters = 50;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                f();
            }
            stream.synchronize().unwrap();
            t0.elapsed().as_secs_f64() / iters as f64
        };
        println!(
            "{:>6} {:>6} {:>10} {:>10} {:>10} {:>9}",
            "M", "K", "kernel us", "GB/s", "copy GB/s", "of copy"
        );
        for &k in &[4096usize, 12288] {
            for &m in &[63usize, 228, 629, 2105] {
                let x = up(&stream, &f32_to_bf16_vec(&det_vec(m * k, 3, 1.0)));
                let mut q = zeros::<u8>(&stream, m * k);
                let mut s = zeros::<f32>(&stream, m);
                let bytes = (m * k * 3 + m * 4) as f64; // bf16 in, int8 + scales out
                let t_kernel = time(&mut || {
                    quant::hadamard_quantize_rows_int8(
                        x.as_view(),
                        q.as_view_mut(),
                        s.as_view_mut(),
                        m,
                        m,
                        k,
                        &stream,
                    )
                    .unwrap();
                });
                // Same traffic as a plain copy: read m*k*2 bytes, write m*k bytes (copy half of x
                // twice would double-count writes), so copy m*k*1.5 bytes each way.
                let copy_bytes = m * k * 3 / 2;
                let src_bytes = zeros::<u8>(&stream, copy_bytes);
                let mut dst_bytes = zeros::<u8>(&stream, copy_bytes);
                let t_copy = time(&mut || {
                    crate::cuda::copy(&stream, src_bytes.as_view(), dst_bytes.as_view_mut())
                        .unwrap();
                });
                let gbs = bytes / t_kernel / 1e9;
                let copy_gbs = (2 * copy_bytes) as f64 / t_copy / 1e9;
                println!(
                    "{m:>6} {k:>6} {:>10.1} {gbs:>10.1} {copy_gbs:>10.1} {:>8.0}%",
                    t_kernel * 1e6,
                    gbs / copy_gbs * 100.0
                );
            }
        }
    }

    /// Decodes one FP8 e4m3 byte (1 sign, 4 exponent bits with bias 7, 3 mantissa bits; no infinities).
    fn e4m3_to_f64(b: u8) -> f64 {
        let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
        let exp = ((b >> 3) & 0xF) as i32;
        let man = (b & 0x7) as f64;
        if exp == 0 {
            sign * man / 8.0 * 2f64.powi(-6)
        } else {
            sign * (1.0 + man / 8.0) * 2f64.powi(exp - 7)
        }
    }

    /// FP8 W8A8 GEMM (fused-epilogue kernel on sm_89+) against an fp64 reference built from its own
    /// quantized operands: only fp32 accumulation and the final bf16 rounding may differ.
    #[test]
    fn test_gpu_fp8_w8a8_matches_reference() {
        let gpu = init_device(0).unwrap();
        if gpu.sm_code() < 89 {
            println!("skipped: sm_{} has no FP8 tensor cores", gpu.sm_code());
            return;
        }
        let stream = new_stream().unwrap();
        let cublas = CublasContext::new(0).unwrap();
        for &(m, n, k) in &[
            (109usize, 512usize, 4096usize),
            (37, 256, 12288),
            (228, 384, 4096),
        ] {
            let w = f32_to_bf16_vec(&det_vec(n * k, 17, 0.05));
            let x = f32_to_bf16_vec(&det_vec(m * k, 18, 1.0));
            let mut d_w = up(&stream, &w);
            let mut d_x = up(&stream, &x);
            let (mut d_wq, mut d_sw) = (zeros::<u8>(&stream, n * k), zeros::<f32>(&stream, n));
            let (mut d_xq, mut d_sx) = (zeros::<u8>(&stream, m * k), zeros::<f32>(&stream, m));
            let mut d_y = zeros::<bf16>(&stream, m * n);
            quant::quantize_rows_fp8(
                d_w.as_view(),
                d_wq.as_view_mut(),
                d_sw.as_view_mut(),
                n,
                k,
                &stream,
            )
            .expect("qw");
            quant::quantize_tokens_fp8(
                d_x.as_view(),
                d_xq.as_view_mut(),
                d_sx.as_view_mut(),
                m,
                m,
                k,
                &stream,
            )
            .expect("qx");
            let rc = cublas.gemm_w8a8(
                QuantMode::Fp8,
                (d_xq.as_view(), d_sx.as_view()),
                (d_wq.as_view(), d_sw.as_view()),
                d_y.as_view_mut(),
                m,
                m,
                n,
                k,
                &stream,
            );
            rc.unwrap();
            stream.synchronize().unwrap();
            let (mut wq, mut xq) = (vec![0u8; n * k], vec![0u8; m * k]);
            let (mut sw, mut sx) = (vec![0f32; n], vec![0f32; m]);
            let mut y = vec![bf16::ZERO; m * n];
            read(&stream, d_wq.as_view(), &mut wq).unwrap();
            read(&stream, d_xq.as_view(), &mut xq).unwrap();
            read(&stream, d_sw.as_view(), &mut sw).unwrap();
            read(&stream, d_sx.as_view(), &mut sx).unwrap();
            read(&stream, d_y.as_view(), &mut y).unwrap();
            let (wf, xf): (Vec<f64>, Vec<f64>) = (
                wq.iter().map(|&b| e4m3_to_f64(b)).collect(),
                xq.iter().map(|&b| e4m3_to_f64(b)).collect(),
            );
            let mut worst = 0f64;
            for r in 0..m {
                for c in 0..n {
                    let (acc, mag) = (0..k).fold((0f64, 0f64), |(a, g), i| {
                        let p = xf[r * k + i] * wf[c * k + i];
                        (a + p, g + p.abs())
                    });
                    let scale = sx[r] as f64 * sw[c] as f64;
                    let want = acc * scale;
                    let got = y[r * n + c].to_f32() as f64;
                    // bf16 rounding of the result + accumulation error over |terms|: FP8 tensor
                    // cores sum each 32-wide step at reduced precision (cuBLASLt's FP8 output lands
                    // within this bound too; a missing promotion step lands ~20x outside it).
                    let tol = want.abs() * 2f64.powi(-8) + mag * scale * 2f64.powi(-16);
                    worst = worst.max((got - want).abs() / tol);
                }
            }
            println!("FP8 W8A8 M={m} N={n} K={k}: worst error = {worst:.3} of tolerance");
            assert!(
                worst <= 1.0,
                "FP8 GEMM differs from the reference for M={m} N={n} K={k}"
            );
        }
    }

    /// Times every fused-GEMM tile configuration at elephant-1's shapes and a range of M, for INT8
    /// and (sm_89+) FP8, checks that all configurations produce bit-identical output, and prints
    /// the fastest per case. Run with `cargo test --release -- --ignored --nocapture sweep_w8a8`.
    #[test]
    #[ignore]
    fn sweep_w8a8_configs() {
        let gpu = init_device(0).unwrap();
        let stream = new_stream().unwrap();
        let n_cfg = gemm_w8a8::num_configs();
        let cublas = CublasContext::new(0).unwrap();
        cublas.set_force_cublaslt(true);
        let modes: &[bool] = if gpu.sm_code() >= 89 {
            &[false, true]
        } else {
            &[false]
        };
        let shapes = [
            (12288usize, 4096usize),
            (10240, 4096),
            (4096, 4096),
            (24576, 4096),
            (4096, 12288),
        ];
        let ms = [16usize, 63, 128, 256, 629, 1024, 2105, 4096];
        println!(
            "sm_{} | best config and time (us) per case; times for all configs",
            gpu.sm_code()
        );
        for &fp8 in modes {
            for &(n, k) in &shapes {
                let w = up(&stream, &f32_to_bf16_vec(&det_vec(n * k, 1, 0.05)));
                let (mut wq, mut sw) = (zeros::<u8>(&stream, n * k), zeros::<f32>(&stream, n));
                if fp8 {
                    quant::quantize_rows_fp8(
                        w.as_view(),
                        wq.as_view_mut(),
                        sw.as_view_mut(),
                        n,
                        k,
                        &stream,
                    )
                } else {
                    quant::hadamard_quantize_rows_int8(
                        w.as_view(),
                        wq.as_view_mut(),
                        sw.as_view_mut(),
                        n,
                        n,
                        k,
                        &stream,
                    )
                }
                .unwrap();
                // Rotate through enough weight copies to exceed the L2 cache (L40S: 96 MB), so each
                // timed GEMM streams its weights from DRAM as in a real forward pass, where every
                // layer has different weights. Timing one resident copy overstates small-M speed.
                let n_copies = ((256usize << 20) / (n * k)).max(2);
                let copies: Vec<CudaSlice<u8>> = (0..n_copies)
                    .map(|_| {
                        let mut c = zeros::<u8>(&stream, n * k);
                        crate::cuda::copy(&stream, wq.as_view(), c.as_view_mut()).unwrap();
                        c
                    })
                    .collect();
                let next_copy = std::cell::Cell::new(0usize);
                let wcopy = || {
                    let i = next_copy.get();
                    next_copy.set(i + 1);
                    copies[i % copies.len()].as_view()
                };
                for &m in &ms {
                    let mut x = up(&stream, &f32_to_bf16_vec(&det_vec(m * k, 2, 1.0)));
                    let (mut xq, mut sx) = (zeros::<u8>(&stream, m * k), zeros::<f32>(&stream, m));
                    let mut y = zeros::<bf16>(&stream, m * n);
                    if fp8 {
                        quant::quantize_tokens_fp8(
                            x.as_view(),
                            xq.as_view_mut(),
                            sx.as_view_mut(),
                            m,
                            m,
                            k,
                            &stream,
                        )
                        .unwrap();
                    } else {
                        quant::hadamard_quantize_rows_int8(
                            x.as_view(),
                            xq.as_view_mut(),
                            sx.as_view_mut(),
                            m,
                            m,
                            k,
                            &stream,
                        )
                        .unwrap();
                    }
                    let mut reference: Option<Vec<bf16>> = None;
                    let mut times = Vec::new();
                    for cfg in 0..n_cfg {
                        let run = |y: &mut CudaSlice<bf16>| {
                            gemm_w8a8::gemm_w8a8_config(
                                fp8,
                                cfg,
                                xq.as_view(),
                                sx.as_view(),
                                wcopy(),
                                sw.as_view(),
                                y.as_view_mut(),
                                m,
                                n,
                                k,
                                &stream,
                            )
                            .unwrap()
                        };
                        if !run(&mut y) {
                            times.push(f64::NAN); // shape does not fit this configuration
                            continue;
                        }
                        stream.synchronize().unwrap();
                        let mut out = vec![bf16::ZERO; m * n];
                        read(&stream, y.as_view(), &mut out).unwrap();
                        match &reference {
                            None => reference = Some(out),
                            Some(r) => assert!(
                                r.iter().zip(&out).all(|(a, b)| a.to_bits() == b.to_bits()),
                                "config {cfg} differs from the first configuration (fp8={fp8} M={m} N={n} K={k})"
                            ),
                        }
                        for _ in 0..3 {
                            run(&mut y);
                        }
                        stream.synchronize().unwrap();
                        let iters = 20;
                        let t0 = std::time::Instant::now();
                        for _ in 0..iters {
                            run(&mut y);
                        }
                        stream.synchronize().unwrap();
                        times.push(t0.elapsed().as_secs_f64() / iters as f64 * 1e6);
                    }
                    let best = (0..times.len())
                        .filter(|&i| times[i].is_finite())
                        .min_by(|&a, &b| times[a].partial_cmp(&times[b]).unwrap())
                        .unwrap();
                    // cuBLASLt + rescale on the same operands (bit-identical to the fused output for INT8).
                    let mode = if fp8 { QuantMode::Fp8 } else { QuantMode::Int8 };
                    let run_lt = |y: &mut CudaSlice<bf16>| {
                        cublas
                            .gemm_w8a8(
                                mode,
                                (xq.as_view(), sx.as_view()),
                                (wcopy(), sw.as_view()),
                                y.as_view_mut(),
                                m,
                                m,
                                n,
                                k,
                                &stream,
                            )
                            .unwrap()
                    };
                    run_lt(&mut y);
                    stream.synchronize().unwrap();
                    if !fp8 {
                        let mut out = vec![bf16::ZERO; m * n];
                        read(&stream, y.as_view(), &mut out).unwrap();
                        let r = reference.as_ref().unwrap();
                        assert!(
                            r.iter().zip(&out).all(|(a, b)| a.to_bits() == b.to_bits()),
                            "cuBLASLt INT8 differs from the fused kernel (M={m} N={n} K={k})"
                        );
                    }
                    for _ in 0..3 {
                        run_lt(&mut y);
                    }
                    stream.synchronize().unwrap();
                    let t0 = std::time::Instant::now();
                    for _ in 0..20 {
                        run_lt(&mut y);
                    }
                    stream.synchronize().unwrap();
                    let t_lt = t0.elapsed().as_secs_f64() / 20.0 * 1e6;
                    let all: Vec<String> = times
                        .iter()
                        .map(|t| {
                            if t.is_finite() {
                                format!("{t:.0}")
                            } else {
                                "-".into()
                            }
                        })
                        .collect();
                    println!(
                        "{} N={n:>5} K={k:>5} M={m:>4}: best cfg {best} {:>7.1} us | cublaslt {t_lt:>7.1} | {}",
                        if fp8 { "fp8 " } else { "int8" },
                        times[best],
                        all.join(" ")
                    );
                }
            }
        }
    }

    /// GEMM throughput at elephant-1's linear shapes: INT8 and FP8 W8A8 (each including its
    /// dequant epilogue) and BF16, for prefill- and decode-sized M. Timing only; run with
    /// `cargo test --release -- --ignored --nocapture bench_gemm_shapes`. FP8 needs sm_89+.
    #[test]
    #[ignore]
    fn bench_gemm_shapes() {
        let gpu = init_device(0).unwrap();
        let stream = new_stream().unwrap();
        let cublas = CublasContext::new(0).unwrap();
        let fp8 = gpu.sm_code() >= 89;
        let time = |f: &mut dyn FnMut() -> anyhow::Result<()>| {
            for _ in 0..3 {
                f().unwrap();
            }
            stream.synchronize().unwrap();
            let iters = 20;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                f().unwrap();
            }
            stream.synchronize().unwrap();
            t0.elapsed().as_secs_f64() / iters as f64
        };
        let shapes = [
            ("gdn.qkvz", 12288usize, 4096usize),
            ("attn.qkv", 10240, 4096),
            ("o/out_proj", 4096, 4096),
            ("mlp.gate_up", 24576, 4096),
            ("mlp.down", 4096, 12288),
        ];
        println!(
            "sm_{} | TFLOPS (time in us) [path: fused config, or lt = cuBLASLt + rescale]",
            gpu.sm_code()
        );
        println!(
            "{:>12} {:>6} {:>26} {:>26} {:>18}",
            "linear", "M", "int8", "fp8", "bf16"
        );
        for &(name, n, k) in &shapes {
            let mut w = up(&stream, &f32_to_bf16_vec(&det_vec(n * k, 1, 0.05)));
            let mut wq = zeros::<u8>(&stream, n * k);
            let mut sw = zeros::<f32>(&stream, n);
            let mut wq8 = zeros::<u8>(&stream, n * k);
            let mut sw8 = zeros::<f32>(&stream, n);
            quant::hadamard_quantize_rows_int8(
                w.as_view(),
                wq.as_view_mut(),
                sw.as_view_mut(),
                n,
                n,
                k,
                &stream,
            )
            .unwrap();
            if fp8 {
                quant::quantize_rows_fp8(
                    w.as_view(),
                    wq8.as_view_mut(),
                    sw8.as_view_mut(),
                    n,
                    k,
                    &stream,
                )
                .unwrap();
            }
            for &m in &[63usize, 629, 2105] {
                let x = up(&stream, &f32_to_bf16_vec(&det_vec(m * k, 2, 1.0)));
                let mut xq = zeros::<u8>(&stream, m * k);
                let mut sx = zeros::<f32>(&stream, m);
                let mut xq8 = zeros::<u8>(&stream, m * k);
                let mut sx8 = zeros::<f32>(&stream, m);
                let mut y = zeros::<bf16>(&stream, m * n);
                quant::hadamard_quantize_rows_int8(
                    x.as_view(),
                    xq.as_view_mut(),
                    sx.as_view_mut(),
                    m,
                    m,
                    k,
                    &stream,
                )
                .unwrap();
                if fp8 {
                    quant::quantize_tokens_fp8(
                        x.as_view(),
                        xq8.as_view_mut(),
                        sx8.as_view_mut(),
                        m,
                        m,
                        k,
                        &stream,
                    )
                    .unwrap();
                }
                let flops = 2.0 * (m * n * k) as f64;
                let cell = |t: f64| format!("{:>7.1} ({:>7.0})", flops / t / 1e12, t * 1e6);
                let t_i8 = time(&mut || {
                    cublas.gemm_w8a8(
                        QuantMode::Int8,
                        (xq.as_view(), sx.as_view()),
                        (wq.as_view(), sw.as_view()),
                        y.as_view_mut(),
                        m,
                        m,
                        n,
                        k,
                        &stream,
                    )
                });
                let t_f8 = fp8.then(|| {
                    time(&mut || {
                        cublas.gemm_w8a8(
                            QuantMode::Fp8,
                            (xq8.as_view(), sx8.as_view()),
                            (wq8.as_view(), sw8.as_view()),
                            y.as_view_mut(),
                            m,
                            m,
                            n,
                            k,
                            &stream,
                        )
                    })
                });
                let t_bf = time(&mut || {
                    cublas.gemm_bf16(x.as_view(), w.as_view(), y.as_view_mut(), m, n, k, &stream)
                });
                let path = |fp8: bool| match gemm_w8a8::choose(
                    gpu.sm_code(),
                    fp8,
                    m as i32,
                    n as i32,
                    k as i32,
                ) {
                    None => "lt".to_string(),
                    Some(c) => format!("cfg {c}"),
                };
                println!(
                    "{name:>12} {m:>6} {:>18} {:>7} {:>18} {:>7} {:>18}",
                    cell(t_i8),
                    path(false),
                    t_f8.map_or("n/a".to_string(), cell),
                    if fp8 { path(true) } else { String::new() },
                    cell(t_bf)
                );
            }
        }
    }

    /// The CPU twin of quant.cu's Hadamard rotation (same butterfly order, fp32): block-diagonal
    /// fast Walsh-Hadamard transform of one row, unnormalized.
    fn fwht_row(vals: &[bf16]) -> Vec<f32> {
        let k = vals.len();
        let b = k.min(4096);
        let mut v: Vec<f32> = vals.iter().map(|x| x.to_f32()).collect();
        let mut h = 1;
        while h < b {
            for p in 0..k / 2 {
                let (blk, r) = (p / (b / 2), p % (b / 2));
                let a = blk * b + (r / h) * (2 * h) + (r % h);
                let (u, w) = (v[a], v[a + h]);
                v[a] = u + w;
                v[a + h] = u - w;
            }
            h <<= 1;
        }
        v
    }

    /// INT8 W8A8 (with tusk's Hadamard rotation) against an exact reference built from tusk's own
    /// quantized operands, with LLM-like activation outliers. Checks the rotate+quantize kernel
    /// against a CPU implementation, the GEMM + dequant against exact int32 math (to within one
    /// bf16 rounding), and that the result stays close to the unquantized product.
    #[test]
    fn test_gpu_int8_w8a8_exact() {
        let _ = init_device(0).unwrap();
        let stream = new_stream().unwrap();
        let cublas = CublasContext::new(0).unwrap();
        for &(m, n, k) in &[
            (109usize, 512usize, 4096usize),
            (37, 256, 12288),
            (228, 384, 4096),
        ] {
            let w = f32_to_bf16_vec(&det_vec(n * k, 7, 0.05));
            let mut xf = det_vec(m * k, 8, 1.0);
            for r in 0..m {
                for &ch in &[13usize, 700, 2049] {
                    xf[r * k + ch % k] *= 40.0; // a few huge channels, as in real activations
                }
            }
            let x = f32_to_bf16_vec(&xf);
            let mut d_w = up(&stream, &w);
            let mut d_x = up(&stream, &x);
            let mut d_wq = zeros::<u8>(&stream, n * k);
            let mut d_sw = zeros::<f32>(&stream, n);
            let mut d_xq = zeros::<u8>(&stream, m * k);
            let mut d_sx = zeros::<f32>(&stream, m);
            let mut d_y = zeros::<bf16>(&stream, m * n);
            quant::hadamard_quantize_rows_int8(
                d_w.as_view(),
                d_wq.as_view_mut(),
                d_sw.as_view_mut(),
                n,
                n,
                k,
                &stream,
            )
            .expect("qw");
            quant::hadamard_quantize_rows_int8(
                d_x.as_view(),
                d_xq.as_view_mut(),
                d_sx.as_view_mut(),
                m,
                m,
                k,
                &stream,
            )
            .expect("qx");
            let rc = cublas.gemm_w8a8(
                QuantMode::Int8,
                (d_xq.as_view(), d_sx.as_view()),
                (d_wq.as_view(), d_sw.as_view()),
                d_y.as_view_mut(),
                m,
                m,
                n,
                k,
                &stream,
            );
            rc.unwrap();
            stream.synchronize().unwrap();
            let mut wq = vec![0u8; n * k];
            let mut xq = vec![0u8; m * k];
            let mut sw = vec![0f32; n];
            let mut sx = vec![0f32; m];
            let mut y = vec![bf16::ZERO; m * n];
            read(&stream, d_wq.as_view(), &mut wq).unwrap();
            read(&stream, d_xq.as_view(), &mut xq).unwrap();
            read(&stream, d_sw.as_view(), &mut sw).unwrap();
            read(&stream, d_sx.as_view(), &mut sx).unwrap();
            read(&stream, d_y.as_view(), &mut y).unwrap();
            let (wq, xq): (Vec<i8>, Vec<i8>) = (
                wq.iter().map(|&b| b as i8).collect(),
                xq.iter().map(|&b| b as i8).collect(),
            );

            // Rotate+quantize vs the CPU twin: scale = amax(Hx)/127, q = round_half_even(Hx / scale).
            let check_q = |vals: &[bf16], q: &[i8], scale: f32, label: &str| {
                let norm = 1.0f32 / (k.min(4096) as f32).sqrt();
                let rot = fwht_row(vals);
                let amax = rot.iter().fold(0f32, |a, v| a.max((v * norm).abs()));
                assert_eq!(scale, amax.max(1e-12) * (1.0 / 127.0), "{label}: scale");
                let inv = 1.0 / scale;
                let mismatches = rot
                    .iter()
                    .zip(q)
                    .filter(|(v, qq)| {
                        ((*v * norm * inv).clamp(-127.0, 127.0).round_ties_even() as i8 - **qq)
                            .abs()
                            > 1
                    })
                    .count();
                assert_eq!(
                    mismatches, 0,
                    "{label}: quantized values off by more than 1"
                );
            };
            for r in 0..n {
                check_q(
                    &w[r * k..(r + 1) * k],
                    &wq[r * k..(r + 1) * k],
                    sw[r],
                    "weight row",
                );
            }
            for r in 0..m {
                check_q(
                    &x[r * k..(r + 1) * k],
                    &xq[r * k..(r + 1) * k],
                    sx[r],
                    "token row",
                );
            }

            // GEMM + dequant vs exact int32 accumulation.
            let mut worst = 0f32;
            for r in 0..m {
                for c in 0..n {
                    let acc: i64 = (0..k)
                        .map(|i| xq[r * k + i] as i64 * wq[c * k + i] as i64)
                        .sum();
                    let want = acc as f32 * sx[r] * sw[c];
                    let got = y[r * n + c].to_f32();
                    let tol = want.abs() * 2.0f32.powi(-7) + 1e-6; // one bf16 rounding
                    worst = worst.max((got - want).abs() / tol);
                }
            }
            // End to end: the rotated INT8 product stays close to the unquantized one.
            let (mut num, mut den) = (0f64, 0f64);
            for r in (0..m).step_by(7) {
                for c in 0..n {
                    let exact: f64 = (0..k)
                        .map(|i| x[r * k + i].to_f32() as f64 * w[c * k + i].to_f32() as f64)
                        .sum();
                    num += (y[r * n + c].to_f32() as f64 - exact).powi(2);
                    den += exact * exact;
                }
            }
            let rel = (num / den).sqrt();
            println!("INT8 W8A8 M={m} N={n} K={k}: relative error vs unquantized = {rel:.4}");
            assert!(rel < 0.02, "rotated INT8 error {rel} too large");
            println!("INT8 W8A8 M={m} N={n} K={k}: worst error = {worst:.3} bf16 roundings");
            assert!(
                worst <= 1.0,
                "INT8 GEMM differs from exact integer math for M={m} N={n} K={k}"
            );
        }
    }

    #[test]
    fn test_gpu_packed3_vs_solo1_isolation() {
        let gpu = init_device(0).unwrap();
        let stream = new_stream().unwrap();
        let cublas = CublasContext::new(0).unwrap();

        let lens = [63usize, 88usize, 77usize];
        let total_t: usize = lens.iter().sum(); // 228
        let p_len = 96usize;

        // 1) W8A8 GEMMs packed(228) vs solo(63, 88, 77) at real elephant-1 dims K=4096, N=12288.
        //    INT8 accumulates exactly in int32. FP8 accumulates in fp32, so it is only batch-invariant
        //    because every M shares one cuBLASLt algorithm per shape (cublaslt.cu: select_shared_fp8_algo).
        for (bi, d) in w8a8_packed_vs_solo(false, &stream, &cublas, &lens, 12288, 4096)
            .iter()
            .enumerate()
        {
            println!(
                "INT8 GEMM branch {bi} (M={} vs {total_t}): max_diff = {d:.6e}",
                lens[bi]
            );
            assert_eq!(*d, 0.0, "INT8 GEMM must be bit-exact across M!");
        }
        if gpu.sm_code() >= 89 {
            for (bi, d) in w8a8_packed_vs_solo(true, &stream, &cublas, &lens, 12288, 4096)
                .iter()
                .enumerate()
            {
                println!(
                    "FP8 GEMM branch {bi} (M={} vs {total_t}): max_diff = {d:.6e}",
                    lens[bi]
                );
                assert_eq!(*d, 0.0, "FP8 GEMM must be bit-exact across M!");
            }
            // Prefill-sized batches at the MLP down_proj shape (N=4096, K=12288). The packed M=4305 is
            // split into 4096-row chunks on the FP8 scalar path, so this also crosses a chunk boundary.
            let big = [2105usize, 1500, 700];
            let big_total: usize = big.iter().sum();
            for (bi, d) in w8a8_packed_vs_solo(true, &stream, &cublas, &big, 4096, 12288)
                .iter()
                .enumerate()
            {
                println!(
                    "FP8 GEMM down_proj branch {bi} (M={} vs {big_total}): max_diff = {d:.6e}",
                    big[bi]
                );
                assert_eq!(
                    *d, 0.0,
                    "FP8 GEMM must be bit-exact across M at prefill sizes!"
                );
            }
        } else {
            println!(
                "FP8 GEMM sweep skipped: sm_{} has no FP8 tensor cores",
                gpu.sm_code()
            );
        }

        // 2) BF16 GEMMs (--quant bf16 linears and the vision tower): one shared cuBLASLt algorithm per
        //    shape makes them bit-exact across M too. Small N, a real projection, and prefill-sized
        //    batches at the MLP down_proj shape.
        let big = [2105usize, 1500, 700];
        for (lens_case, n, k) in [
            (&lens[..], 32, 4096),
            (&lens[..], 12288, 4096),
            (&big[..], 4096, 12288),
        ] {
            let total: usize = lens_case.iter().sum();
            for (bi, d) in bf16_packed_vs_solo(&stream, &cublas, lens_case, n, k)
                .iter()
                .enumerate()
            {
                println!(
                    "BF16 GEMM N={n} K={k} branch {bi} (M={} vs {total}): max_diff = {d:.6e}",
                    lens_case[bi]
                );
                assert_eq!(*d, 0.0, "BF16 GEMM must be bit-exact across M!");
            }
        }

        // 3) Ragged GDN (conv1d + recurrence) packed(3) vs solo(1)
        {
            let kh = 16usize;
            let vh = 32usize;
            let kd = kh * 128;
            let vd = vh * 128;
            let cd = 2 * kd + vd;
            let qkvz_all = f32_to_bf16_vec(&det_vec(total_t * (cd + vd), 301, 0.3));
            let conv_w = f32_to_bf16_vec(&det_vec(cd * 4, 302, 0.3));
            let conv_st = f32_to_bf16_vec(&det_vec(cd * 3, 303, 0.3));
            let rec_st = det_vec(vh * 128 * 128, 304, 0.1);
            let a_all = f32_to_bf16_vec(&det_vec(total_t * vh, 305, 0.3));
            let b_all = f32_to_bf16_vec(&det_vec(total_t * vh, 306, 0.3));
            let a_log = f32_to_bf16_vec(&det_vec(vh, 307, 0.3));
            let dt_bias = f32_to_bf16_vec(&det_vec(vh, 308, 0.2));

            let mut d_cw = up(&stream, &conv_w);
            let mut d_cst = up(&stream, &conv_st);
            let mut d_rst = up(&stream, &rec_st);
            let mut d_alog = up(&stream, &a_log);
            let mut d_dt = up(&stream, &dt_bias);

            let mut cu = vec![0i32];
            let mut t2b = Vec::with_capacity(total_t);
            for (bi, &l) in lens.iter().enumerate() {
                t2b.extend(std::iter::repeat(bi as i32).take(l));
                cu.push(*cu.last().unwrap() + l as i32);
            }
            let d_cu = SeqLensBuf::upload(&stream, &cu).unwrap();
            let mut d_t2b_buf = zeros::<i32>(&stream, total_t);
            let d_t2b = TokToBranch::write_into(&stream, &mut d_t2b_buf, &cu, &t2b).unwrap();
            let mut ptr_buf = zeros::<u64>(&stream, 6);
            let mut packer = PtrPacker::with_capacity(6);
            let c_slot = packer
                .push_fixed((0..3).map(|_| d_cst.as_view()), cd * 3)
                .unwrap();
            let r_slot = packer
                .push_fixed((0..3).map(|_| d_rst.as_view()), vh * 128 * 128)
                .unwrap();
            let packed = packer.write_into(&stream, &mut ptr_buf).unwrap();

            let mut d_qkvz = up(&stream, &qkvz_all);
            let mut d_a = up(&stream, &a_all);
            let mut d_b = up(&stream, &b_all);
            let mut d_q = zeros::<bf16>(&stream, total_t * kd);
            let mut d_k = zeros::<bf16>(&stream, total_t * kd);
            let mut d_v = zeros::<bf16>(&stream, total_t * vd);
            let mut d_z = zeros::<bf16>(&stream, total_t * vd);
            let mut d_out_all = zeros::<bf16>(&stream, total_t * vd);

            gdn::gdn_conv1d_suffix_ragged(
                d_qkvz.as_view(),
                d_cw.as_view(),
                &d_cu.as_view(),
                &d_t2b,
                packed.get(c_slot),
                ConvOut {
                    q: d_q.as_view_mut(),
                    k: d_k.as_view_mut(),
                    v: d_v.as_view_mut(),
                    z: d_z.as_view_mut(),
                },
                kd,
                vd,
                &stream,
            )
            .expect("conv_all");
            gdn::gdn_recurrence(
                RecurrenceIn {
                    q: d_q.as_view(),
                    k: d_k.as_view(),
                    v: d_v.as_view(),
                    a_proj: d_a.as_view(),
                    b_proj: d_b.as_view(),
                    a_log: d_alog.as_view(),
                    dt_bias: d_dt.as_view(),
                },
                &d_cu.as_view(),
                Some(packed.get(r_slot)),
                RecurrenceFinalState::None,
                d_out_all.as_view_mut(),
                kh,
                vh,
                &stream,
            )
            .expect("rec_all");
            stream.synchronize().unwrap();
            let mut ho_all = vec![bf16::ZERO; total_t * vd];
            read(&stream, d_out_all.as_view(), &mut ho_all).unwrap();

            let mut off = 0usize;
            for (bi, &blen) in lens.iter().enumerate() {
                let d_qb = up(
                    &stream,
                    &qkvz_all[off * (cd + vd)..(off + blen) * (cd + vd)],
                );
                let mut d_ab = up(&stream, &a_all[off * vh..(off + blen) * vh]);
                let mut d_bb = up(&stream, &b_all[off * vh..(off + blen) * vh]);
                let cub = [0i32, blen as i32];
                let d_cub = SeqLensBuf::upload(&stream, &cub).unwrap();
                let mut d_t2bb_buf = zeros::<i32>(&stream, blen);
                let d_t2bb =
                    TokToBranch::write_into(&stream, &mut d_t2bb_buf, &cub, &vec![0i32; blen])
                        .unwrap();
                let mut pb = zeros::<u64>(&stream, 2);
                let mut pk = PtrPacker::with_capacity(2);
                let cs = pk.push_fixed([d_cst.as_view()], cd * 3).unwrap();
                let rs = pk.push_fixed([d_rst.as_view()], vh * 128 * 128).unwrap();
                let p = pk.write_into(&stream, &mut pb).unwrap();
                let mut d_ob = zeros::<bf16>(&stream, blen * vd);
                gdn::gdn_conv1d_suffix_ragged(
                    d_qb.as_view(),
                    d_cw.as_view(),
                    &d_cub.as_view(),
                    &d_t2bb,
                    p.get(cs),
                    ConvOut {
                        q: d_q.as_view_mut(),
                        k: d_k.as_view_mut(),
                        v: d_v.as_view_mut(),
                        z: d_z.as_view_mut(),
                    },
                    kd,
                    vd,
                    &stream,
                )
                .expect("conv_b");
                gdn::gdn_recurrence(
                    RecurrenceIn {
                        q: d_q.as_view(),
                        k: d_k.as_view(),
                        v: d_v.as_view(),
                        a_proj: d_ab.as_view(),
                        b_proj: d_bb.as_view(),
                        a_log: d_alog.as_view(),
                        dt_bias: d_dt.as_view(),
                    },
                    &d_cub.as_view(),
                    Some(p.get(rs)),
                    RecurrenceFinalState::None,
                    d_ob.as_view_mut(),
                    kh,
                    vh,
                    &stream,
                )
                .expect("rec_b");
                stream.synchronize().unwrap();
                let mut hob = vec![bf16::ZERO; blen * vd];
                read(&stream, d_ob.as_view(), &mut hob).unwrap();
                let mut max_d = 0.0_f32;
                for i in 0..(blen * vd) {
                    max_d = max_d.max((ho_all[off * vd + i].to_f32() - hob[i].to_f32()).abs());
                }
                println!("GDN ragged branch {bi} (len={blen}): max_diff = {max_d:.6e}");
                assert_eq!(max_d, 0.0, "GDN ragged branch {bi} diverged!");
                off += blen;
            }
        }

        // 4) Ragged Split-KV Full Attention packed(3) vs solo(1)
        {
            let qh = 16usize;
            let kvh = 4usize;
            let hd = 256usize;
            let kp = f32_to_bf16_vec(&det_vec(kvh * p_len * hd, 401, 0.3));
            let vp = f32_to_bf16_vec(&det_vec(kvh * p_len * hd, 402, 0.3));
            let qs = f32_to_bf16_vec(&det_vec(total_t * qh * hd, 403, 0.3));
            let gs = f32_to_bf16_vec(&det_vec(total_t * qh * hd, 404, 0.5));
            let ks = f32_to_bf16_vec(&det_vec(total_t * kvh * hd, 405, 0.3));
            let vs = f32_to_bf16_vec(&det_vec(total_t * kvh * hd, 406, 0.3));

            let mut d_kp = up(&stream, &kp);
            let mut d_vp = up(&stream, &vp);
            let mut d_qs = up(&stream, &qs);
            let mut d_gs = up(&stream, &gs);
            let mut d_ks = up(&stream, &ks);
            let mut d_vs = up(&stream, &vs);
            let mut d_out_all = zeros::<bf16>(&stream, total_t * qh * hd);

            let mut cu = vec![0i32];
            for &l in &lens {
                cu.push(*cu.last().unwrap() + l as i32);
            }
            let d_cu = SeqLensBuf::upload(&stream, &cu).unwrap();
            let pl = [p_len as i32; 3];
            let mut d_pl_buf = zeros::<i32>(&stream, 3);
            let d_pl = PrefixLens::write_into(&stream, &mut d_pl_buf, &pl).unwrap();
            let mut ptr_buf = zeros::<u64>(&stream, 6);
            let mut packer = PtrPacker::with_capacity(6);
            let k_slot = packer
                .push_scaled((0..3).map(|_| d_kp.as_view()), &d_pl, kvh * hd)
                .unwrap();
            let v_slot = packer
                .push_scaled((0..3).map(|_| d_vp.as_view()), &d_pl, kvh * hd)
                .unwrap();
            let packed = packer.write_into(&stream, &mut ptr_buf).unwrap();

            attention::attn_suffix_splitkv_d256(
                SuffixIn {
                    q: d_qs.as_view(),
                    gate: d_gs.as_view(),
                    k: d_ks.as_view(),
                    v: d_vs.as_view(),
                },
                &d_cu.as_view(),
                &d_pl,
                packed.get(k_slot),
                packed.get(v_slot),
                d_out_all.as_view_mut(),
                qh,
                kvh,
                false,
                &stream,
            )
            .expect("attn_all");
            stream.synchronize().unwrap();
            let mut ho_all = vec![bf16::ZERO; total_t * qh * hd];
            read(&stream, d_out_all.as_view(), &mut ho_all).unwrap();

            let mut off = 0usize;
            for (bi, &blen) in lens.iter().enumerate() {
                let d_qb = up(&stream, &qs[off * qh * hd..(off + blen) * qh * hd]);
                let d_gb = up(&stream, &gs[off * qh * hd..(off + blen) * qh * hd]);
                let d_kb = up(&stream, &ks[off * kvh * hd..(off + blen) * kvh * hd]);
                let d_vb = up(&stream, &vs[off * kvh * hd..(off + blen) * kvh * hd]);
                let d_cub = SeqLensBuf::upload(&stream, &[0i32, blen as i32]).unwrap();
                let plb = [p_len as i32];
                let mut d_plb_buf = zeros::<i32>(&stream, 1);
                let d_plb = PrefixLens::write_into(&stream, &mut d_plb_buf, &plb).unwrap();
                let mut pb = zeros::<u64>(&stream, 2);
                let mut pk = PtrPacker::with_capacity(2);
                let ks = pk.push_scaled([d_kp.as_view()], &d_plb, kvh * hd).unwrap();
                let vs = pk.push_scaled([d_vp.as_view()], &d_plb, kvh * hd).unwrap();
                let p = pk.write_into(&stream, &mut pb).unwrap();
                let mut d_ob = zeros::<bf16>(&stream, blen * qh * hd);
                attention::attn_suffix_splitkv_d256(
                    SuffixIn {
                        q: d_qb.as_view(),
                        gate: d_gb.as_view(),
                        k: d_kb.as_view(),
                        v: d_vb.as_view(),
                    },
                    &d_cub.as_view(),
                    &d_plb,
                    p.get(ks),
                    p.get(vs),
                    d_ob.as_view_mut(),
                    qh,
                    kvh,
                    false,
                    &stream,
                )
                .expect("attn_b");
                stream.synchronize().unwrap();
                let mut hob = vec![bf16::ZERO; blen * qh * hd];
                read(&stream, d_ob.as_view(), &mut hob).unwrap();
                let mut max_d = 0.0_f32;
                for i in 0..(blen * qh * hd) {
                    max_d = max_d.max((ho_all[off * qh * hd + i].to_f32() - hob[i].to_f32()).abs());
                }
                println!("ATTN splitkv branch {bi} (len={blen}): max_diff = {max_d:.6e}");
                assert_eq!(max_d, 0.0, "ATTN splitkv branch {bi} diverged!");
                off += blen;
            }
        }
    }

    #[test]
    fn test_gpu_block_reduce_war_and_fused_kernels() {
        let _ = init_device(0).unwrap();
        let stream = new_stream().unwrap();

        // 1) Stress-test back-to-back block_reduce_sum -> block_reduce_max in rmsnorm_zc_fused (H=4096 INT8)
        let m = 29usize;
        let m_pad = 32usize;
        let h = 4096usize;
        let x0 = f32_to_bf16_vec(&det_vec(m * h, 501, 1.5));
        let delta = f32_to_bf16_vec(&det_vec(m * h, 502, 0.5));
        let w = f32_to_bf16_vec(&det_vec(h, 503, 0.3));
        let mut d_delta = up(&stream, &delta);
        let mut d_w = up(&stream, &w);
        let mut d_q = zeros::<u8>(&stream, m_pad * h);
        let mut d_s = zeros::<f32>(&stream, m_pad);

        let mut ref_q = vec![0u8; m_pad * h];
        let mut ref_s = vec![0.0f32; m_pad];
        for iter in 0..25 {
            let mut d_res = up(&stream, &x0);
            {
                norm::rmsnorm_zc_fused(
                    d_res.as_view_mut(),
                    Some(d_delta.as_view()),
                    d_w.as_view(),
                    None,
                    Some(QuantOut {
                        mode: QuantMode::Int8,
                        q: d_q.as_view_mut(),
                        scales: d_s.as_view_mut(),
                    }),
                    m,
                    m_pad,
                    h,
                    1e-6,
                    &stream,
                )
                .expect("rmsnorm_war_stress");
            }
            stream.synchronize().unwrap();
            let mut got_q = vec![0u8; m_pad * h];
            let mut got_s = vec![0.0f32; m_pad];
            read(&stream, d_q.as_view(), &mut got_q).unwrap();
            read(&stream, d_s.as_view(), &mut got_s).unwrap();
            if iter == 0 {
                // Verify padding rows [m..m_pad) are zeroed!
                for r in m..m_pad {
                    assert_eq!(got_s[r], 0.0, "padding scale row {r} not zeroed");
                    assert!(
                        got_q[r * h..(r + 1) * h].iter().all(|&v| v == 0),
                        "padding q row {r} not zeroed"
                    );
                }
                ref_q = got_q;
                ref_s = got_s;
            } else {
                assert_eq!(got_q, ref_q, "rmsnorm WAR race detected at iter {iter}");
                assert_eq!(
                    got_s, ref_s,
                    "rmsnorm scale WAR race detected at iter {iter}"
                );
            }
        }

        // 2) Stress-test back-to-back block_reduce_sum in Vision layernorm_bf16 (H=1152)
        let mv = 64usize;
        let hv = 1152usize;
        let xv = f32_to_bf16_vec(&det_vec(mv * hv, 601, 1.2));
        let wv = f32_to_bf16_vec(&det_vec(hv, 602, 0.8));
        let bv = f32_to_bf16_vec(&det_vec(hv, 603, 0.2));
        let mut d_xv = up(&stream, &xv);
        let mut d_wv = up(&stream, &wv);
        let mut d_bv = up(&stream, &bv);
        let mut d_ov = zeros::<bf16>(&stream, mv * hv);

        let mut ref_ln = vec![bf16::ZERO; mv * hv];
        for iter in 0..25 {
            {
                norm::layernorm(
                    d_xv.as_view(),
                    d_wv.as_view(),
                    d_bv.as_view(),
                    d_ov.as_view_mut(),
                    mv,
                    hv,
                    1e-6,
                    &stream,
                )
                .expect("layernorm_war_stress");
            }
            stream.synchronize().unwrap();
            let mut got_ln = vec![bf16::ZERO; mv * hv];
            read(&stream, d_ov.as_view(), &mut got_ln).unwrap();
            if iter == 0 {
                ref_ln = got_ln;
            } else {
                assert_eq!(got_ln, ref_ln, "layernorm WAR race detected at iter {iter}");
            }
        }

        // 3) Verify 4-branch tiled slot_readout_f32 is 0.0 bit-identical across B=1 vs B=7
        let b_tot = 7usize;
        let n_slots = 256usize;
        let h_f32 = det_vec(b_tot * h, 701, 1.0);
        let sw_f32 = det_vec(n_slots * h, 702, 0.3);
        let mut d_h = up(&stream, &h_f32);
        let mut d_sw = up(&stream, &sw_f32);
        let mut d_out_all = zeros::<f32>(&stream, b_tot * n_slots);
        {
            mlp::slot_readout(
                d_h.as_view(),
                d_sw.as_view(),
                d_out_all.as_view_mut(),
                b_tot,
                n_slots,
                h,
                &stream,
            )
            .expect("slot_readout_all");
        }
        stream.synchronize().unwrap();
        let mut h_all = vec![0.0f32; b_tot * n_slots];
        read(&stream, d_out_all.as_view(), &mut h_all).unwrap();

        for bi in 0..b_tot {
            let mut d_hb = up(&stream, &h_f32[bi * h..(bi + 1) * h]);
            let mut d_ob = zeros::<f32>(&stream, n_slots);
            {
                mlp::slot_readout(
                    d_hb.as_view(),
                    d_sw.as_view(),
                    d_ob.as_view_mut(),
                    1,
                    n_slots,
                    h,
                    &stream,
                )
                .expect("slot_readout_solo");
            }
            stream.synchronize().unwrap();
            let mut hb = vec![0.0f32; n_slots];
            read(&stream, d_ob.as_view(), &mut hb).unwrap();
            assert_eq!(
                &h_all[bi * n_slots..(bi + 1) * n_slots],
                &hb[..],
                "slot_readout branch {bi} drifted!"
            );
        }
    }

    #[test]
    fn test_gpu_tc_attention_multitile_and_vision_d72() {
        let _ = init_device(0).unwrap();
        let stream = new_stream().unwrap();

        // 1) Multi-tile D=256 (crosses BQ=16/8 & BK=32 boundaries: p_len=71, s_len=45, 4:1 GQA)
        let p_len = 71usize;
        let s_len = 45usize;
        let qh = 8usize;
        let kvh = 2usize;
        let hd = 256usize;
        let group = qh / kvh;
        let scale = 1.0_f64 / (hd as f64).sqrt();

        let kp = f32_to_bf16_vec(&det_vec(kvh * p_len * hd, 811, 0.3));
        let vp = f32_to_bf16_vec(&det_vec(kvh * p_len * hd, 812, 0.3));
        let qp = f32_to_bf16_vec(&det_vec(p_len * qh * hd, 813, 0.3));
        let gp = f32_to_bf16_vec(&det_vec(p_len * qh * hd, 814, 0.5));
        let qs = f32_to_bf16_vec(&det_vec(s_len * qh * hd, 815, 0.3));
        let gs = f32_to_bf16_vec(&det_vec(s_len * qh * hd, 816, 0.5));
        let ks = f32_to_bf16_vec(&det_vec(s_len * kvh * hd, 817, 0.3));
        let vs = f32_to_bf16_vec(&det_vec(s_len * kvh * hd, 818, 0.3));

        let mut d_kp = up(&stream, &kp);
        let mut d_vp = up(&stream, &vp);
        let mut d_qp = up(&stream, &qp);
        let mut d_gp = up(&stream, &gp);
        let mut d_op = zeros::<bf16>(&stream, p_len * qh * hd);
        let mut d_qs = up(&stream, &qs);
        let mut d_gs = up(&stream, &gs);
        let mut d_ks = up(&stream, &ks);
        let mut d_vs = up(&stream, &vs);
        let mut d_os = zeros::<bf16>(&stream, s_len * qh * hd);
        let d_cu = SeqLensBuf::upload(&stream, &[0i32, s_len as i32]).unwrap();
        let pl = [p_len as i32];
        let mut d_pl_buf = zeros::<i32>(&stream, 1);
        let d_pl = PrefixLens::write_into(&stream, &mut d_pl_buf, &pl).unwrap();
        let mut ptr_buf = zeros::<u64>(&stream, 2);
        let mut packer = PtrPacker::with_capacity(2);
        let k_slot = packer
            .push_scaled([d_kp.as_view()], &d_pl, kvh * hd)
            .unwrap();
        let v_slot = packer
            .push_scaled([d_vp.as_view()], &d_pl, kvh * hd)
            .unwrap();
        let packed = packer.write_into(&stream, &mut ptr_buf).unwrap();

        for is_causal in [0i32, 1i32] {
            attention::attn_prefill_d256(
                d_qp.as_view(),
                d_gp.as_view(),
                d_kp.as_view(),
                d_vp.as_view(),
                d_op.as_view_mut(),
                p_len,
                qh,
                kvh,
                is_causal != 0,
                &stream,
            )
            .expect("tc_prefill_multitile");
            attention::attn_suffix_splitkv_d256(
                SuffixIn {
                    q: d_qs.as_view(),
                    gate: d_gs.as_view(),
                    k: d_ks.as_view(),
                    v: d_vs.as_view(),
                },
                &d_cu.as_view(),
                &d_pl,
                packed.get(k_slot),
                packed.get(v_slot),
                d_os.as_view_mut(),
                qh,
                kvh,
                is_causal != 0,
                &stream,
            )
            .expect("tc_suffix_multitile");
            stream.synchronize().unwrap();
            let mut hop = vec![bf16::ZERO; p_len * qh * hd];
            let mut hos = vec![bf16::ZERO; s_len * qh * hd];
            read(&stream, d_op.as_view(), &mut hop).unwrap();
            read(&stream, d_os.as_view(), &mut hos).unwrap();

            // Check sampled boundary tokens (0, 15, 16, 31, 32, 63, 70) in prefill
            let mut max_p_err = 0.0_f64;
            for &t in &[0usize, 15, 16, 31, 32, 63, 70] {
                let lim = if is_causal != 0 { t + 1 } else { p_len };
                for h in 0..qh {
                    let kh = h / group;
                    let mut sc = vec![0.0_f64; lim];
                    let mut mx = f64::NEG_INFINITY;
                    for j in 0..lim {
                        let mut dot = 0.0_f64;
                        for d in 0..hd {
                            dot += (qp[(t * qh + h) * hd + d].to_f32() as f64)
                                * (kp[(kh * p_len + j) * hd + d].to_f32() as f64);
                        }
                        sc[j] = dot * scale;
                        mx = mx.max(sc[j]);
                    }
                    let mut l = 0.0_f64;
                    for v in &mut sc {
                        *v = (*v - mx).exp();
                        l += *v;
                    }
                    for d in 0..hd {
                        let mut acc = 0.0_f64;
                        for j in 0..lim {
                            acc += (sc[j] / l) * (vp[(kh * p_len + j) * hd + d].to_f32() as f64);
                        }
                        let g = gp[(t * qh + h) * hd + d].to_f32() as f64;
                        let exp = acc / (1.0 + (-g).exp());
                        let got = hop[(t * qh + h) * hd + d].to_f32() as f64;
                        max_p_err = max_p_err.max((got - exp).abs());
                    }
                }
            }
            assert!(
                max_p_err < 1.5e-2,
                "multi-tile prefill err (is_causal={is_causal}): {max_p_err}"
            );

            // Check sampled boundary tokens (0, 7, 8, 31, 32, 44) in suffix
            let mut max_s_err = 0.0_f64;
            for &t in &[0usize, 7, 8, 31, 32, 44] {
                let slim = if is_causal != 0 { t + 1 } else { s_len };
                for h in 0..qh {
                    let kh = h / group;
                    let mut sc = Vec::with_capacity(p_len + slim);
                    let mut mx = f64::NEG_INFINITY;
                    for j in 0..p_len {
                        let mut dot = 0.0_f64;
                        for d in 0..hd {
                            dot += (qs[(t * qh + h) * hd + d].to_f32() as f64)
                                * (kp[(kh * p_len + j) * hd + d].to_f32() as f64);
                        }
                        let v = dot * scale;
                        sc.push(v);
                        mx = mx.max(v);
                    }
                    for j in 0..slim {
                        let mut dot = 0.0_f64;
                        for d in 0..hd {
                            dot += (qs[(t * qh + h) * hd + d].to_f32() as f64)
                                * (ks[(j * kvh + kh) * hd + d].to_f32() as f64);
                        }
                        let v = dot * scale;
                        sc.push(v);
                        mx = mx.max(v);
                    }
                    let mut l = 0.0_f64;
                    for v in &mut sc {
                        *v = (*v - mx).exp();
                        l += *v;
                    }
                    for d in 0..hd {
                        let mut acc = 0.0_f64;
                        for j in 0..p_len {
                            acc += (sc[j] / l) * (vp[(kh * p_len + j) * hd + d].to_f32() as f64);
                        }
                        for j in 0..slim {
                            acc +=
                                (sc[p_len + j] / l) * (vs[(j * kvh + kh) * hd + d].to_f32() as f64);
                        }
                        let g = gs[(t * qh + h) * hd + d].to_f32() as f64;
                        let exp = acc / (1.0 + (-g).exp());
                        let got = hos[(t * qh + h) * hd + d].to_f32() as f64;
                        max_s_err = max_s_err.max((got - exp).abs());
                    }
                }
            }
            assert!(
                max_s_err < 1.5e-2,
                "multi-tile suffix err (is_causal={is_causal}): {max_s_err}"
            );
        }

        // 2) Ragged multi-segment Vision D=72 Tensor Core attention (seg_lens=[17, 73] -> crosses BQ=64 & BK=32!)
        let seg_lens = [17usize, 73];
        let total_v: usize = seg_lens.iter().sum();
        let nh = 4usize;
        let vd = 72usize;
        let vscale = 1.0_f64 / (vd as f64).sqrt();
        let vq = f32_to_bf16_vec(&det_vec(total_v * nh * vd, 901, 0.35));
        let vk = f32_to_bf16_vec(&det_vec(total_v * nh * vd, 902, 0.35));
        let vv = f32_to_bf16_vec(&det_vec(total_v * nh * vd, 903, 0.35));
        let cu_v = [0i32, seg_lens[0] as i32, total_v as i32];

        let mut d_vq = up(&stream, &vq);
        let mut d_vk = up(&stream, &vk);
        let mut d_vv = up(&stream, &vv);
        let d_cu_v = SeqLensBuf::upload(&stream, &cu_v).unwrap();
        let mut d_vo = zeros::<bf16>(&stream, total_v * nh * vd);

        attention::vision_attn_varlen(
            d_vq.as_view(),
            d_vk.as_view(),
            d_vv.as_view(),
            &d_cu_v.as_view(),
            d_vo.as_view_mut(),
            nh,
            vd,
            &stream,
        )
        .expect("tc_vision_attn_d72");
        stream.synchronize().unwrap();
        let mut hvo = vec![bf16::ZERO; total_v * nh * vd];
        read(&stream, d_vo.as_view(), &mut hvo).unwrap();

        let mut max_v_err = 0.0_f64;
        for (si, &slen) in seg_lens.iter().enumerate() {
            let s0 = cu_v[si] as usize;
            for t in 0..slen {
                for h in 0..nh {
                    let mut sc = vec![0.0_f64; slen];
                    let mut mx = f64::NEG_INFINITY;
                    for j in 0..slen {
                        let mut dot = 0.0_f64;
                        for d in 0..vd {
                            dot += (vq[((s0 + t) * nh + h) * vd + d].to_f32() as f64)
                                * (vk[((s0 + j) * nh + h) * vd + d].to_f32() as f64);
                        }
                        sc[j] = dot * vscale;
                        mx = mx.max(sc[j]);
                    }
                    let mut l = 0.0_f64;
                    for v in &mut sc {
                        *v = (*v - mx).exp();
                        l += *v;
                    }
                    for d in 0..vd {
                        let mut acc = 0.0_f64;
                        for j in 0..slen {
                            acc += (sc[j] / l) * (vv[((s0 + j) * nh + h) * vd + d].to_f32() as f64);
                        }
                        let got = hvo[((s0 + t) * nh + h) * vd + d].to_f32() as f64;
                        max_v_err = max_v_err.max((got - acc).abs());
                    }
                }
            }
        }
        println!("Vision TC varlen D=72 max_err = {max_v_err:.6e}");
        assert!(
            max_v_err < 1.5e-2,
            "vision D=72 TC attention error too large: {max_v_err}"
        );

        // 3) Ragged multi-segment Vision D=64 Tensor Core attention (joey-1 ViT)
        let vd64 = 64usize;
        let vscale64 = 1.0_f64 / (vd64 as f64).sqrt();
        let vq64 = f32_to_bf16_vec(&det_vec(total_v * nh * vd64, 911, 0.35));
        let vk64 = f32_to_bf16_vec(&det_vec(total_v * nh * vd64, 912, 0.35));
        let vv64 = f32_to_bf16_vec(&det_vec(total_v * nh * vd64, 913, 0.35));
        let d_vq64 = up(&stream, &vq64);
        let d_vk64 = up(&stream, &vk64);
        let d_vv64 = up(&stream, &vv64);
        let mut d_vo64 = zeros::<bf16>(&stream, total_v * nh * vd64);

        attention::vision_attn_varlen(
            d_vq64.as_view(),
            d_vk64.as_view(),
            d_vv64.as_view(),
            &d_cu_v.as_view(),
            d_vo64.as_view_mut(),
            nh,
            vd64,
            &stream,
        )
        .expect("tc_vision_attn_d64");
        stream.synchronize().unwrap();
        let mut hvo64 = vec![bf16::ZERO; total_v * nh * vd64];
        read(&stream, d_vo64.as_view(), &mut hvo64).unwrap();

        let mut max_v64_err = 0.0_f64;
        for (si, &slen) in seg_lens.iter().enumerate() {
            let s0 = cu_v[si] as usize;
            for t in 0..slen {
                for h in 0..nh {
                    let mut sc = vec![0.0_f64; slen];
                    let mut mx = f64::NEG_INFINITY;
                    for j in 0..slen {
                        let mut dot = 0.0_f64;
                        for d in 0..vd64 {
                            dot += (vq64[((s0 + t) * nh + h) * vd64 + d].to_f32() as f64)
                                * (vk64[((s0 + j) * nh + h) * vd64 + d].to_f32() as f64);
                        }
                        sc[j] = dot * vscale64;
                        mx = mx.max(sc[j]);
                    }
                    let mut l = 0.0_f64;
                    for v in &mut sc {
                        *v = (*v - mx).exp();
                        l += *v;
                    }
                    for d in 0..vd64 {
                        let mut acc = 0.0_f64;
                        for j in 0..slen {
                            acc += (sc[j] / l)
                                * (vv64[((s0 + j) * nh + h) * vd64 + d].to_f32() as f64);
                        }
                        let got = hvo64[((s0 + t) * nh + h) * vd64 + d].to_f32() as f64;
                        max_v64_err = max_v64_err.max((got - acc).abs());
                    }
                }
            }
        }
        println!("Vision TC varlen D=64 max_err = {max_v64_err:.6e}");
        assert!(
            max_v64_err < 1.5e-2,
            "vision D=64 TC attention error too large: {max_v64_err}"
        );
    }

    /// Verifies `mammoth-1` GQA 6:1 TC attention (prefill & split-KV suffix, bidirectional &
    /// causal) against a double-precision CPU reference.
    #[test]
    fn test_gqa6_tc_attention() {
        let _gpu = init_device(0).expect("CUDA device 0");
        let stream = new_stream().unwrap();
        let d = 256usize;
        let qh = 12usize; // 2 KV heads x 6 Q heads/KV
        let kvh = 2usize;
        let scale = 1.0_f64 / (d as f64).sqrt();

        // 1) Prefill T=39 (crosses BQ=8 & BK=32) in both bidirectional and causal modes.
        let t_len = 39usize;
        let q = f32_to_bf16_vec(&det_vec(t_len * qh * d, 921, 0.3));
        let gate = f32_to_bf16_vec(&det_vec(t_len * qh * d, 922, 0.4));
        let k = f32_to_bf16_vec(&det_vec(kvh * t_len * d, 923, 0.3));
        let v = f32_to_bf16_vec(&det_vec(kvh * t_len * d, 924, 0.3));
        let d_q = up(&stream, &q);
        let d_g = up(&stream, &gate);
        let d_k = up(&stream, &k);
        let d_v = up(&stream, &v);
        let mut d_o = zeros::<bf16>(&stream, t_len * qh * d);

        for causal in [false, true] {
            attention::attn_prefill_d256(
                d_q.as_view(),
                d_g.as_view(),
                d_k.as_view(),
                d_v.as_view(),
                d_o.as_view_mut(),
                t_len,
                qh,
                kvh,
                causal,
                &stream,
            )
            .expect("gqa6 prefill");
            stream.synchronize().unwrap();
            let mut ho = vec![bf16::ZERO; t_len * qh * d];
            read(&stream, d_o.as_view(), &mut ho).unwrap();

            let mut max_err = 0.0_f64;
            for t in 0..t_len {
                let k_lim = if causal { t + 1 } else { t_len };
                for h in 0..qh {
                    let kh = h / 6;
                    let mut sc = vec![0.0_f64; k_lim];
                    let mut mx = f64::NEG_INFINITY;
                    for j in 0..k_lim {
                        let mut dot = 0.0_f64;
                        for c in 0..d {
                            dot += (q[(t * qh + h) * d + c].to_f32() as f64)
                                * (k[(kh * t_len + j) * d + c].to_f32() as f64);
                        }
                        sc[j] = dot * scale;
                        mx = mx.max(sc[j]);
                    }
                    let mut l = 0.0_f64;
                    for s in &mut sc {
                        *s = (*s - mx).exp();
                        l += *s;
                    }
                    for c in 0..d {
                        let mut acc = 0.0_f64;
                        for j in 0..k_lim {
                            acc += (sc[j] / l) * (v[(kh * t_len + j) * d + c].to_f32() as f64);
                        }
                        let g = gate[(t * qh + h) * d + c].to_f32() as f64;
                        let exp = acc * (1.0 / (1.0 + (-g).exp()));
                        let got = ho[(t * qh + h) * d + c].to_f32() as f64;
                        max_err = max_err.max((got - exp).abs());
                    }
                }
            }
            println!("GQA6 prefill (causal={causal}) max_err = {max_err:.6e}");
            assert!(
                max_err < 1.5e-2,
                "gqa6 prefill (causal={causal}) error too large: {max_err}"
            );
        }

        // 2) Split-KV ragged suffix (2 branches: P=37/S=11 and P=13/S=5)
        let p_lens = [37usize, 13];
        let s_lens = [11usize, 5];
        let total_s: usize = s_lens.iter().sum();
        let cu_s = [0i32, s_lens[0] as i32, total_s as i32];
        let p_lens_i32 = [p_lens[0] as i32, p_lens[1] as i32];

        let pk0 = f32_to_bf16_vec(&det_vec(kvh * p_lens[0] * d, 931, 0.3));
        let pv0 = f32_to_bf16_vec(&det_vec(kvh * p_lens[0] * d, 932, 0.3));
        let pk1 = f32_to_bf16_vec(&det_vec(kvh * p_lens[1] * d, 933, 0.3));
        let pv1 = f32_to_bf16_vec(&det_vec(kvh * p_lens[1] * d, 934, 0.3));
        let qs = f32_to_bf16_vec(&det_vec(total_s * qh * d, 935, 0.3));
        let gs = f32_to_bf16_vec(&det_vec(total_s * qh * d, 936, 0.4));
        let ks = f32_to_bf16_vec(&det_vec(total_s * kvh * d, 937, 0.3));
        let vs = f32_to_bf16_vec(&det_vec(total_s * kvh * d, 938, 0.3));

        let d_pk0 = up(&stream, &pk0);
        let d_pv0 = up(&stream, &pv0);
        let d_pk1 = up(&stream, &pk1);
        let d_pv1 = up(&stream, &pv1);
        let d_qs = up(&stream, &qs);
        let d_gs = up(&stream, &gs);
        let d_ks = up(&stream, &ks);
        let d_vs = up(&stream, &vs);
        let d_cu = SeqLensBuf::upload(&stream, &cu_s).unwrap();
        let mut d_pl_buf = zeros::<i32>(&stream, 2);
        let d_pl = PrefixLens::write_into(&stream, &mut d_pl_buf, &p_lens_i32).unwrap();
        let mut packer = PtrPacker::with_capacity(4);
        let k_slot = packer
            .push_fixed([d_pk0.as_view(), d_pk1.as_view()], kvh * d)
            .unwrap();
        let v_slot = packer
            .push_fixed([d_pv0.as_view(), d_pv1.as_view()], kvh * d)
            .unwrap();
        let mut d_ptrs_buf = zeros::<u64>(&stream, 4);
        let packed = packer.write_into(&stream, &mut d_ptrs_buf).unwrap();
        let mut d_os = zeros::<bf16>(&stream, total_s * qh * d);

        let pks = [&pk0, &pk1];
        let pvs = [&pv0, &pv1];
        for causal in [false, true] {
            attention::attn_suffix_splitkv_d256(
                attention::SuffixIn {
                    q: d_qs.as_view(),
                    gate: d_gs.as_view(),
                    k: d_ks.as_view(),
                    v: d_vs.as_view(),
                },
                &d_cu.as_view(),
                &d_pl,
                packed.get(k_slot),
                packed.get(v_slot),
                d_os.as_view_mut(),
                qh,
                kvh,
                causal,
                &stream,
            )
            .expect("gqa6 suffix");
            stream.synchronize().unwrap();
            let mut hos = vec![bf16::ZERO; total_s * qh * d];
            read(&stream, d_os.as_view(), &mut hos).unwrap();

            let mut max_err = 0.0_f64;
            for b in 0..2 {
                let s0 = cu_s[b] as usize;
                let sl = s_lens[b];
                let pl = p_lens[b];
                for t in 0..sl {
                    let s_lim = if causal { t + 1 } else { sl };
                    for h in 0..qh {
                        let kh = h / 6;
                        let mut sc = Vec::with_capacity(pl + s_lim);
                        let mut mx = f64::NEG_INFINITY;
                        for j in 0..pl {
                            let mut dot = 0.0_f64;
                            for c in 0..d {
                                dot += (qs[((s0 + t) * qh + h) * d + c].to_f32() as f64)
                                    * (pks[b][(kh * pl + j) * d + c].to_f32() as f64);
                            }
                            let v = dot * scale;
                            mx = mx.max(v);
                            sc.push(v);
                        }
                        for j in 0..s_lim {
                            let mut dot = 0.0_f64;
                            for c in 0..d {
                                dot += (qs[((s0 + t) * qh + h) * d + c].to_f32() as f64)
                                    * (ks[((s0 + j) * kvh + kh) * d + c].to_f32() as f64);
                            }
                            let v = dot * scale;
                            mx = mx.max(v);
                            sc.push(v);
                        }
                        let mut l = 0.0_f64;
                        for s in &mut sc {
                            *s = (*s - mx).exp();
                            l += *s;
                        }
                        for c in 0..d {
                            let mut acc = 0.0_f64;
                            for j in 0..pl {
                                acc +=
                                    (sc[j] / l) * (pvs[b][(kh * pl + j) * d + c].to_f32() as f64);
                            }
                            for j in 0..s_lim {
                                acc += (sc[pl + j] / l)
                                    * (vs[((s0 + j) * kvh + kh) * d + c].to_f32() as f64);
                            }
                            let g = gs[((s0 + t) * qh + h) * d + c].to_f32() as f64;
                            let exp = acc * (1.0 / (1.0 + (-g).exp()));
                            let got = hos[((s0 + t) * qh + h) * d + c].to_f32() as f64;
                            max_err = max_err.max((got - exp).abs());
                        }
                    }
                }
            }
            println!("GQA6 suffix (causal={causal}) max_err = {max_err:.6e}");
            assert!(
                max_err < 1.5e-2,
                "gqa6 suffix (causal={causal}) error too large: {max_err}"
            );
        }
    }

    /// Verifies the fast Hadamard INT8 kernels for `joey-1` (K=2048, 6144) and `mammoth-1`
    /// (K=5120, 6144, 17408) are bit-identical to the generic shared-memory kernel.
    #[test]
    fn test_hadamard_multimodel_bit_exact() {
        let _gpu = init_device(0).expect("CUDA device 0");
        let stream = new_stream().unwrap();
        let m = 5usize;
        let m_pad = 8usize;
        for &k in &[2048usize, 4096, 5120, 6144, 12288, 17408] {
            let block = quant::hadamard_block_size(k);
            let x = f32_to_bf16_vec(&det_vec(m * k, 950 + k as u64, 0.7));
            let d_x = up(&stream, &x);
            let mut d_q_fast = zeros::<u8>(&stream, m_pad * k);
            let mut d_s_fast = zeros::<f32>(&stream, m_pad);
            let mut d_q_gen = zeros::<u8>(&stream, m_pad * k);
            let mut d_s_gen = zeros::<f32>(&stream, m_pad);

            quant::hadamard_quantize_rows_int8(
                d_x.as_view(),
                d_q_fast.as_view_mut(),
                d_s_fast.as_view_mut(),
                m,
                m_pad,
                k,
                &stream,
            )
            .expect("fast hadamard");
            quant::hadamard_quantize_rows_int8_generic(
                d_x.as_view(),
                d_q_gen.as_view_mut(),
                d_s_gen.as_view_mut(),
                m,
                m_pad,
                k,
                block,
                &stream,
            )
            .expect("generic hadamard");
            stream.synchronize().unwrap();

            let mut q_fast = vec![0u8; m_pad * k];
            let mut q_gen = vec![0u8; m_pad * k];
            let mut s_fast = vec![0.0f32; m_pad];
            let mut s_gen = vec![0.0f32; m_pad];
            read(&stream, d_q_fast.as_view(), &mut q_fast).unwrap();
            read(&stream, d_q_gen.as_view(), &mut q_gen).unwrap();
            read(&stream, d_s_fast.as_view(), &mut s_fast).unwrap();
            read(&stream, d_s_gen.as_view(), &mut s_gen).unwrap();

            assert_eq!(s_fast, s_gen, "scales mismatch at K={k} (block={block})");
            assert_eq!(
                q_fast, q_gen,
                "int8 bytes mismatch at K={k} (block={block})"
            );
        }
    }
}
