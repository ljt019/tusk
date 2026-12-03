use crate::engine::{ElephantEngine, SuffixBranch};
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
    use crate::cuda::{CublasContext, CudaStream, DeviceBuffer, cuda_check, ffi, init_device};
    use half::bf16;
    use std::ffi::c_void;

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
        let stream = CudaStream::new().unwrap();
        let cublas = CublasContext::new(0).unwrap();

        let n = 256usize;
        let k = 512usize;
        let w_f32 = det_vec(n * k, 11, 0.5);
        let w_bf16 = f32_to_bf16_vec(&w_f32);
        let d_w_bf16 = DeviceBuffer::from_slice(&w_bf16).unwrap();

        // Quantize weights to INT8
        let d_w_i8 = DeviceBuffer::alloc(n * k).unwrap();
        let d_sw_i8 = DeviceBuffer::alloc(n * 4).unwrap();
        unsafe {
            cuda_check(
                ffi::tusk_hadamard_quantize_rows_int8(
                    d_w_bf16.as_ptr(),
                    d_w_i8.as_mut_ptr(),
                    d_sw_i8.as_mut_ptr() as *mut f32,
                    n as i32,
                    n as i32,
                    k as i32,
                    stream.raw(),
                ),
                "quantize_rows_int8",
            )
            .unwrap();
        }

        // Test arbitrary unaligned M values: 1, 3, 7, 16, 33
        for m in [1usize, 3, 7, 16, 33] {
            let x_f32 = det_vec(m * k, 100 + m as u64, 0.8);
            let x_bf16 = f32_to_bf16_vec(&x_f32);
            let d_x_bf16 = DeviceBuffer::from_slice(&x_bf16).unwrap();
            let d_y_bf16 = DeviceBuffer::alloc(m * n * 2).unwrap();

            // BF16 GEMM reference
            let rc = unsafe {
                ffi::tusk_gemm_bf16(
                    cublas.raw(),
                    d_x_bf16.as_ptr(),
                    d_w_bf16.as_ptr(),
                    d_y_bf16.as_mut_ptr(),
                    m as i32,
                    n as i32,
                    k as i32,
                    stream.raw(),
                )
            };
            assert_eq!(rc, 0, "BF16 GEMM failed for M={m}");

            // INT8 W8A8 GEMM (test both unpadded m_cap=m and pre-padded zero-copy m_cap=align16(m)!)
            let m_pad = (m + 15) & !15;
            let d_x_i8 = DeviceBuffer::alloc(m_pad * k).unwrap();
            let d_sx_i8 = DeviceBuffer::alloc(m_pad * 4).unwrap();
            let d_y_i8 = DeviceBuffer::alloc(m_pad * n * 2).unwrap();
            unsafe {
                cuda_check(
                    ffi::tusk_hadamard_quantize_rows_int8(
                        d_x_bf16.as_ptr(),
                        d_x_i8.as_mut_ptr(),
                        d_sx_i8.as_mut_ptr() as *mut f32,
                        m as i32,
                        m_pad as i32,
                        k as i32,
                        stream.raw(),
                    ),
                    "quantize_tokens_int8",
                )
                .unwrap();
                let rc2 = ffi::tusk_gemm_int8_w8a8(
                    cublas.raw(),
                    d_x_i8.as_ptr(),
                    d_sx_i8.as_ptr() as *const f32,
                    d_w_i8.as_ptr(),
                    d_sw_i8.as_ptr() as *const f32,
                    d_y_i8.as_mut_ptr(),
                    m as i32,
                    m_pad as i32,
                    n as i32,
                    k as i32,
                    stream.raw(),
                );
                assert_eq!(rc2, 0, "INT8 W8A8 GEMM failed for M={m}");
            }

            stream.synchronize().unwrap();

            let mut h_bf16 = vec![bf16::ZERO; m * n];
            let mut h_i8 = vec![bf16::ZERO; m * n];
            d_y_bf16.copy_to_host(&mut h_bf16).unwrap();
            d_y_i8.copy_to_host(&mut h_i8).unwrap();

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
                let d_w_fp8 = DeviceBuffer::alloc(n * k).unwrap();
                let d_sw_fp8 = DeviceBuffer::alloc(n * 4).unwrap();
                let d_x_fp8 = DeviceBuffer::alloc(m_pad * k).unwrap();
                let d_sx_fp8 = DeviceBuffer::alloc(m_pad * 4).unwrap();
                let d_y_fp8 = DeviceBuffer::alloc(m_pad * n * 2).unwrap();
                unsafe {
                    cuda_check(
                        ffi::tusk_quantize_rows_fp8(
                            d_w_bf16.as_ptr(),
                            d_w_fp8.as_mut_ptr(),
                            d_sw_fp8.as_mut_ptr() as *mut f32,
                            n as i32,
                            k as i32,
                            stream.raw(),
                        ),
                        "quantize_rows_fp8",
                    )
                    .unwrap();
                    cuda_check(
                        ffi::tusk_quantize_tokens_fp8(
                            d_x_bf16.as_ptr(),
                            d_x_fp8.as_mut_ptr(),
                            d_sx_fp8.as_mut_ptr() as *mut f32,
                            m as i32,
                            m_pad as i32,
                            k as i32,
                            stream.raw(),
                        ),
                        "quantize_tokens_fp8",
                    )
                    .unwrap();
                    let rc3 = ffi::tusk_gemm_fp8_w8a8(
                        cublas.raw(),
                        d_x_fp8.as_ptr(),
                        d_sx_fp8.as_ptr() as *const f32,
                        d_w_fp8.as_ptr(),
                        d_sw_fp8.as_ptr() as *const f32,
                        d_y_fp8.as_mut_ptr(),
                        m as i32,
                        m_pad as i32,
                        n as i32,
                        k as i32,
                        stream.raw(),
                    );
                    assert_eq!(rc3, 0, "FP8 W8A8 GEMM (zero-copy) failed for M={m}");
                    // Also verify unpadded M_cap = M fallback path produces bit-identical output!
                    let d_y_fp8_unpad = DeviceBuffer::alloc(m * n * 2).unwrap();
                    let rc4 = ffi::tusk_gemm_fp8_w8a8(
                        cublas.raw(),
                        d_x_fp8.as_ptr(),
                        d_sx_fp8.as_ptr() as *const f32,
                        d_w_fp8.as_ptr(),
                        d_sw_fp8.as_ptr() as *const f32,
                        d_y_fp8_unpad.as_mut_ptr(),
                        m as i32,
                        m as i32,
                        n as i32,
                        k as i32,
                        stream.raw(),
                    );
                    assert_eq!(rc4, 0, "FP8 W8A8 GEMM (unpadded fallback) failed for M={m}");
                    stream.synchronize().unwrap();
                    let mut h_fp8_a = vec![bf16::ZERO; m * n];
                    let mut h_fp8_b = vec![bf16::ZERO; m * n];
                    d_y_fp8.copy_to_host(&mut h_fp8_a).unwrap();
                    d_y_fp8_unpad.copy_to_host(&mut h_fp8_b).unwrap();
                    assert_eq!(
                        h_fp8_a, h_fp8_b,
                        "FP8 zero-copy vs unpadded mismatch for M={m}"
                    );
                }
                let mut h_fp8 = vec![bf16::ZERO; m * n];
                d_y_fp8.copy_to_host(&mut h_fp8).unwrap();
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
        let stream = CudaStream::new().unwrap();

        let m = 5usize;
        let h = 512usize;
        let eps = 1e-6_f32;
        let res = f32_to_bf16_vec(&det_vec(m * h, 1, 1.0));
        let delta = f32_to_bf16_vec(&det_vec(m * h, 2, 0.5));
        let w = f32_to_bf16_vec(&det_vec(h, 3, 0.2));

        let d_res = DeviceBuffer::from_slice(&res).unwrap();
        let d_delta = DeviceBuffer::from_slice(&delta).unwrap();
        let d_w = DeviceBuffer::from_slice(&w).unwrap();
        let d_out = DeviceBuffer::alloc(m * h * 2).unwrap();

        unsafe {
            cuda_check(
                ffi::tusk_rmsnorm_zc_fused(
                    d_res.as_mut_ptr(),
                    d_delta.as_ptr(),
                    d_w.as_ptr(),
                    d_out.as_mut_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    m as i32,
                    m as i32,
                    h as i32,
                    eps,
                    ffi::TUSK_QUANT_BF16,
                    stream.raw(),
                ),
                "rmsnorm_zc_fused",
            )
            .unwrap();
        }
        stream.synchronize().unwrap();
        let mut got = vec![bf16::ZERO; m * h];
        d_out.copy_to_host(&mut got).unwrap();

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
        let d_x = DeviceBuffer::from_slice(&x).unwrap();
        let d_z = DeviceBuffer::from_slice(&z).unwrap();
        let d_gw = DeviceBuffer::from_slice(&gw).unwrap();
        let d_gout = DeviceBuffer::alloc(m * vh * hd * 2).unwrap();

        unsafe {
            cuda_check(
                ffi::tusk_rmsnorm_gated_quant(
                    d_x.as_ptr(),
                    d_z.as_ptr(),
                    d_gw.as_ptr(),
                    d_gout.as_mut_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    m as i32,
                    m as i32,
                    vh as i32,
                    hd as i32,
                    eps,
                    ffi::TUSK_QUANT_BF16,
                    stream.raw(),
                ),
                "rmsnorm_gated_quant",
            )
            .unwrap();
        }
        stream.synchronize().unwrap();
        let mut ggot = vec![bf16::ZERO; m * vh * hd];
        d_gout.copy_to_host(&mut ggot).unwrap();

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
        let stream = CudaStream::new().unwrap();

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

        let d_conv_w = DeviceBuffer::from_slice(&conv_w).unwrap();
        let d_a_log = DeviceBuffer::from_slice(&a_log).unwrap();
        let d_dt_bias = DeviceBuffer::from_slice(&dt_bias).unwrap();

        // --- Path A: Full sequence [0 .. P+S) ---
        let d_qkvz_full = DeviceBuffer::from_slice(&qkvz_all).unwrap();
        let d_a_full = DeviceBuffer::from_slice(&a_all).unwrap();
        let d_b_full = DeviceBuffer::from_slice(&b_all).unwrap();
        let d_conv_st_full = DeviceBuffer::alloc(cd * 3 * 2).unwrap();
        let d_q_full = DeviceBuffer::alloc(total * kd * 2).unwrap();
        let d_k_full = DeviceBuffer::alloc(total * kd * 2).unwrap();
        let d_v_full = DeviceBuffer::alloc(total * vd * 2).unwrap();
        let d_z_full = DeviceBuffer::alloc(total * vd * 2).unwrap();
        let d_cu_full = DeviceBuffer::from_slice(&[0i32, total as i32]).unwrap();
        let d_out_full = DeviceBuffer::alloc(total * vd * 2).unwrap();

        unsafe {
            cuda_check(
                ffi::tusk_gdn_conv1d_prefix(
                    d_qkvz_full.as_ptr(),
                    d_conv_w.as_ptr(),
                    d_conv_st_full.as_mut_ptr(),
                    d_q_full.as_mut_ptr(),
                    d_k_full.as_mut_ptr(),
                    d_v_full.as_mut_ptr(),
                    d_z_full.as_mut_ptr(),
                    total as i32,
                    kd as i32,
                    vd as i32,
                    stream.raw(),
                ),
                "gdn_conv_full",
            )
            .unwrap();
            cuda_check(
                ffi::tusk_gdn_recurrence(
                    d_q_full.as_ptr(),
                    d_k_full.as_ptr(),
                    d_v_full.as_ptr(),
                    d_a_full.as_ptr(),
                    d_b_full.as_ptr(),
                    d_a_log.as_ptr(),
                    d_dt_bias.as_ptr(),
                    d_cu_full.as_ptr() as *const i32,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    d_out_full.as_mut_ptr(),
                    1,
                    kh as i32,
                    vh as i32,
                    stream.raw(),
                ),
                "gdn_rec_full",
            )
            .unwrap();
        }

        // --- Path B: Split Prefix [0..P) -> cached conv_state + rec_state -> Ragged Suffix [P..P+S) ---
        let d_qkvz_p = DeviceBuffer::from_slice(&qkvz_all[..p_len * (cd + vd)]).unwrap();
        let d_a_p = DeviceBuffer::from_slice(&a_all[..p_len * vh]).unwrap();
        let d_b_p = DeviceBuffer::from_slice(&b_all[..p_len * vh]).unwrap();
        let d_conv_st_p = DeviceBuffer::alloc(cd * 3 * 2).unwrap();
        let d_rec_st_p = DeviceBuffer::alloc(vh * 128 * 128 * 4).unwrap();
        let d_q_p = DeviceBuffer::alloc(p_len * kd * 2).unwrap();
        let d_k_p = DeviceBuffer::alloc(p_len * kd * 2).unwrap();
        let d_v_p = DeviceBuffer::alloc(p_len * vd * 2).unwrap();
        let d_z_p = DeviceBuffer::alloc(p_len * vd * 2).unwrap();
        let d_cu_p = DeviceBuffer::from_slice(&[0i32, p_len as i32]).unwrap();
        let d_out_p = DeviceBuffer::alloc(p_len * vd * 2).unwrap();

        let d_qkvz_s = DeviceBuffer::from_slice(&qkvz_all[p_len * (cd + vd)..]).unwrap();
        let d_a_s = DeviceBuffer::from_slice(&a_all[p_len * vh..]).unwrap();
        let d_b_s = DeviceBuffer::from_slice(&b_all[p_len * vh..]).unwrap();
        let d_q_s = DeviceBuffer::alloc(s_len * kd * 2).unwrap();
        let d_k_s = DeviceBuffer::alloc(s_len * kd * 2).unwrap();
        let d_v_s = DeviceBuffer::alloc(s_len * vd * 2).unwrap();
        let d_z_s = DeviceBuffer::alloc(s_len * vd * 2).unwrap();
        let d_cu_s = DeviceBuffer::from_slice(&[0i32, s_len as i32]).unwrap();
        let d_t2b = DeviceBuffer::from_slice(&vec![0i32; s_len]).unwrap();
        let d_conv_ptrs = DeviceBuffer::from_slice(&[d_conv_st_p.as_ptr()]).unwrap();
        let d_rec_ptrs = DeviceBuffer::from_slice(&[d_rec_st_p.as_ptr() as *const f32]).unwrap();
        let d_out_s = DeviceBuffer::alloc(s_len * vd * 2).unwrap();

        unsafe {
            cuda_check(
                ffi::tusk_gdn_conv1d_prefix(
                    d_qkvz_p.as_ptr(),
                    d_conv_w.as_ptr(),
                    d_conv_st_p.as_mut_ptr(),
                    d_q_p.as_mut_ptr(),
                    d_k_p.as_mut_ptr(),
                    d_v_p.as_mut_ptr(),
                    d_z_p.as_mut_ptr(),
                    p_len as i32,
                    kd as i32,
                    vd as i32,
                    stream.raw(),
                ),
                "gdn_conv_p",
            )
            .unwrap();
            cuda_check(
                ffi::tusk_gdn_recurrence(
                    d_q_p.as_ptr(),
                    d_k_p.as_ptr(),
                    d_v_p.as_ptr(),
                    d_a_p.as_ptr(),
                    d_b_p.as_ptr(),
                    d_a_log.as_ptr(),
                    d_dt_bias.as_ptr(),
                    d_cu_p.as_ptr() as *const i32,
                    std::ptr::null(),
                    d_rec_st_p.as_mut_ptr() as *mut f32,
                    d_out_p.as_mut_ptr(),
                    1,
                    kh as i32,
                    vh as i32,
                    stream.raw(),
                ),
                "gdn_rec_p",
            )
            .unwrap();
            cuda_check(
                ffi::tusk_gdn_conv1d_suffix_ragged(
                    d_qkvz_s.as_ptr(),
                    d_conv_w.as_ptr(),
                    d_cu_s.as_ptr() as *const i32,
                    d_t2b.as_ptr() as *const i32,
                    d_conv_ptrs.as_ptr() as *const *const c_void,
                    d_q_s.as_mut_ptr(),
                    d_k_s.as_mut_ptr(),
                    d_v_s.as_mut_ptr(),
                    d_z_s.as_mut_ptr(),
                    s_len as i32,
                    kd as i32,
                    vd as i32,
                    stream.raw(),
                ),
                "gdn_conv_s",
            )
            .unwrap();
            cuda_check(
                ffi::tusk_gdn_recurrence(
                    d_q_s.as_ptr(),
                    d_k_s.as_ptr(),
                    d_v_s.as_ptr(),
                    d_a_s.as_ptr(),
                    d_b_s.as_ptr(),
                    d_a_log.as_ptr(),
                    d_dt_bias.as_ptr(),
                    d_cu_s.as_ptr() as *const i32,
                    d_rec_ptrs.as_ptr() as *const *const f32,
                    std::ptr::null_mut(),
                    d_out_s.as_mut_ptr(),
                    1,
                    kh as i32,
                    vh as i32,
                    stream.raw(),
                ),
                "gdn_rec_s",
            )
            .unwrap();
        }
        stream.synchronize().unwrap();

        let mut h_full = vec![bf16::ZERO; total * vd];
        let mut h_suf = vec![bf16::ZERO; s_len * vd];
        d_out_full.copy_to_host(&mut h_full).unwrap();
        d_out_s.copy_to_host(&mut h_suf).unwrap();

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

    fn attn_splitkv_vs_reference(qh: usize, kvh: usize) {
        let _ = init_device(0).unwrap();
        let stream = CudaStream::new().unwrap();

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

        let d_kp = DeviceBuffer::from_slice(&kp).unwrap();
        let d_vp = DeviceBuffer::from_slice(&vp).unwrap();
        let d_qp = DeviceBuffer::from_slice(&qp).unwrap();
        let d_gp = DeviceBuffer::from_slice(&gp).unwrap();
        let d_op = DeviceBuffer::alloc(p_len * qh * hd * 2).unwrap();

        let d_qs = DeviceBuffer::from_slice(&qs).unwrap();
        let d_gs = DeviceBuffer::from_slice(&gs).unwrap();
        let d_ks = DeviceBuffer::from_slice(&ks).unwrap();
        let d_vs = DeviceBuffer::from_slice(&vs).unwrap();
        let d_os = DeviceBuffer::alloc(s_len * qh * hd * 2).unwrap();

        let d_cu = DeviceBuffer::from_slice(&[0i32, s_len as i32]).unwrap();
        let d_plens = DeviceBuffer::from_slice(&[p_len as i32]).unwrap();
        let d_kptrs = DeviceBuffer::from_slice(&[d_kp.as_ptr()]).unwrap();
        let d_vptrs = DeviceBuffer::from_slice(&[d_vp.as_ptr()]).unwrap();

        for is_causal in [0i32, 1i32] {
            unsafe {
                cuda_check(
                    ffi::tusk_attn_prefill_d256(
                        d_qp.as_ptr(),
                        d_gp.as_ptr(),
                        d_kp.as_ptr(),
                        d_vp.as_ptr(),
                        d_op.as_mut_ptr(),
                        p_len as i32,
                        qh as i32,
                        kvh as i32,
                        is_causal,
                        stream.raw(),
                    ),
                    "attn_prefill_d256",
                )
                .unwrap();
                cuda_check(
                    ffi::tusk_attn_suffix_splitkv_d256(
                        d_qs.as_ptr(),
                        d_gs.as_ptr(),
                        d_ks.as_ptr(),
                        d_vs.as_ptr(),
                        d_cu.as_ptr() as *const i32,
                        d_plens.as_ptr() as *const i32,
                        d_kptrs.as_ptr() as *const *const c_void,
                        d_vptrs.as_ptr() as *const *const c_void,
                        d_os.as_mut_ptr(),
                        1,
                        s_len as i32,
                        qh as i32,
                        kvh as i32,
                        is_causal,
                        stream.raw(),
                    ),
                    "attn_suffix_splitkv_d256",
                )
                .unwrap();
            }
            stream.synchronize().unwrap();

            let mut hop = vec![bf16::ZERO; p_len * qh * hd];
            let mut hos = vec![bf16::ZERO; s_len * qh * hd];
            d_op.copy_to_host(&mut hop).unwrap();
            d_os.copy_to_host(&mut hos).unwrap();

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
        stream: &CudaStream,
        cublas: &CublasContext,
        lens: &[usize],
        n: usize,
        k: usize,
    ) -> Vec<f32> {
        let total_t: usize = lens.iter().sum();
        let w_bf16 = f32_to_bf16_vec(&det_vec(n * k, 201, 0.2));
        let x_bf16 = f32_to_bf16_vec(&det_vec(total_t * k, 202, 1.0));
        let d_w = DeviceBuffer::from_slice(&w_bf16).unwrap();
        let run = |x: &[bf16], rows: usize| -> Vec<bf16> {
            let d_x = DeviceBuffer::from_slice(x).unwrap();
            let d_y = DeviceBuffer::alloc(rows * n * 2).unwrap();
            let rc = unsafe {
                ffi::tusk_gemm_bf16(
                    cublas.raw(),
                    d_x.as_ptr(),
                    d_w.as_ptr(),
                    d_y.as_mut_ptr(),
                    rows as i32,
                    n as i32,
                    k as i32,
                    stream.raw(),
                )
            };
            assert_eq!(rc, 0, "BF16 GEMM failed");
            stream.synchronize().unwrap();
            let mut y = vec![bf16::ZERO; rows * n];
            d_y.copy_to_host(&mut y).unwrap();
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
        stream: &CudaStream,
        cublas: &CublasContext,
        lens: &[usize],
        n: usize,
        k: usize,
    ) -> Vec<f32> {
        let total_t: usize = lens.iter().sum();
        let (seed_w, seed_x) = if fp8 { (301, 302) } else { (101, 102) };
        let w_bf16 = f32_to_bf16_vec(&det_vec(n * k, seed_w, 0.2));
        let x_bf16 = f32_to_bf16_vec(&det_vec(total_t * k, seed_x, 1.0));
        let d_w = DeviceBuffer::from_slice(&w_bf16).unwrap();
        let d_wq = DeviceBuffer::alloc(n * k).unwrap();
        let d_sw = DeviceBuffer::alloc(n * 4).unwrap();
        unsafe {
            let st = if fp8 {
                ffi::tusk_quantize_rows_fp8(
                    d_w.as_ptr(),
                    d_wq.as_mut_ptr(),
                    d_sw.as_mut_ptr() as *mut f32,
                    n as i32,
                    k as i32,
                    stream.raw(),
                )
            } else {
                ffi::tusk_hadamard_quantize_rows_int8(
                    d_w.as_ptr(),
                    d_wq.as_mut_ptr(),
                    d_sw.as_mut_ptr() as *mut f32,
                    n as i32,
                    n as i32,
                    k as i32,
                    stream.raw(),
                )
            };
            cuda_check(st, "quantize weights").unwrap();
        }

        // Quantizes `rows` tokens of x and multiplies them by W, returning bf16 [rows, n].
        let run = |x: &[bf16], rows: usize| -> Vec<bf16> {
            let d_x = DeviceBuffer::from_slice(x).unwrap();
            let d_xq = DeviceBuffer::alloc(rows * k).unwrap();
            let d_sx = DeviceBuffer::alloc(rows * 4).unwrap();
            let d_y = DeviceBuffer::alloc(rows * n * 2).unwrap();
            unsafe {
                let st = if fp8 {
                    ffi::tusk_quantize_tokens_fp8(
                        d_x.as_ptr(),
                        d_xq.as_mut_ptr(),
                        d_sx.as_mut_ptr() as *mut f32,
                        rows as i32,
                        rows as i32,
                        k as i32,
                        stream.raw(),
                    )
                } else {
                    ffi::tusk_hadamard_quantize_rows_int8(
                        d_x.as_ptr(),
                        d_xq.as_mut_ptr(),
                        d_sx.as_mut_ptr() as *mut f32,
                        rows as i32,
                        rows as i32,
                        k as i32,
                        stream.raw(),
                    )
                };
                cuda_check(st, "quantize tokens").unwrap();
                let rc = if fp8 {
                    ffi::tusk_gemm_fp8_w8a8(
                        cublas.raw(),
                        d_xq.as_ptr(),
                        d_sx.as_ptr() as *const f32,
                        d_wq.as_ptr(),
                        d_sw.as_ptr() as *const f32,
                        d_y.as_mut_ptr(),
                        rows as i32,
                        rows as i32,
                        n as i32,
                        k as i32,
                        stream.raw(),
                    )
                } else {
                    ffi::tusk_gemm_int8_w8a8(
                        cublas.raw(),
                        d_xq.as_ptr(),
                        d_sx.as_ptr() as *const f32,
                        d_wq.as_ptr(),
                        d_sw.as_ptr() as *const f32,
                        d_y.as_mut_ptr(),
                        rows as i32,
                        rows as i32,
                        n as i32,
                        k as i32,
                        stream.raw(),
                    )
                };
                assert_eq!(rc, 0, "W8A8 GEMM failed (fp8={fp8})");
            }
            stream.synchronize().unwrap();
            let mut y = vec![bf16::ZERO; rows * n];
            d_y.copy_to_host(&mut y).unwrap();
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
        let stream = CudaStream::new().unwrap();
        let time = |f: &dyn Fn()| {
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
                let x =
                    DeviceBuffer::from_slice(&f32_to_bf16_vec(&det_vec(m * k, 3, 1.0))).unwrap();
                let q = DeviceBuffer::alloc(m * k).unwrap();
                let s = DeviceBuffer::alloc(m * 4).unwrap();
                let bytes = (m * k * 3 + m * 4) as f64; // bf16 in, int8 + scales out
                let t_kernel = time(&|| unsafe {
                    ffi::tusk_hadamard_quantize_rows_int8(
                        x.as_ptr(),
                        q.as_mut_ptr(),
                        s.as_mut_ptr() as *mut f32,
                        m as i32,
                        m as i32,
                        k as i32,
                        stream.raw(),
                    );
                });
                // Same traffic as a plain copy: read m*k*2 bytes, write m*k bytes (copy half of x
                // twice would double-count writes), so copy m*k*1.5 bytes each way.
                let dst = DeviceBuffer::alloc(m * k * 2).unwrap();
                let copy_bytes = m * k * 3 / 2;
                let t_copy = time(&|| unsafe {
                    ffi::cudaMemcpyAsync(
                        dst.as_mut_ptr(),
                        x.as_ptr(),
                        copy_bytes,
                        ffi::CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        stream.raw(),
                    );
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
        let stream = CudaStream::new().unwrap();
        let cublas = CublasContext::new(0).unwrap();
        for &(m, n, k) in &[
            (109usize, 512usize, 4096usize),
            (37, 256, 12288),
            (228, 384, 4096),
        ] {
            let w = f32_to_bf16_vec(&det_vec(n * k, 17, 0.05));
            let x = f32_to_bf16_vec(&det_vec(m * k, 18, 1.0));
            let d_w = DeviceBuffer::from_slice(&w).unwrap();
            let d_x = DeviceBuffer::from_slice(&x).unwrap();
            let (d_wq, d_sw) = (
                DeviceBuffer::alloc(n * k).unwrap(),
                DeviceBuffer::alloc(n * 4).unwrap(),
            );
            let (d_xq, d_sx) = (
                DeviceBuffer::alloc(m * k).unwrap(),
                DeviceBuffer::alloc(m * 4).unwrap(),
            );
            let d_y = DeviceBuffer::alloc(m * n * 2).unwrap();
            unsafe {
                cuda_check(
                    ffi::tusk_quantize_rows_fp8(
                        d_w.as_ptr(),
                        d_wq.as_mut_ptr(),
                        d_sw.as_mut_ptr() as *mut f32,
                        n as i32,
                        k as i32,
                        stream.raw(),
                    ),
                    "qw",
                )
                .unwrap();
                cuda_check(
                    ffi::tusk_quantize_tokens_fp8(
                        d_x.as_ptr(),
                        d_xq.as_mut_ptr(),
                        d_sx.as_mut_ptr() as *mut f32,
                        m as i32,
                        m as i32,
                        k as i32,
                        stream.raw(),
                    ),
                    "qx",
                )
                .unwrap();
                let rc = ffi::tusk_gemm_fp8_w8a8(
                    cublas.raw(),
                    d_xq.as_ptr(),
                    d_sx.as_ptr() as *const f32,
                    d_wq.as_ptr(),
                    d_sw.as_ptr() as *const f32,
                    d_y.as_mut_ptr(),
                    m as i32,
                    m as i32,
                    n as i32,
                    k as i32,
                    stream.raw(),
                );
                assert_eq!(rc, 0);
            }
            stream.synchronize().unwrap();
            let (mut wq, mut xq) = (vec![0u8; n * k], vec![0u8; m * k]);
            let (mut sw, mut sx) = (vec![0f32; n], vec![0f32; m]);
            let mut y = vec![bf16::ZERO; m * n];
            d_wq.copy_to_host(&mut wq).unwrap();
            d_xq.copy_to_host(&mut xq).unwrap();
            d_sw.copy_to_host(&mut sw).unwrap();
            d_sx.copy_to_host(&mut sx).unwrap();
            d_y.copy_to_host(&mut y).unwrap();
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
        let stream = CudaStream::new().unwrap();
        let n_cfg = unsafe { ffi::tusk_gemm_w8a8_num_configs() };
        let cublas = CublasContext::new(0).unwrap();
        unsafe { ffi::tusk_cublas_set_force_cublaslt(cublas.raw(), 1) };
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
                let w =
                    DeviceBuffer::from_slice(&f32_to_bf16_vec(&det_vec(n * k, 1, 0.05))).unwrap();
                let (wq, sw) = (
                    DeviceBuffer::alloc(n * k).unwrap(),
                    DeviceBuffer::alloc(n * 4).unwrap(),
                );
                unsafe {
                    if fp8 {
                        ffi::tusk_quantize_rows_fp8(
                            w.as_ptr(),
                            wq.as_mut_ptr(),
                            sw.as_mut_ptr() as *mut f32,
                            n as i32,
                            k as i32,
                            stream.raw(),
                        );
                    } else {
                        ffi::tusk_hadamard_quantize_rows_int8(
                            w.as_ptr(),
                            wq.as_mut_ptr(),
                            sw.as_mut_ptr() as *mut f32,
                            n as i32,
                            n as i32,
                            k as i32,
                            stream.raw(),
                        );
                    }
                }
                // Rotate through enough weight copies to exceed the L2 cache (L40S: 96 MB), so each
                // timed GEMM streams its weights from DRAM as in a real forward pass, where every
                // layer has different weights. Timing one resident copy overstates small-M speed.
                let n_copies = ((256usize << 20) / (n * k)).max(2);
                let copies: Vec<DeviceBuffer> = (0..n_copies)
                    .map(|_| {
                        let c = DeviceBuffer::alloc(n * k).unwrap();
                        unsafe {
                            ffi::cudaMemcpy(
                                c.as_mut_ptr(),
                                wq.as_ptr(),
                                n * k,
                                ffi::CUDA_MEMCPY_DEVICE_TO_DEVICE,
                            );
                        }
                        c
                    })
                    .collect();
                let next_copy = std::cell::Cell::new(0usize);
                let wcopy = || {
                    let i = next_copy.get();
                    next_copy.set(i + 1);
                    copies[i % copies.len()].as_ptr()
                };
                for &m in &ms {
                    let x = DeviceBuffer::from_slice(&f32_to_bf16_vec(&det_vec(m * k, 2, 1.0)))
                        .unwrap();
                    let (xq, sx) = (
                        DeviceBuffer::alloc(m * k).unwrap(),
                        DeviceBuffer::alloc(m * 4).unwrap(),
                    );
                    let y = DeviceBuffer::alloc(m * n * 2).unwrap();
                    unsafe {
                        if fp8 {
                            ffi::tusk_quantize_tokens_fp8(
                                x.as_ptr(),
                                xq.as_mut_ptr(),
                                sx.as_mut_ptr() as *mut f32,
                                m as i32,
                                m as i32,
                                k as i32,
                                stream.raw(),
                            );
                        } else {
                            ffi::tusk_hadamard_quantize_rows_int8(
                                x.as_ptr(),
                                xq.as_mut_ptr(),
                                sx.as_mut_ptr() as *mut f32,
                                m as i32,
                                m as i32,
                                k as i32,
                                stream.raw(),
                            );
                        }
                    }
                    let mut reference: Option<Vec<bf16>> = None;
                    let mut times = Vec::new();
                    for cfg in 0..n_cfg {
                        let run = || unsafe {
                            ffi::tusk_gemm_w8a8_fused_config(
                                i32::from(fp8),
                                cfg,
                                xq.as_ptr(),
                                sx.as_ptr() as *const f32,
                                wcopy(),
                                sw.as_ptr() as *const f32,
                                y.as_mut_ptr(),
                                m as i32,
                                n as i32,
                                k as i32,
                                stream.raw(),
                            )
                        };
                        if run() != 0 {
                            times.push(f64::NAN); // shape does not fit this configuration
                            unsafe { ffi::cudaGetLastError() };
                            continue;
                        }
                        stream.synchronize().unwrap();
                        let mut out = vec![bf16::ZERO; m * n];
                        y.copy_to_host(&mut out).unwrap();
                        match &reference {
                            None => reference = Some(out),
                            Some(r) => assert!(
                                r.iter().zip(&out).all(|(a, b)| a.to_bits() == b.to_bits()),
                                "config {cfg} differs from the first configuration (fp8={fp8} M={m} N={n} K={k})"
                            ),
                        }
                        for _ in 0..3 {
                            run();
                        }
                        stream.synchronize().unwrap();
                        let iters = 20;
                        let t0 = std::time::Instant::now();
                        for _ in 0..iters {
                            run();
                        }
                        stream.synchronize().unwrap();
                        times.push(t0.elapsed().as_secs_f64() / iters as f64 * 1e6);
                    }
                    let best = (0..times.len())
                        .filter(|&i| times[i].is_finite())
                        .min_by(|&a, &b| times[a].partial_cmp(&times[b]).unwrap())
                        .unwrap();
                    // cuBLASLt + rescale on the same operands (bit-identical to the fused output for INT8).
                    let run_lt = || unsafe {
                        if fp8 {
                            ffi::tusk_gemm_fp8_w8a8(
                                cublas.raw(),
                                xq.as_ptr(),
                                sx.as_ptr() as *const f32,
                                wcopy(),
                                sw.as_ptr() as *const f32,
                                y.as_mut_ptr(),
                                m as i32,
                                m as i32,
                                n as i32,
                                k as i32,
                                stream.raw(),
                            )
                        } else {
                            ffi::tusk_gemm_int8_w8a8(
                                cublas.raw(),
                                xq.as_ptr(),
                                sx.as_ptr() as *const f32,
                                wcopy(),
                                sw.as_ptr() as *const f32,
                                y.as_mut_ptr(),
                                m as i32,
                                m as i32,
                                n as i32,
                                k as i32,
                                stream.raw(),
                            )
                        }
                    };
                    assert_eq!(run_lt(), 0);
                    stream.synchronize().unwrap();
                    if !fp8 {
                        let mut out = vec![bf16::ZERO; m * n];
                        y.copy_to_host(&mut out).unwrap();
                        let r = reference.as_ref().unwrap();
                        assert!(
                            r.iter().zip(&out).all(|(a, b)| a.to_bits() == b.to_bits()),
                            "cuBLASLt INT8 differs from the fused kernel (M={m} N={n} K={k})"
                        );
                    }
                    for _ in 0..3 {
                        run_lt();
                    }
                    stream.synchronize().unwrap();
                    let t0 = std::time::Instant::now();
                    for _ in 0..20 {
                        run_lt();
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
        let stream = CudaStream::new().unwrap();
        let cublas = CublasContext::new(0).unwrap();
        let fp8 = gpu.sm_code() >= 89;
        let time = |f: &dyn Fn() -> i32| {
            for _ in 0..3 {
                assert_eq!(f(), 0);
            }
            stream.synchronize().unwrap();
            let iters = 20;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                f();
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
            let w = DeviceBuffer::from_slice(&f32_to_bf16_vec(&det_vec(n * k, 1, 0.05))).unwrap();
            let wq = DeviceBuffer::alloc(n * k).unwrap();
            let sw = DeviceBuffer::alloc(n * 4).unwrap();
            let wq8 = DeviceBuffer::alloc(n * k).unwrap();
            let sw8 = DeviceBuffer::alloc(n * 4).unwrap();
            unsafe {
                ffi::tusk_hadamard_quantize_rows_int8(
                    w.as_ptr(),
                    wq.as_mut_ptr(),
                    sw.as_mut_ptr() as *mut f32,
                    n as i32,
                    n as i32,
                    k as i32,
                    stream.raw(),
                );
                if fp8 {
                    ffi::tusk_quantize_rows_fp8(
                        w.as_ptr(),
                        wq8.as_mut_ptr(),
                        sw8.as_mut_ptr() as *mut f32,
                        n as i32,
                        k as i32,
                        stream.raw(),
                    );
                }
            }
            for &m in &[63usize, 629, 2105] {
                let x =
                    DeviceBuffer::from_slice(&f32_to_bf16_vec(&det_vec(m * k, 2, 1.0))).unwrap();
                let xq = DeviceBuffer::alloc(m * k).unwrap();
                let sx = DeviceBuffer::alloc(m * 4).unwrap();
                let xq8 = DeviceBuffer::alloc(m * k).unwrap();
                let sx8 = DeviceBuffer::alloc(m * 4).unwrap();
                let y = DeviceBuffer::alloc(m * n * 2).unwrap();
                unsafe {
                    ffi::tusk_hadamard_quantize_rows_int8(
                        x.as_ptr(),
                        xq.as_mut_ptr(),
                        sx.as_mut_ptr() as *mut f32,
                        m as i32,
                        m as i32,
                        k as i32,
                        stream.raw(),
                    );
                    if fp8 {
                        ffi::tusk_quantize_tokens_fp8(
                            x.as_ptr(),
                            xq8.as_mut_ptr(),
                            sx8.as_mut_ptr() as *mut f32,
                            m as i32,
                            m as i32,
                            k as i32,
                            stream.raw(),
                        );
                    }
                }
                let flops = 2.0 * (m * n * k) as f64;
                let cell = |t: f64| format!("{:>7.1} ({:>7.0})", flops / t / 1e12, t * 1e6);
                let t_i8 = time(&|| unsafe {
                    ffi::tusk_gemm_int8_w8a8(
                        cublas.raw(),
                        xq.as_ptr(),
                        sx.as_ptr() as *const f32,
                        wq.as_ptr(),
                        sw.as_ptr() as *const f32,
                        y.as_mut_ptr(),
                        m as i32,
                        m as i32,
                        n as i32,
                        k as i32,
                        stream.raw(),
                    )
                });
                let t_f8 = fp8.then(|| {
                    time(&|| unsafe {
                        ffi::tusk_gemm_fp8_w8a8(
                            cublas.raw(),
                            xq8.as_ptr(),
                            sx8.as_ptr() as *const f32,
                            wq8.as_ptr(),
                            sw8.as_ptr() as *const f32,
                            y.as_mut_ptr(),
                            m as i32,
                            m as i32,
                            n as i32,
                            k as i32,
                            stream.raw(),
                        )
                    })
                });
                let t_bf = time(&|| unsafe {
                    ffi::tusk_gemm_bf16(
                        cublas.raw(),
                        x.as_ptr(),
                        w.as_ptr(),
                        y.as_mut_ptr(),
                        m as i32,
                        n as i32,
                        k as i32,
                        stream.raw(),
                    )
                });
                let path = |fp8: bool| {
                    let c = unsafe {
                        ffi::tusk_gemm_w8a8_choose(
                            gpu.sm_code(),
                            i32::from(fp8),
                            m as i32,
                            n as i32,
                            k as i32,
                        )
                    };
                    if c < 0 {
                        "lt".to_string()
                    } else {
                        format!("cfg {c}")
                    }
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
        let stream = CudaStream::new().unwrap();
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
            let d_w = DeviceBuffer::from_slice(&w).unwrap();
            let d_x = DeviceBuffer::from_slice(&x).unwrap();
            let d_wq = DeviceBuffer::alloc(n * k).unwrap();
            let d_sw = DeviceBuffer::alloc(n * 4).unwrap();
            let d_xq = DeviceBuffer::alloc(m * k).unwrap();
            let d_sx = DeviceBuffer::alloc(m * 4).unwrap();
            let d_y = DeviceBuffer::alloc(m * n * 2).unwrap();
            unsafe {
                cuda_check(
                    ffi::tusk_hadamard_quantize_rows_int8(
                        d_w.as_ptr(),
                        d_wq.as_mut_ptr(),
                        d_sw.as_mut_ptr() as *mut f32,
                        n as i32,
                        n as i32,
                        k as i32,
                        stream.raw(),
                    ),
                    "qw",
                )
                .unwrap();
                cuda_check(
                    ffi::tusk_hadamard_quantize_rows_int8(
                        d_x.as_ptr(),
                        d_xq.as_mut_ptr(),
                        d_sx.as_mut_ptr() as *mut f32,
                        m as i32,
                        m as i32,
                        k as i32,
                        stream.raw(),
                    ),
                    "qx",
                )
                .unwrap();
                let rc = ffi::tusk_gemm_int8_w8a8(
                    cublas.raw(),
                    d_xq.as_ptr(),
                    d_sx.as_ptr() as *const f32,
                    d_wq.as_ptr(),
                    d_sw.as_ptr() as *const f32,
                    d_y.as_mut_ptr(),
                    m as i32,
                    m as i32,
                    n as i32,
                    k as i32,
                    stream.raw(),
                );
                assert_eq!(rc, 0);
            }
            stream.synchronize().unwrap();
            let mut wq = vec![0i8; n * k];
            let mut xq = vec![0i8; m * k];
            let mut sw = vec![0f32; n];
            let mut sx = vec![0f32; m];
            let mut y = vec![bf16::ZERO; m * n];
            d_wq.copy_to_host(&mut wq).unwrap();
            d_xq.copy_to_host(&mut xq).unwrap();
            d_sw.copy_to_host(&mut sw).unwrap();
            d_sx.copy_to_host(&mut sx).unwrap();
            d_y.copy_to_host(&mut y).unwrap();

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
        let stream = CudaStream::new().unwrap();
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

            let d_cw = DeviceBuffer::from_slice(&conv_w).unwrap();
            let d_cst = DeviceBuffer::from_slice(&conv_st).unwrap();
            let d_rst = DeviceBuffer::from_slice(&rec_st).unwrap();
            let d_alog = DeviceBuffer::from_slice(&a_log).unwrap();
            let d_dt = DeviceBuffer::from_slice(&dt_bias).unwrap();

            let mut cu = vec![0i32];
            let mut t2b = Vec::with_capacity(total_t);
            for (bi, &l) in lens.iter().enumerate() {
                t2b.extend(std::iter::repeat(bi as i32).take(l));
                cu.push(*cu.last().unwrap() + l as i32);
            }
            let d_cu = DeviceBuffer::from_slice(&cu).unwrap();
            let d_t2b = DeviceBuffer::from_slice(&t2b).unwrap();
            let d_cptrs = DeviceBuffer::from_slice(&[d_cst.as_ptr(); 3]).unwrap();
            let d_rptrs = DeviceBuffer::from_slice(&[d_rst.as_ptr() as *const f32; 3]).unwrap();

            let d_qkvz = DeviceBuffer::from_slice(&qkvz_all).unwrap();
            let d_a = DeviceBuffer::from_slice(&a_all).unwrap();
            let d_b = DeviceBuffer::from_slice(&b_all).unwrap();
            let d_q = DeviceBuffer::alloc(total_t * kd * 2).unwrap();
            let d_k = DeviceBuffer::alloc(total_t * kd * 2).unwrap();
            let d_v = DeviceBuffer::alloc(total_t * vd * 2).unwrap();
            let d_z = DeviceBuffer::alloc(total_t * vd * 2).unwrap();
            let d_out_all = DeviceBuffer::alloc(total_t * vd * 2).unwrap();

            unsafe {
                cuda_check(
                    ffi::tusk_gdn_conv1d_suffix_ragged(
                        d_qkvz.as_ptr(),
                        d_cw.as_ptr(),
                        d_cu.as_ptr() as *const i32,
                        d_t2b.as_ptr() as *const i32,
                        d_cptrs.as_ptr() as *const *const c_void,
                        d_q.as_mut_ptr(),
                        d_k.as_mut_ptr(),
                        d_v.as_mut_ptr(),
                        d_z.as_mut_ptr(),
                        total_t as i32,
                        kd as i32,
                        vd as i32,
                        stream.raw(),
                    ),
                    "conv_all",
                )
                .unwrap();
                cuda_check(
                    ffi::tusk_gdn_recurrence(
                        d_q.as_ptr(),
                        d_k.as_ptr(),
                        d_v.as_ptr(),
                        d_a.as_ptr(),
                        d_b.as_ptr(),
                        d_alog.as_ptr(),
                        d_dt.as_ptr(),
                        d_cu.as_ptr() as *const i32,
                        d_rptrs.as_ptr() as *const *const f32,
                        std::ptr::null_mut(),
                        d_out_all.as_mut_ptr(),
                        3,
                        kh as i32,
                        vh as i32,
                        stream.raw(),
                    ),
                    "rec_all",
                )
                .unwrap();
            }
            stream.synchronize().unwrap();
            let mut ho_all = vec![bf16::ZERO; total_t * vd];
            d_out_all.copy_to_host(&mut ho_all).unwrap();

            let mut off = 0usize;
            for (bi, &blen) in lens.iter().enumerate() {
                let d_qb =
                    DeviceBuffer::from_slice(&qkvz_all[off * (cd + vd)..(off + blen) * (cd + vd)])
                        .unwrap();
                let d_ab = DeviceBuffer::from_slice(&a_all[off * vh..(off + blen) * vh]).unwrap();
                let d_bb = DeviceBuffer::from_slice(&b_all[off * vh..(off + blen) * vh]).unwrap();
                let d_cub = DeviceBuffer::from_slice(&[0i32, blen as i32]).unwrap();
                let d_t2bb = DeviceBuffer::from_slice(&vec![0i32; blen]).unwrap();
                let d_cpb = DeviceBuffer::from_slice(&[d_cst.as_ptr()]).unwrap();
                let d_rpb = DeviceBuffer::from_slice(&[d_rst.as_ptr() as *const f32]).unwrap();
                let d_ob = DeviceBuffer::alloc(blen * vd * 2).unwrap();
                unsafe {
                    cuda_check(
                        ffi::tusk_gdn_conv1d_suffix_ragged(
                            d_qb.as_ptr(),
                            d_cw.as_ptr(),
                            d_cub.as_ptr() as *const i32,
                            d_t2bb.as_ptr() as *const i32,
                            d_cpb.as_ptr() as *const *const c_void,
                            d_q.as_mut_ptr(),
                            d_k.as_mut_ptr(),
                            d_v.as_mut_ptr(),
                            d_z.as_mut_ptr(),
                            blen as i32,
                            kd as i32,
                            vd as i32,
                            stream.raw(),
                        ),
                        "conv_b",
                    )
                    .unwrap();
                    cuda_check(
                        ffi::tusk_gdn_recurrence(
                            d_q.as_ptr(),
                            d_k.as_ptr(),
                            d_v.as_ptr(),
                            d_ab.as_ptr(),
                            d_bb.as_ptr(),
                            d_alog.as_ptr(),
                            d_dt.as_ptr(),
                            d_cub.as_ptr() as *const i32,
                            d_rpb.as_ptr() as *const *const f32,
                            std::ptr::null_mut(),
                            d_ob.as_mut_ptr(),
                            1,
                            kh as i32,
                            vh as i32,
                            stream.raw(),
                        ),
                        "rec_b",
                    )
                    .unwrap();
                }
                stream.synchronize().unwrap();
                let mut hob = vec![bf16::ZERO; blen * vd];
                d_ob.copy_to_host(&mut hob).unwrap();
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

            let d_kp = DeviceBuffer::from_slice(&kp).unwrap();
            let d_vp = DeviceBuffer::from_slice(&vp).unwrap();
            let d_qs = DeviceBuffer::from_slice(&qs).unwrap();
            let d_gs = DeviceBuffer::from_slice(&gs).unwrap();
            let d_ks = DeviceBuffer::from_slice(&ks).unwrap();
            let d_vs = DeviceBuffer::from_slice(&vs).unwrap();
            let d_out_all = DeviceBuffer::alloc(total_t * qh * hd * 2).unwrap();

            let mut cu = vec![0i32];
            for &l in &lens {
                cu.push(*cu.last().unwrap() + l as i32);
            }
            let d_cu = DeviceBuffer::from_slice(&cu).unwrap();
            let d_pl = DeviceBuffer::from_slice(&[p_len as i32; 3]).unwrap();
            let d_kptrs = DeviceBuffer::from_slice(&[d_kp.as_ptr(); 3]).unwrap();
            let d_vptrs = DeviceBuffer::from_slice(&[d_vp.as_ptr(); 3]).unwrap();
            let max_blen = *lens.iter().max().unwrap();

            unsafe {
                cuda_check(
                    ffi::tusk_attn_suffix_splitkv_d256(
                        d_qs.as_ptr(),
                        d_gs.as_ptr(),
                        d_ks.as_ptr(),
                        d_vs.as_ptr(),
                        d_cu.as_ptr() as *const i32,
                        d_pl.as_ptr() as *const i32,
                        d_kptrs.as_ptr() as *const *const c_void,
                        d_vptrs.as_ptr() as *const *const c_void,
                        d_out_all.as_mut_ptr(),
                        3,
                        max_blen as i32,
                        qh as i32,
                        kvh as i32,
                        0,
                        stream.raw(),
                    ),
                    "attn_all",
                )
                .unwrap();
            }
            stream.synchronize().unwrap();
            let mut ho_all = vec![bf16::ZERO; total_t * qh * hd];
            d_out_all.copy_to_host(&mut ho_all).unwrap();

            let mut off = 0usize;
            for (bi, &blen) in lens.iter().enumerate() {
                let d_qb =
                    DeviceBuffer::from_slice(&qs[off * qh * hd..(off + blen) * qh * hd]).unwrap();
                let d_gb =
                    DeviceBuffer::from_slice(&gs[off * qh * hd..(off + blen) * qh * hd]).unwrap();
                let d_kb =
                    DeviceBuffer::from_slice(&ks[off * kvh * hd..(off + blen) * kvh * hd]).unwrap();
                let d_vb =
                    DeviceBuffer::from_slice(&vs[off * kvh * hd..(off + blen) * kvh * hd]).unwrap();
                let d_cub = DeviceBuffer::from_slice(&[0i32, blen as i32]).unwrap();
                let d_plb = DeviceBuffer::from_slice(&[p_len as i32]).unwrap();
                let d_kpb = DeviceBuffer::from_slice(&[d_kp.as_ptr()]).unwrap();
                let d_vpb = DeviceBuffer::from_slice(&[d_vp.as_ptr()]).unwrap();
                let d_ob = DeviceBuffer::alloc(blen * qh * hd * 2).unwrap();
                unsafe {
                    cuda_check(
                        ffi::tusk_attn_suffix_splitkv_d256(
                            d_qb.as_ptr(),
                            d_gb.as_ptr(),
                            d_kb.as_ptr(),
                            d_vb.as_ptr(),
                            d_cub.as_ptr() as *const i32,
                            d_plb.as_ptr() as *const i32,
                            d_kpb.as_ptr() as *const *const c_void,
                            d_vpb.as_ptr() as *const *const c_void,
                            d_ob.as_mut_ptr(),
                            1,
                            blen as i32,
                            qh as i32,
                            kvh as i32,
                            0,
                            stream.raw(),
                        ),
                        "attn_b",
                    )
                    .unwrap();
                }
                stream.synchronize().unwrap();
                let mut hob = vec![bf16::ZERO; blen * qh * hd];
                d_ob.copy_to_host(&mut hob).unwrap();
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
        let stream = CudaStream::new().unwrap();

        // 1) Stress-test back-to-back block_reduce_sum -> block_reduce_max in rmsnorm_zc_fused (H=4096 INT8)
        let m = 29usize;
        let m_pad = 32usize;
        let h = 4096usize;
        let x0 = f32_to_bf16_vec(&det_vec(m * h, 501, 1.5));
        let delta = f32_to_bf16_vec(&det_vec(m * h, 502, 0.5));
        let w = f32_to_bf16_vec(&det_vec(h, 503, 0.3));
        let d_delta = DeviceBuffer::from_slice(&delta).unwrap();
        let d_w = DeviceBuffer::from_slice(&w).unwrap();
        let d_q = DeviceBuffer::alloc(m_pad * h).unwrap();
        let d_s = DeviceBuffer::alloc(m_pad * 4).unwrap();

        let mut ref_q = vec![0i8; m_pad * h];
        let mut ref_s = vec![0.0f32; m_pad];
        for iter in 0..25 {
            let d_res = DeviceBuffer::from_slice(&x0).unwrap();
            unsafe {
                cuda_check(
                    ffi::tusk_rmsnorm_zc_fused(
                        d_res.as_mut_ptr(),
                        d_delta.as_ptr(),
                        d_w.as_ptr(),
                        std::ptr::null_mut(),
                        d_q.as_mut_ptr(),
                        d_s.as_mut_ptr() as *mut f32,
                        m as i32,
                        m_pad as i32,
                        h as i32,
                        1e-6,
                        ffi::TUSK_QUANT_INT8,
                        stream.raw(),
                    ),
                    "rmsnorm_war_stress",
                )
                .unwrap();
            }
            stream.synchronize().unwrap();
            let mut got_q = vec![0i8; m_pad * h];
            let mut got_s = vec![0.0f32; m_pad];
            d_q.copy_to_host(&mut got_q).unwrap();
            d_s.copy_to_host(&mut got_s).unwrap();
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
        let d_xv = DeviceBuffer::from_slice(&xv).unwrap();
        let d_wv = DeviceBuffer::from_slice(&wv).unwrap();
        let d_bv = DeviceBuffer::from_slice(&bv).unwrap();
        let d_ov = DeviceBuffer::alloc(mv * hv * 2).unwrap();

        let mut ref_ln = vec![bf16::ZERO; mv * hv];
        for iter in 0..25 {
            unsafe {
                cuda_check(
                    ffi::tusk_layernorm_bf16(
                        d_xv.as_ptr(),
                        d_wv.as_ptr(),
                        d_bv.as_ptr(),
                        d_ov.as_mut_ptr(),
                        mv as i32,
                        hv as i32,
                        1e-6,
                        stream.raw(),
                    ),
                    "layernorm_war_stress",
                )
                .unwrap();
            }
            stream.synchronize().unwrap();
            let mut got_ln = vec![bf16::ZERO; mv * hv];
            d_ov.copy_to_host(&mut got_ln).unwrap();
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
        let d_h = DeviceBuffer::from_slice(&h_f32).unwrap();
        let d_sw = DeviceBuffer::from_slice(&sw_f32).unwrap();
        let d_out_all = DeviceBuffer::alloc(b_tot * n_slots * 4).unwrap();
        unsafe {
            cuda_check(
                ffi::tusk_slot_readout_f32(
                    d_h.as_ptr() as *const f32,
                    d_sw.as_ptr() as *const f32,
                    d_out_all.as_mut_ptr() as *mut f32,
                    b_tot as i32,
                    n_slots as i32,
                    h as i32,
                    stream.raw(),
                ),
                "slot_readout_all",
            )
            .unwrap();
        }
        stream.synchronize().unwrap();
        let mut h_all = vec![0.0f32; b_tot * n_slots];
        d_out_all.copy_to_host(&mut h_all).unwrap();

        for bi in 0..b_tot {
            let d_hb = DeviceBuffer::from_slice(&h_f32[bi * h..(bi + 1) * h]).unwrap();
            let d_ob = DeviceBuffer::alloc(n_slots * 4).unwrap();
            unsafe {
                cuda_check(
                    ffi::tusk_slot_readout_f32(
                        d_hb.as_ptr() as *const f32,
                        d_sw.as_ptr() as *const f32,
                        d_ob.as_mut_ptr() as *mut f32,
                        1,
                        n_slots as i32,
                        h as i32,
                        stream.raw(),
                    ),
                    "slot_readout_solo",
                )
                .unwrap();
            }
            stream.synchronize().unwrap();
            let mut hb = vec![0.0f32; n_slots];
            d_ob.copy_to_host(&mut hb).unwrap();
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
        let stream = CudaStream::new().unwrap();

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

        let d_kp = DeviceBuffer::from_slice(&kp).unwrap();
        let d_vp = DeviceBuffer::from_slice(&vp).unwrap();
        let d_qp = DeviceBuffer::from_slice(&qp).unwrap();
        let d_gp = DeviceBuffer::from_slice(&gp).unwrap();
        let d_op = DeviceBuffer::alloc(p_len * qh * hd * 2).unwrap();
        let d_qs = DeviceBuffer::from_slice(&qs).unwrap();
        let d_gs = DeviceBuffer::from_slice(&gs).unwrap();
        let d_ks = DeviceBuffer::from_slice(&ks).unwrap();
        let d_vs = DeviceBuffer::from_slice(&vs).unwrap();
        let d_os = DeviceBuffer::alloc(s_len * qh * hd * 2).unwrap();
        let d_cu = DeviceBuffer::from_slice(&[0i32, s_len as i32]).unwrap();
        let d_pl = DeviceBuffer::from_slice(&[p_len as i32]).unwrap();
        let d_kptrs = DeviceBuffer::from_slice(&[d_kp.as_ptr()]).unwrap();
        let d_vptrs = DeviceBuffer::from_slice(&[d_vp.as_ptr()]).unwrap();

        for is_causal in [0i32, 1i32] {
            unsafe {
                cuda_check(
                    ffi::tusk_attn_prefill_d256(
                        d_qp.as_ptr(),
                        d_gp.as_ptr(),
                        d_kp.as_ptr(),
                        d_vp.as_ptr(),
                        d_op.as_mut_ptr(),
                        p_len as i32,
                        qh as i32,
                        kvh as i32,
                        is_causal,
                        stream.raw(),
                    ),
                    "tc_prefill_multitile",
                )
                .unwrap();
                cuda_check(
                    ffi::tusk_attn_suffix_splitkv_d256(
                        d_qs.as_ptr(),
                        d_gs.as_ptr(),
                        d_ks.as_ptr(),
                        d_vs.as_ptr(),
                        d_cu.as_ptr() as *const i32,
                        d_pl.as_ptr() as *const i32,
                        d_kptrs.as_ptr() as *const *const c_void,
                        d_vptrs.as_ptr() as *const *const c_void,
                        d_os.as_mut_ptr(),
                        1,
                        s_len as i32,
                        qh as i32,
                        kvh as i32,
                        is_causal,
                        stream.raw(),
                    ),
                    "tc_suffix_multitile",
                )
                .unwrap();
            }
            stream.synchronize().unwrap();
            let mut hop = vec![bf16::ZERO; p_len * qh * hd];
            let mut hos = vec![bf16::ZERO; s_len * qh * hd];
            d_op.copy_to_host(&mut hop).unwrap();
            d_os.copy_to_host(&mut hos).unwrap();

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

        let d_vq = DeviceBuffer::from_slice(&vq).unwrap();
        let d_vk = DeviceBuffer::from_slice(&vk).unwrap();
        let d_vv = DeviceBuffer::from_slice(&vv).unwrap();
        let d_cu_v = DeviceBuffer::from_slice(&cu_v).unwrap();
        let d_vo = DeviceBuffer::alloc(total_v * nh * vd * 2).unwrap();

        unsafe {
            cuda_check(
                ffi::tusk_vision_attn_varlen_d72(
                    d_vq.as_ptr(),
                    d_vk.as_ptr(),
                    d_vv.as_ptr(),
                    d_cu_v.as_ptr() as *const i32,
                    d_vo.as_mut_ptr(),
                    seg_lens.len() as i32,
                    73,
                    nh as i32,
                    stream.raw(),
                ),
                "tc_vision_attn_d72",
            )
            .unwrap();
        }
        stream.synchronize().unwrap();
        let mut hvo = vec![bf16::ZERO; total_v * nh * vd];
        d_vo.copy_to_host(&mut hvo).unwrap();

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
    }
}
