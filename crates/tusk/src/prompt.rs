use crate::schema::{MediaItem, Question};
use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::collections::HashSet;
use std::path::Path;
use std::sync::OnceLock;
use tokenizers::Tokenizer;

pub const PROMPT_VERSION: &str = "qev-labels-v2";

pub const SYSTEM_PROMPT: &str = "Apply the question to the state. Choose exactly one of the listed options. \
Respond with only its uppercase letter, with no explanation or reasoning.";

pub const NOUL_DEFAULT_INSTRUCTIONS: &str =
    "Is the statement true, or is the answer to the question yes?";
pub const NOUL_DEFAULT_TRUE: &str = "the statement is true / the answer is yes";
pub const NOUL_DEFAULT_FALSE: &str = "the statement is false / the answer is no";

pub const NONE_OPTION: &str = "none of the options listed here";
pub const NONE_DESCRIPTION: &str =
    "The correct option is not among the options listed in this question.";

const LETTERS: [char; 26] = [
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S',
    'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
];

const NOT_ONE_TOKEN: &[&str] = &[
    "BQ", "BZ", "CJ", "CQ", "CZ", "DQ", "DZ", "EJ", "EY", "FJ", "FQ", "FV", "FZ", "GJ", "GK", "GQ",
    "GZ", "HJ", "IY", "JF", "JG", "JH", "JL", "JN", "JQ",
];

pub const MAX_SLOTS: usize = 256;

/// Returns the exact 256 `SLOT_LABELS` from `OneJev/qev/prompt.py` (A..Z, then AA..JU skipping
/// the 25 non-single-token pairs in Qwen3.5's BPE vocabulary).
pub fn slot_labels() -> &'static [String] {
    static LABELS: OnceLock<Vec<String>> = OnceLock::new();
    LABELS.get_or_init(|| {
        let excluded: HashSet<&str> = NOT_ONE_TOKEN.iter().copied().collect();
        let mut out = Vec::with_capacity(MAX_SLOTS);
        for c in LETTERS {
            out.push(c.to_string());
        }
        'outer: for a in LETTERS {
            for b in LETTERS {
                let mut s = String::with_capacity(2);
                s.push(a);
                s.push(b);
                if excluded.contains(s.as_str()) {
                    continue;
                }
                out.push(s);
                if out.len() == MAX_SLOTS {
                    break 'outer;
                }
            }
        }
        assert_eq!(out.len(), MAX_SLOTS);
        out
    })
}

pub fn render_entry(entry: Option<&Value>) -> String {
    match entry {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.trim().to_string(),
        Some(other) => serde_json::to_string_pretty(other).unwrap_or_default(),
    }
}

pub fn render_state(state: &Value) -> String {
    match state {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        other => serde_json::to_string_pretty(other).unwrap_or_default(),
    }
}

pub fn state_block(state: &Value) -> String {
    format!("<state>\n{}\n</state>\n\n", render_state(state))
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct RenderedQuestion {
    pub qid: String,
    pub kind: &'static str,
    pub labels: Vec<String>,
    pub descriptions: Vec<Value>,
    pub suffix: String,
    pub n_slots: usize,
}

/// Renders one question suffix byte-identically to `OneJev/qev/prompt.py:render_question`.
pub fn render_question(
    qid: &str,
    q: &Question,
    order: Option<&[usize]>,
) -> Result<RenderedQuestion> {
    let (kind, instructions, mut labels, mut names, mut descs): (
        &'static str,
        String,
        Vec<String>,
        Vec<String>,
        Vec<Value>,
    ) = match q {
        Question::Noul {
            instructions,
            criteria,
        } => {
            let inst = render_entry(instructions.as_ref());
            let inst = if inst.is_empty() {
                NOUL_DEFAULT_INSTRUCTIONS.to_string()
            } else {
                inst
            };
            let t = criteria
                .as_ref()
                .and_then(|c| c.r#true.as_ref())
                .filter(|v| !v.is_null())
                .map(|v| render_entry(Some(v)))
                .unwrap_or_else(|| NOUL_DEFAULT_TRUE.to_string());
            let f = criteria
                .as_ref()
                .and_then(|c| c.r#false.as_ref())
                .filter(|v| !v.is_null())
                .map(|v| render_entry(Some(v)))
                .unwrap_or_else(|| NOUL_DEFAULT_FALSE.to_string());
            (
                "noul",
                inst,
                vec!["yes".into(), "no".into()],
                vec!["yes".into(), "no".into()],
                vec![Value::String(t), Value::String(f)],
            )
        }
        Question::Choice {
            instructions,
            criteria,
        } => {
            let inst = render_entry(instructions.as_ref());
            let inst = if inst.is_empty() {
                "Which option applies to the state?".to_string()
            } else {
                inst
            };
            let labels: Vec<String> = criteria.keys().cloned().collect();
            let names = labels.clone();
            let descs: Vec<Value> = criteria.values().cloned().collect();
            ("choice", inst, labels, names, descs)
        }
        Question::Score {
            instructions,
            criteria,
        } => {
            let inst = render_entry(instructions.as_ref());
            let inst = if inst.is_empty() {
                "Which level describes the state?".to_string()
            } else {
                inst
            };
            let k = criteria.len();
            let labels: Vec<String> = (0..k).map(|i| i.to_string()).collect();
            let names: Vec<String> = (0..k).map(|i| format!("level {i}")).collect();
            let descs = criteria.clone();
            ("score", inst, labels, names, descs)
        }
    };

    let all_slots = slot_labels();
    if labels.len() > all_slots.len() {
        bail!(
            "{} options exceed the {} slots of prompt {PROMPT_VERSION}",
            labels.len(),
            all_slots.len()
        );
    }

    if let Some(ord) = order {
        labels = ord.iter().map(|&i| labels[i].clone()).collect();
        names = ord.iter().map(|&i| names[i].clone()).collect();
        descs = ord.iter().map(|&i| descs[i].clone()).collect();
    }

    let k = labels.len();
    let letters: Vec<&str> = all_slots[..k].iter().map(String::as_str).collect();
    let header = if kind != "score" {
        "Question:"
    } else {
        "Rate the state:"
    };

    let mut lines = Vec::with_capacity(k);
    for ((letter, name), desc) in letters.iter().zip(names.iter()).zip(descs.iter()) {
        let text = render_entry(Some(desc));
        if !text.is_empty() {
            lines.push(format!("{letter}. {name}: {text}"));
        } else {
            lines.push(format!("{letter}. {name}"));
        }
    }

    let answer_prefix = if k <= 26 {
        "Answer with one letter: "
    } else {
        "Answer with one label: "
    };
    let suffix = format!(
        "{header} {instructions}\n\nOptions:\n{}\n\n{answer_prefix}{}.",
        lines.join("\n"),
        letters.join(", ")
    );

    Ok(RenderedQuestion {
        qid: qid.to_string(),
        kind,
        labels,
        descriptions: descs,
        suffix,
        n_slots: k,
    })
}

/// Replaces `<image:N>` / `<video:N>` placeholders in `user_text` with Qwen3.5 vision blocks,
/// enforcing `OneJev/qev/media.py`'s exact 1-based, once-each, in-order contract.
pub fn expand_media_placeholders(user_text: &str, media: &[MediaItem]) -> Result<String> {
    if media.is_empty() {
        // Verify there are no stray placeholders when media is empty? OneJev only scans when media is non-empty.
        return Ok(user_text.to_string());
    }
    let bytes = user_text.as_bytes();
    let mut out = String::with_capacity(user_text.len() + media.len() * 48);
    let mut pos = 0usize;
    let mut seen: Vec<usize> = Vec::with_capacity(media.len());

    while pos < bytes.len() {
        if let Some(rel) = user_text[pos..].find('<') {
            let start = pos + rel;
            let rest = &user_text[start..];
            let matched = if let Some(after) = rest.strip_prefix("<image:") {
                parse_placeholder_num(after).map(|(n, end_rel)| ("image", n, start + 7 + end_rel))
            } else if let Some(after) = rest.strip_prefix("<video:") {
                parse_placeholder_num(after).map(|(n, end_rel)| ("video", n, start + 7 + end_rel))
            } else {
                None
            };

            if let Some((kind, n, end)) = matched {
                out.push_str(&user_text[pos..start]);
                if n < 1 || n > media.len() {
                    bail!(
                        "placeholder <{kind}:{n}> does not match media {n} of {}",
                        media.len()
                    );
                }
                let expected_kind = match &media[n - 1] {
                    MediaItem::Image { .. } => "image",
                    MediaItem::Video { .. } => "video",
                };
                if expected_kind != kind {
                    bail!(
                        "placeholder <{kind}:{n}> does not match media[{n}] type {expected_kind}"
                    );
                }
                if kind == "image" {
                    out.push_str("<|vision_start|><|image_pad|><|vision_end|>");
                } else {
                    let MediaItem::Video { frames, fps } = &media[n - 1] else {
                        unreachable!("kind checked above");
                    };
                    out.push_str(&video_block(frames.len(), crate::media::video_fps(*fps)?));
                }
                seen.push(n);
                pos = end;
            } else {
                out.push_str(&user_text[pos..start + 1]);
                pos = start + 1;
            }
        } else {
            out.push_str(&user_text[pos..]);
            break;
        }
    }

    let expected: Vec<usize> = (1..=media.len()).collect();
    if seen != expected {
        bail!(
            "media must be referenced once each, in order, by <image:N> / <video:N>; saw {:?} for {} items",
            seen,
            media.len()
        );
    }
    Ok(out)
}

/// The chat template's `<|vision_start|><|video_pad|><|vision_end|>` with the pad replaced the way
/// transformers' Qwen3VLProcessor replaces it: one `<{t:.1f} seconds>` + vision block per temporal
/// patch (each pad is later expanded to that patch's merged token count). The template's own start
/// and end tokens stay around the per-patch blocks, as in qev's (and training's) prompts.
fn video_block(num_frames: usize, fps: f64) -> String {
    let mut out = String::from("<|vision_start|>");
    for t in crate::media::video_timestamps(num_frames, fps) {
        out.push('<');
        out.push_str(&crate::media::format_seconds(t));
        out.push_str(" seconds><|vision_start|><|video_pad|><|vision_end|>");
    }
    out.push_str("<|vision_end|>");
    out
}

fn parse_placeholder_num(after_colon: &str) -> Option<(usize, usize)> {
    let close = after_colon.find('>')?;
    let digits = &after_colon[..close];
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let n = digits.parse::<usize>().ok()?;
    Some((n, close + 1))
}

/// Renders the exact Qwen3.5 chat-templated prompt with `add_generation_prompt=True` and
/// `enable_thinking=False` (matching `elephant-1/chat_template.jinja` byte-for-byte).
pub fn render_chat_prompt(state: &Value, suffix: &str, media: &[MediaItem]) -> Result<String> {
    let state_txt = expand_media_placeholders(&state_block(state), media)?;
    // Verify no placeholders leaked into the suffix
    if !media.is_empty() && (suffix.contains("<image:") || suffix.contains("<video:")) {
        bail!("media placeholders belong in the state, not in a question");
    }
    let user_combined = format!("{state_txt}{suffix}");
    let user_trimmed = user_combined.trim();
    Ok(format!(
        "<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n\
         <|im_start|>user\n{user_trimmed}<|im_end|>\n\
         <|im_start|>assistant\n<think>\n\n</think>\n\n"
    ))
}

/// Verified Qwen3.5 tokenizer wrapper holding the exact 256 answer-slot token IDs.
pub struct ElephantTokenizer {
    pub inner: Tokenizer,
    pub slot_ids: Vec<u32>,
    pub image_token_id: u32,
    pub video_token_id: u32,
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,
}

impl ElephantTokenizer {
    pub fn from_dir(
        model_dir: &Path,
        n_slots: usize,
        image_token_id: u32,
        video_token_id: u32,
        vision_start_token_id: u32,
        vision_end_token_id: u32,
    ) -> Result<Self> {
        let tok_path = model_dir.join("tokenizer.json");
        let inner = Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow::anyhow!("failed to load {}: {e}", tok_path.display()))?;

        let labels = slot_labels();
        let target_slots = n_slots.min(labels.len());
        let mut slot_ids = Vec::with_capacity(target_slots);
        let mut seen = HashSet::with_capacity(target_slots);

        for label in &labels[..target_slots] {
            let enc = inner
                .encode(label.as_str(), false)
                .map_err(|e| anyhow::anyhow!("failed to encode slot {label:?}: {e}"))?;
            let ids = enc.get_ids();
            if ids.len() != 1 {
                bail!(
                    "answer slot {label:?} encodes to {} tokens (expected 1)",
                    ids.len()
                );
            }
            let decoded = inner
                .decode(ids, false)
                .map_err(|e| anyhow::anyhow!("failed to decode slot {label:?}: {e}"))?;
            if decoded != *label {
                bail!("answer slot {label:?} round-trips to {decoded:?}");
            }
            if !seen.insert(ids[0]) {
                bail!("answer slot token collision on {label:?} (id={})", ids[0]);
            }
            slot_ids.push(ids[0]);
        }

        Ok(Self {
            inner,
            slot_ids,
            image_token_id,
            video_token_id,
            vision_start_token_id,
            vision_end_token_id,
        })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("tokenizer encode failed: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Tokenizes a shared prefix and all question suffixes, enforcing the exact
    /// block-bidirectional boundary invariant (`qev/engine.py:_split` & `qev/readout.py:token_layout`):
    /// the longest common token prefix across branches MUST equal the exact character-offset boundary
    /// at `suffix_start`. Also expands the i-th `<|image_pad|>` / `<|video_pad|>` token (in prompt
    /// order) to `vision_token_counts[i]` copies and returns `mm_token_type_ids` (`0` = text,
    /// `1` = image, `2` = video) for `get_rope_index`.
    pub fn split_prefix_and_suffixes(
        &self,
        state: &Value,
        rendered: &[RenderedQuestion],
        media: &[MediaItem],
        vision_token_counts: &[usize],
        enforce_noncausal_boundary: bool,
    ) -> Result<TokenizedRequest> {
        let mut prompts = Vec::with_capacity(rendered.len());
        let mut full_ids = Vec::with_capacity(rendered.len());
        let mut suffix_starts = Vec::with_capacity(rendered.len());

        for r in rendered {
            let p = render_chat_prompt(state, &r.suffix, media)?;
            let start = p
                .rfind(&r.suffix)
                .context("rendered suffix not found inside chat prompt")?;
            let ids = self.encode(&p)?;
            prompts.push(p);
            full_ids.push(ids);
            suffix_starts.push(start);
        }

        // Longest common prefix up to the end of the state block (matching QEV_PREFIX_MARK)
        const MARK: &str = "QEV_PREFIX_MARK";
        let mark_prompt = render_chat_prompt(state, MARK, media)?;
        // `rfind`: the marker is appended after the state, which may itself contain the text.
        let cut = mark_prompt
            .rfind(MARK)
            .context("prefix marker missing from prompt")?;
        let prefix_unexpanded_raw = self.encode(&mark_prompt[..cut])?;
        let mut n = prefix_unexpanded_raw.len();
        while n > 0
            && !full_ids
                .iter()
                .all(|ids| ids.len() >= n && ids[..n] == prefix_unexpanded_raw[..n])
        {
            n -= 1;
        }
        let prefix_unexpanded = prefix_unexpanded_raw[..n].to_vec();
        let suffixes: Vec<Vec<u32>> = full_ids.iter().map(|ids| ids[n..].to_vec()).collect();
        if suffixes.iter().any(|s| s.is_empty()) {
            bail!("a branch has an empty suffix; state block boundary mismatch");
        }

        // Check no vision special tokens appear inside any suffix
        let vision_ids = [
            self.image_token_id,
            self.video_token_id,
            self.vision_start_token_id,
            self.vision_end_token_id,
        ];
        if suffixes
            .iter()
            .any(|s| s.iter().any(|t| vision_ids.contains(t)))
        {
            bail!("vision tokens found inside question suffix");
        }

        // Verify character-offset block boundary for noncausal attention
        if enforce_noncausal_boundary {
            for (prompt, &start) in prompts.iter().zip(suffix_starts.iter()) {
                let enc = self
                    .inner
                    .encode(prompt.as_str(), false)
                    .map_err(|e| anyhow::anyhow!("tokenizer offset encode failed: {e}"))?;
                let offsets = enc.get_offsets();
                // bisect_right on token end offsets <= start
                let prefix_by_offset = offsets.partition_point(|&(_, end)| end <= start);
                if prefix_by_offset != n {
                    bail!(
                        "prefix block ends at token {prefix_by_offset} by character offset, \
                         but shared cache prefix ends at {n}"
                    );
                }
            }
        }

        // Expand each vision pad in the prefix to its merged visual token count
        let mut prefix_ids =
            Vec::with_capacity(prefix_unexpanded.len() + vision_token_counts.iter().sum::<usize>());
        let mut mm_token_type_ids = Vec::with_capacity(prefix_ids.capacity());
        let mut vis_idx = 0usize;
        for &tok in &prefix_unexpanded {
            let kind = if tok == self.image_token_id {
                1
            } else if tok == self.video_token_id {
                2
            } else {
                0
            };
            if kind == 0 {
                prefix_ids.push(tok);
                mm_token_type_ids.push(0i32);
                continue;
            }
            let count = *vision_token_counts
                .get(vis_idx)
                .context("more vision pad tokens than loaded images and video patches")?;
            vis_idx += 1;
            for _ in 0..count {
                prefix_ids.push(tok);
                mm_token_type_ids.push(kind);
            }
        }
        if vis_idx != vision_token_counts.len() {
            bail!(
                "expanded {vis_idx} vision placeholders, expected {}",
                vision_token_counts.len()
            );
        }

        Ok(TokenizedRequest {
            prefix_ids,
            mm_token_type_ids,
            suffixes,
            first_prompt: prompts.into_iter().next().unwrap_or_default(),
        })
    }
}

#[derive(Debug, Clone)]
pub struct TokenizedRequest {
    pub prefix_ids: Vec<u32>,
    pub mm_token_type_ids: Vec<i32>,
    pub suffixes: Vec<Vec<u32>>,
    pub first_prompt: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use indexmap::IndexMap;
    use serde_json::json;

    #[test]
    fn test_video_block_matches_qwen3vl_processor() {
        // transformers replaces only <|video_pad|>, so the template's start/end tokens wrap the
        // per-patch blocks; qev's (and training's) prompts look exactly like this.
        assert_eq!(
            video_block(5, 2.0),
            "<|vision_start|><0.2 seconds><|vision_start|><|video_pad|><|vision_end|>\
             <1.2 seconds><|vision_start|><|video_pad|><|vision_end|>\
             <2.0 seconds><|vision_start|><|video_pad|><|vision_end|><|vision_end|>"
        );
    }

    #[test]
    fn test_slot_labels_exact_256() {
        let labels = slot_labels();
        assert_eq!(labels.len(), 256);
        assert_eq!(labels[0], "A");
        assert_eq!(labels[25], "Z");
        assert_eq!(labels[26], "AA");
        assert_eq!(labels[255], "JU");
        for bad in NOT_ONE_TOKEN {
            assert!(!labels.iter().any(|l| l == bad), "{bad} must be excluded");
        }
    }

    #[test]
    fn test_render_question_matches_qev() {
        let q = Question::Noul {
            instructions: Some(json!("Is the customer asking for a refund?")),
            criteria: None,
        };
        let r = render_question("refund", &q, None).unwrap();
        assert_eq!(
            r.suffix,
            "Question: Is the customer asking for a refund?\n\n\
             Options:\n\
             A. yes: the statement is true / the answer is yes\n\
             B. no: the statement is false / the answer is no\n\n\
             Answer with one letter: A, B."
        );

        let mut crit = IndexMap::new();
        crit.insert("billing".to_string(), json!("Charges, refunds"));
        crit.insert("fraud".to_string(), json!(""));
        let qc = Question::Choice {
            instructions: Some(json!("Which team?")),
            criteria: crit,
        };
        let rc = render_question("team", &qc, None).unwrap();
        assert_eq!(
            rc.suffix,
            "Question: Which team?\n\nOptions:\nA. billing: Charges, refunds\nB. fraud\n\nAnswer with one letter: A, B."
        );

        let qs = Question::Score {
            instructions: Some(json!("How urgent?")),
            criteria: vec![json!("Can wait"), json!("Now")],
        };
        let rs = render_question("urg", &qs, None).unwrap();
        assert_eq!(
            rs.suffix,
            "Rate the state: How urgent?\n\nOptions:\nA. level 0: Can wait\nB. level 1: Now\n\nAnswer with one letter: A, B."
        );
    }

    #[test]
    fn test_chat_prompt_has_empty_think_block() {
        let q = Question::Noul {
            instructions: Some(json!("Test?")),
            criteria: None,
        };
        let r = render_question("t", &q, None).unwrap();
        let p = render_chat_prompt(&json!("hello"), &r.suffix, &[]).unwrap();
        assert!(p.starts_with("<|im_start|>system\nApply the question to the state."));
        assert!(p.contains("<state>\nhello\n</state>\n\nQuestion: Test?"));
        assert!(p.ends_with("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    }

    #[test]
    fn test_media_placeholder_expansion() {
        let media = vec![MediaItem::Image {
            path: None,
            url: None,
            data: Some("abc".into()),
        }];
        let expanded = expand_media_placeholders("Look at <image:1> carefully.", &media).unwrap();
        assert_eq!(
            expanded,
            "Look at <|vision_start|><|image_pad|><|vision_end|> carefully."
        );
    }
}
