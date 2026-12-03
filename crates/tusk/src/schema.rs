use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

pub const MAX_CHOICE_OPTIONS: usize = 255;
pub const MAX_SCORE_LEVELS: usize = 10;

#[derive(Debug, Error)]
pub enum SchemaError {
    #[error("at least one question is required")]
    EmptyQuestions,
    #[error("choice question {0:?} needs at least one option in criteria")]
    EmptyChoice(String),
    #[error("choice question {0:?} has {1} options, maximum is {MAX_CHOICE_OPTIONS}")]
    TooManyChoiceOptions(String, usize),
    #[error("score question {0:?} needs at least one level in criteria")]
    EmptyScore(String),
    #[error("score question {0:?} has {1} levels, maximum is {MAX_SCORE_LEVELS}")]
    TooManyScoreLevels(String, usize),
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct NoulCriteria {
    #[serde(rename = "true", default)]
    pub r#true: Option<Value>,
    #[serde(rename = "false", default)]
    pub r#false: Option<Value>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Question {
    Noul {
        #[serde(default)]
        instructions: Option<Value>,
        #[serde(default)]
        criteria: Option<NoulCriteria>,
    },
    Choice {
        #[serde(default)]
        instructions: Option<Value>,
        criteria: IndexMap<String, Value>,
    },
    Score {
        #[serde(default)]
        instructions: Option<Value>,
        criteria: Vec<Value>,
    },
}

#[allow(dead_code)]
impl Question {
    pub fn kind(&self) -> &'static str {
        match self {
            Question::Noul { .. } => "noul",
            Question::Choice { .. } => "choice",
            Question::Score { .. } => "score",
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum MediaItem {
    Image {
        #[serde(default)]
        path: Option<String>,
        #[serde(default)]
        url: Option<String>,
        #[serde(default)]
        data: Option<String>,
    },
    Video {
        frames: Vec<Value>,
        #[serde(default)]
        fps: Option<f64>,
    },
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SystemOneRequest {
    #[serde(default)]
    pub state: Value,
    #[serde(default = "default_model")]
    pub model: String,
    pub questions: IndexMap<String, Question>,
    #[serde(default)]
    pub media: Option<Vec<MediaItem>>,
}

fn default_model() -> String {
    "jev-latest".to_string()
}

impl SystemOneRequest {
    pub fn validate(&self) -> Result<(), SchemaError> {
        if self.questions.is_empty() {
            return Err(SchemaError::EmptyQuestions);
        }
        for (qid, q) in &self.questions {
            match q {
                Question::Noul { .. } => {}
                Question::Choice { criteria, .. } => {
                    if criteria.is_empty() {
                        return Err(SchemaError::EmptyChoice(qid.clone()));
                    }
                    if criteria.len() > MAX_CHOICE_OPTIONS {
                        return Err(SchemaError::TooManyChoiceOptions(
                            qid.clone(),
                            criteria.len(),
                        ));
                    }
                }
                Question::Score { criteria, .. } => {
                    if criteria.is_empty() {
                        return Err(SchemaError::EmptyScore(qid.clone()));
                    }
                    if criteria.len() > MAX_SCORE_LEVELS {
                        return Err(SchemaError::TooManyScoreLevels(qid.clone(), criteria.len()));
                    }
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Answer {
    Noul {
        noul: f64,
    },
    Choice {
        choice: String,
        probabilities: IndexMap<String, f64>,
        confidence: f64,
    },
    Score {
        score: f64,
        legend: IndexMap<String, Value>,
        probabilities: IndexMap<String, f64>,
        confidence: f64,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Usage {
    pub input_tokens: usize,
    pub output_tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemOneResponse {
    pub model: String,
    pub answers: IndexMap<String, Answer>,
    pub usage: Usage,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelMetadata {
    pub name: String,
    pub description: String,
    pub release_date: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelMetadataList {
    pub models: Vec<ModelMetadata>,
}

// --- Exact math ported from OneJev qev/calibrate.py & qev/answers.py ---

pub fn softmax(logits: &[f64], temperature: f64) -> Vec<f64> {
    if logits.is_empty() {
        return Vec::new();
    }
    let scaled: Vec<f64> = logits.iter().map(|&x| x / temperature).collect();
    let max_v = scaled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = scaled.iter().map(|&x| (x - max_v).exp()).collect();
    let sum: f64 = weights.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        vec![1.0 / (logits.len() as f64); logits.len()]
    } else {
        weights.into_iter().map(|w| w / sum).collect()
    }
}

fn normalize(probs: &[f64]) -> Vec<f64> {
    let total: f64 = probs.iter().sum();
    if total <= 0.0 || !total.is_finite() {
        vec![1.0 / (probs.len().max(1) as f64); probs.len()]
    } else {
        probs.iter().map(|&p| p / total).collect()
    }
}

pub fn round6(x: f64) -> f64 {
    (x * 1_000_000.0).round() / 1_000_000.0
}

pub fn choice_confidence(probs: &[f64]) -> f64 {
    if probs.len() <= 1 {
        return 1.0;
    }
    let p = normalize(probs);
    let uniform = 1.0 / (p.len() as f64);
    let peak = p.iter().copied().fold(0.0_f64, f64::max);
    (peak - uniform) / (1.0 - uniform)
}

pub fn score_confidence(probs: &[f64]) -> f64 {
    if probs.len() <= 1 {
        return 1.0;
    }
    let p = normalize(probs);
    let k = p.len();
    let mut mode = 0usize;
    let mut best = p[0];
    for (i, &pi) in p.iter().enumerate().skip(1) {
        if pi > best {
            best = pi;
            mode = i;
        }
    }
    let distance: f64 = p
        .iter()
        .enumerate()
        .map(|(i, &pi)| pi * ((i as isize - mode as isize).abs() as f64))
        .sum();
    let center = (k as f64 - 1.0) / 2.0;
    let uniform_mad: f64 = (0..k).map(|i| ((i as f64) - center).abs()).sum::<f64>() / (k as f64);
    (1.0 - distance / uniform_mad).max(0.0)
}

pub fn expected_score(probs: &[f64]) -> f64 {
    let p = normalize(probs);
    p.iter().enumerate().map(|(i, &pi)| (i as f64) * pi).sum()
}

pub fn make_noul(p_yes: f64) -> Answer {
    Answer::Noul {
        noul: round6(p_yes.clamp(0.0, 1.0)),
    }
}

pub fn make_choice(options: &[String], probs: &[f64]) -> Answer {
    let p = normalize(probs);
    let mut best = 0usize;
    let mut best_p = p[0];
    for (i, &pi) in p.iter().enumerate().skip(1) {
        if pi > best_p {
            best_p = pi;
            best = i;
        }
    }
    let mut map = IndexMap::with_capacity(options.len());
    for (o, &pi) in options.iter().zip(p.iter()) {
        map.insert(o.clone(), round6(pi));
    }
    Answer::Choice {
        choice: options[best].clone(),
        probabilities: map,
        confidence: round6(choice_confidence(&p)),
    }
}

pub fn make_score(levels: &[Value], probs: &[f64]) -> Answer {
    let p = normalize(probs);
    let mut legend = IndexMap::with_capacity(levels.len());
    let mut map = IndexMap::with_capacity(levels.len());
    for (i, (lvl, &pi)) in levels.iter().zip(p.iter()).enumerate() {
        let key = i.to_string();
        legend.insert(key.clone(), lvl.clone());
        map.insert(key, round6(pi));
    }
    Answer::Score {
        score: round6(expected_score(&p)),
        legend,
        probabilities: map,
        confidence: round6(score_confidence(&p)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_choice_confidence_exact() {
        assert!((choice_confidence(&[0.25, 0.25, 0.25, 0.25]) - 0.0).abs() < 1e-12);
        assert!((choice_confidence(&[1.0, 0.0, 0.0, 0.0]) - 1.0).abs() < 1e-12);
        assert!(
            (choice_confidence(&[0.86, 0.01, 0.04, 0.09]) - (0.86 - 0.25) / 0.75).abs() < 1e-12
        );
        assert_eq!(choice_confidence(&[1.0]), 1.0);
    }

    #[test]
    fn test_score_confidence_exact() {
        // Uniform over 3 levels [0, 1, 2]: mode=0 (first tie), center=1, uniform_mad=2/3, distance=1.0 -> max(0, 1 - 1.5)=0.0
        assert!((score_confidence(&[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]) - 0.0).abs() < 1e-12);
        // Certainty on level 2: distance=0 -> 1.0
        assert!((score_confidence(&[0.0, 0.0, 1.0]) - 1.0).abs() < 1e-12);
        // [0.1, 0.7, 0.2]: mode=1, distance=0.1*1 + 0.2*1 = 0.3, uniform_mad = (1+0+1)/3 = 2/3 -> 1 - 0.45 = 0.55
        assert!((score_confidence(&[0.1, 0.7, 0.2]) - 0.55).abs() < 1e-12);
        assert!((expected_score(&[0.1, 0.7, 0.2]) - 1.1).abs() < 1e-12);
    }

    #[test]
    fn test_make_answers() {
        let a = make_choice(&["billing".into(), "tech".into()], &[0.9, 0.1]);
        match a {
            Answer::Choice {
                choice,
                confidence,
                probabilities,
            } => {
                assert_eq!(choice, "billing");
                assert_eq!(confidence, 0.8);
                assert_eq!(probabilities["billing"], 0.9);
            }
            _ => panic!("expected choice"),
        }
        let s = make_score(
            &[json!("low"), json!("mid"), json!("high")],
            &[0.1, 0.7, 0.2],
        );
        match s {
            Answer::Score {
                score,
                confidence,
                legend,
                ..
            } => {
                assert_eq!(score, 1.1);
                assert_eq!(confidence, 0.55);
                assert_eq!(legend["2"], json!("high"));
            }
            _ => panic!("expected score"),
        }
    }
}
