use crate::metrics::{self, Metrics};
use crate::prompt::PROMPT_VERSION;
use crate::scheduler::BatchScheduler;
use crate::schema::{ModelMetadata, ModelMetadataList, SystemOneRequest};
use axum::extract::{DefaultBodyLimit, Query, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::middleware;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;
use uuid::Uuid;

#[derive(Clone)]
pub struct AppState {
    pub scheduler: BatchScheduler,
    pub model_name: String,
    pub aliases: Arc<HashSet<String>>,
    pub default_debias: usize,
    pub metrics: Arc<Metrics>,
}

#[derive(Debug, Deserialize)]
pub struct SystemOneQuery {
    #[serde(default)]
    pub debug: Option<String>,
    #[serde(default)]
    pub debias: Option<usize>,
}

pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/systemone", post(systemone))
        .route("/metrics", get(metrics_endpoint))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(middleware::from_fn_with_state(
            state.metrics.clone(),
            metrics::track,
        ))
        .with_state(state)
}

async fn metrics_endpoint(State(st): State<AppState>) -> Response {
    let body = metrics::render(&st.metrics, &st.scheduler, &st.model_name).await;
    (
        [(
            axum::http::header::CONTENT_TYPE,
            HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
        )],
        body,
    )
        .into_response()
}

async fn health(State(st): State<AppState>) -> Response {
    let info = &st.scheduler.info;
    let cache = match st.scheduler.cache_stats().await {
        Ok(c) => c,
        Err(e) => {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({ "status": "unavailable", "error": format!("{e:#}") })),
            )
                .into_response();
        }
    };
    let total_lookups = cache.hits + cache.misses;
    let hit_rate = if total_lookups > 0 {
        cache.hits as f64 / total_lookups as f64
    } else {
        0.0
    };
    Json(json!({
        "status": "ok",
        "engine": "tusk",
        "model": st.model_name,
        "prompt_version": PROMPT_VERSION,
        "gpu_arch": format!("sm_{}", info.sm_code),
        "quant_mode": info.quant_mode,
        "fp8_outer_vec": info.fp8_outer_vec,
        "cpu_embed": info.cpu_embed,
        "multimodal": info.multimodal,
        "attention": info.attention,
        "readout": info.readout,
        "fork_mode": info.fork_mode,
        "fork_max_abs_diff": info.fork_max_abs_diff,
        "calibration": info.calibration,
        "resident_vram_gib": (info.resident_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0) * 1000.0).round() / 1000.0,
        "vram_budget_gib": (info.vram_budget_bytes as f64 / (1024.0 * 1024.0 * 1024.0) * 1000.0).round() / 1000.0,
        "gpu_memory_utilization": info.gpu_memory_utilization,
        "prefix_cache": {
            "entries": cache.entries,
            "used_mb": cache.used_bytes / (1024 * 1024),
            "max_mb": cache.max_bytes / (1024 * 1024),
            "pool_mb": cache.pool_bytes / (1024 * 1024),
            "hits": cache.hits,
            "misses": cache.misses,
            "evictions": cache.evictions,
            "hit_rate": (hit_rate * 10000.0).round() / 10000.0,
        }
    }))
    .into_response()
}

async fn list_models(State(st): State<AppState>) -> impl IntoResponse {
    let info = &st.scheduler.info;
    let mut items = vec![ModelMetadata {
        name: st.model_name.clone(),
        description: format!(
            "tusk {} decision model ({}, {}, {})",
            st.model_name, info.model_type, info.quant_mode, info.attention
        ),
        release_date: "2026-10-21".to_string(),
    }];
    let mut sorted_aliases: Vec<&String> = st.aliases.iter().collect();
    sorted_aliases.sort();
    for a in sorted_aliases {
        if a != &st.model_name {
            items.push(ModelMetadata {
                name: a.clone(),
                description: format!("alias for {}", st.model_name),
                release_date: "2026-10-21".to_string(),
            });
        }
    }
    Json(ModelMetadataList { models: items })
}

async fn systemone(
    State(st): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<SystemOneQuery>,
    body: axum::body::Bytes,
) -> Response {
    let t0 = Instant::now();
    let req_id = headers
        .get("x-typesafe-request-id")
        .and_then(|v| v.to_str().ok())
        .map(String::from)
        .unwrap_or_else(|| format!("tusk-{}", &Uuid::new_v4().simple().to_string()[..16]));

    let req: SystemOneRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => {
            return with_headers(
                (
                    StatusCode::UNPROCESSABLE_ENTITY,
                    Json(json!({
                        "detail": [{"loc": ["body"], "msg": e.to_string(), "type": "json_invalid"}]
                    })),
                )
                    .into_response(),
                &req_id,
                t0,
            );
        }
    };

    if let Err(e) = req.validate() {
        return with_headers(
            (
                StatusCode::UNPROCESSABLE_ENTITY,
                Json(json!({
                    "detail": [{"loc": ["body"], "msg": e.to_string(), "type": "value_error"}]
                })),
            )
                .into_response(),
            &req_id,
            t0,
        );
    }

    let requested = if req.model.is_empty() {
        "jev-latest"
    } else {
        req.model.as_str()
    };
    if requested != st.model_name && !st.aliases.contains(requested) {
        let mut allowed: Vec<&String> = st.aliases.iter().collect();
        allowed.sort();
        return with_headers(
            (
                StatusCode::NOT_FOUND,
                Json(json!({
                    "detail": format!(
                        "model {requested:?} is not served; available: {} plus aliases {:?}",
                        st.model_name, allowed
                    )
                })),
            )
                .into_response(),
            &req_id,
            t0,
        );
    }

    let debug = q
        .debug
        .as_deref()
        .is_some_and(|v| !v.is_empty() && v != "0" && !v.eq_ignore_ascii_case("false"));
    let debias = q.debias.unwrap_or(st.default_debias).max(1);

    match st.scheduler.decide(req, debias, debug).await {
        Ok((mut resp, meta)) => {
            resp.model = st.model_name.clone();
            let mut val: Value = serde_json::to_value(&resp).unwrap_or(Value::Null);
            if let Value::Object(ref mut map) = val {
                map.insert("qev".to_string(), meta);
            }
            with_headers((StatusCode::OK, Json(val)).into_response(), &req_id, t0)
        }
        Err(e) => {
            let msg = format!("{e:#}");
            let status = if msg.contains("limit is")
                || msg.contains("placeholder")
                || msg.contains("media")
                || msg.contains("options exceed")
            {
                StatusCode::UNPROCESSABLE_ENTITY
            } else {
                StatusCode::INTERNAL_SERVER_ERROR
            };
            with_headers(
                (
                    status,
                    Json(json!({
                        "detail": [{"loc": ["body"], "msg": msg, "type": "value_error"}]
                    })),
                )
                    .into_response(),
                &req_id,
                t0,
            )
        }
    }
}

fn with_headers(mut resp: Response, req_id: &str, t0: Instant) -> Response {
    let ms = format!("{:.2}", t0.elapsed().as_secs_f64() * 1000.0);
    if let Ok(v) = HeaderValue::from_str(req_id) {
        resp.headers_mut().insert("x-typesafe-request-id", v);
    }
    if let Ok(v) = HeaderValue::from_str(&ms) {
        resp.headers_mut()
            .insert("x-tusk-server-time-ms", v.clone());
        resp.headers_mut().insert("x-qev-server-time-ms", v);
    }
    resp
}
