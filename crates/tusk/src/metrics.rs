//! Prometheus metrics for `GET /metrics`, mirroring qev's endpoint (same families, labels, path
//! normalisation and histogram buckets) under a `tusk_` prefix, plus tusk-only queue, prefix-cache and
//! worker-liveness series.

use crate::scheduler::{BatchScheduler, WorkerStats};
use axum::extract::{MatchedPath, Request, State};
use axum::middleware::Next;
use axum::response::Response;
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Request-duration histogram buckets in seconds (qev's).
const BUCKETS: [f64; 13] = [
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0,
];

/// Paths reported as themselves; anything else is `*`, so scanners cannot grow label cardinality.
const KNOWN_PATHS: [&str; 5] = ["/", "/health", "/metrics", "/v1/models", "/v1/systemone"];

/// Standard HTTP methods reported as themselves; anything else is `OTHER`, so client-controlled
/// extension methods cannot grow label cardinality.
const KNOWN_METHODS: [&str; 7] = ["GET", "POST", "HEAD", "OPTIONS", "PUT", "DELETE", "PATCH"];

#[derive(Default)]
struct Histogram {
    counts: [u64; BUCKETS.len()],
    count: u64,
    sum: f64,
}

pub struct Metrics {
    start_time: f64,
    in_flight: AtomicI64,
    /// (path, method, status) -> count
    requests: Mutex<BTreeMap<(&'static str, &'static str, u16), u64>>,
    durations: Mutex<BTreeMap<&'static str, Histogram>>,
}

impl Metrics {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            start_time: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0.0, |d| d.as_secs_f64()),
            in_flight: AtomicI64::new(0),
            requests: Mutex::new(BTreeMap::new()),
            durations: Mutex::new(BTreeMap::new()),
        })
    }

    fn observe(&self, path: &'static str, method: &'static str, status: u16, seconds: f64) {
        *self
            .requests
            .lock()
            .entry((path, method, status))
            .or_default() += 1;
        let mut durations = self.durations.lock();
        let h = durations.entry(path).or_default();
        for (i, &b) in BUCKETS.iter().enumerate() {
            if seconds <= b {
                h.counts[i] += 1;
            }
        }
        h.count += 1;
        h.sum += seconds;
    }
}

fn normalize_path(path: &str) -> &'static str {
    KNOWN_PATHS
        .iter()
        .copied()
        .find(|&p| p == path)
        .unwrap_or("*")
}

fn normalize_method(method: &str) -> &'static str {
    KNOWN_METHODS
        .iter()
        .copied()
        .find(|&m| m == method)
        .unwrap_or("OTHER")
}

/// Decrements `in_flight` even if the request future is dropped (client disconnect).
struct InFlight<'a>(&'a AtomicI64);

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Counts every request and times it to the start of the response. The `/metrics` scrape is
/// counted but excluded from `in_flight`.
pub async fn track(State(metrics): State<Arc<Metrics>>, req: Request, next: Next) -> Response {
    let raw_path = req
        .extensions()
        .get::<MatchedPath>()
        .map_or_else(|| req.uri().path().to_string(), |p| p.as_str().to_string());
    let path = normalize_path(&raw_path);
    let method = normalize_method(req.method().as_str());
    let _guard = (path != "/metrics").then(|| {
        metrics.in_flight.fetch_add(1, Ordering::Relaxed);
        InFlight(&metrics.in_flight)
    });
    let t0 = Instant::now();
    let resp = next.run(req).await;
    metrics.observe(
        path,
        method,
        resp.status().as_u16(),
        t0.elapsed().as_secs_f64(),
    );
    resp
}

fn escape_label(v: &str) -> String {
    v.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

fn family(out: &mut String, name: &str, kind: &str, help: &str) {
    let _ = writeln!(out, "# HELP {name} {help}");
    let _ = writeln!(out, "# TYPE {name} {kind}");
}

/// Resident set size and total CPU time of this process, from /proc (Linux).
fn process_stats() -> (Option<f64>, Option<f64>) {
    let rss = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find_map(|l| l.strip_prefix("VmRSS:"))
                .and_then(|v| v.split_whitespace().next()?.parse::<f64>().ok())
                .map(|kb| kb * 1024.0)
        });
    // Fields after the parenthesised command name: state is field 3, utime 14, stime 15, in
    // clock ticks, which /proc always reports at USER_HZ = 100.
    let cpu = std::fs::read_to_string("/proc/self/stat")
        .ok()
        .and_then(|s| {
            let rest = &s[s.rfind(')')? + 1..];
            let f: Vec<&str> = rest.split_whitespace().collect();
            let utime: f64 = f.get(11)?.parse().ok()?;
            let stime: f64 = f.get(12)?.parse().ok()?;
            Some((utime + stime) / 100.0)
        });
    (rss, cpu)
}

pub async fn render(metrics: &Metrics, scheduler: &BatchScheduler, model_name: &str) -> String {
    let info = &scheduler.info;
    let worker: Option<WorkerStats> = scheduler.worker_stats().await.ok();
    let mut out = String::with_capacity(4096);

    family(&mut out, "tusk_info", "gauge", "Engine identity; always 1.");
    let _ = writeln!(
        out,
        "tusk_info{{model=\"{}\",engine=\"tusk\",version=\"{}\",quant=\"{}\",attention=\"{}\",fork_mode=\"{}\",gpu_arch=\"sm_{}\"}} 1",
        escape_label(model_name),
        env!("CARGO_PKG_VERSION"),
        info.quant_mode,
        info.attention,
        info.fork_mode,
        info.sm_code
    );
    family(
        &mut out,
        "tusk_start_time_seconds",
        "gauge",
        "Process start time (Unix seconds).",
    );
    let _ = writeln!(out, "tusk_start_time_seconds {}", metrics.start_time);
    family(
        &mut out,
        "tusk_in_flight",
        "gauge",
        "HTTP requests being handled now, excluding /metrics scrapes.",
    );
    let _ = writeln!(
        out,
        "tusk_in_flight {}",
        metrics.in_flight.load(Ordering::Relaxed)
    );
    family(
        &mut out,
        "tusk_queue_depth",
        "gauge",
        "Messages waiting for the GPU worker.",
    );
    let _ = writeln!(out, "tusk_queue_depth {}", scheduler.queue_depth());

    family(
        &mut out,
        "tusk_requests_total",
        "counter",
        "HTTP requests by path, method and status.",
    );
    for ((path, method, status), n) in metrics.requests.lock().iter() {
        let _ = writeln!(
            out,
            "tusk_requests_total{{path=\"{path}\",method=\"{method}\",status=\"{status}\"}} {n}"
        );
    }
    family(
        &mut out,
        "tusk_request_duration_seconds",
        "histogram",
        "Time from request start to response start, by path.",
    );
    for (path, h) in metrics.durations.lock().iter() {
        for (i, b) in BUCKETS.iter().enumerate() {
            let _ = writeln!(
                out,
                "tusk_request_duration_seconds_bucket{{path=\"{path}\",le=\"{b}\"}} {}",
                h.counts[i]
            );
        }
        let _ = writeln!(
            out,
            "tusk_request_duration_seconds_bucket{{path=\"{path}\",le=\"+Inf\"}} {}",
            h.count
        );
        let _ = writeln!(
            out,
            "tusk_request_duration_seconds_sum{{path=\"{path}\"}} {}",
            h.sum
        );
        let _ = writeln!(
            out,
            "tusk_request_duration_seconds_count{{path=\"{path}\"}} {}",
            h.count
        );
    }

    let (rss, cpu) = process_stats();
    if let Some(rss) = rss {
        family(
            &mut out,
            "tusk_process_resident_memory_bytes",
            "gauge",
            "Resident set size.",
        );
        let _ = writeln!(out, "tusk_process_resident_memory_bytes {rss}");
    }
    if let Some(cpu) = cpu {
        family(
            &mut out,
            "tusk_process_cpu_seconds_total",
            "counter",
            "User plus system CPU time.",
        );
        let _ = writeln!(out, "tusk_process_cpu_seconds_total {cpu}");
    }

    family(
        &mut out,
        "tusk_model_resident_bytes",
        "gauge",
        "GPU memory held by model weights.",
    );
    let _ = writeln!(
        out,
        "tusk_model_resident_bytes {}",
        info.resident_vram_bytes
    );
    family(
        &mut out,
        "tusk_vram_budget_bytes",
        "gauge",
        "Total pre-allocated GPU memory owned by this tusk instance.",
    );
    let _ = writeln!(out, "tusk_vram_budget_bytes {}", info.vram_budget_bytes);
    family(
        &mut out,
        "tusk_prefix_pool_bytes",
        "gauge",
        "Pre-allocated GPU prefix slab capacity.",
    );
    let _ = writeln!(out, "tusk_prefix_pool_bytes {}", info.prefix_pool_bytes);
    family(
        &mut out,
        "tusk_worker_up",
        "gauge",
        "1 while the GPU worker answers; 0 means inference is unavailable.",
    );
    let _ = writeln!(out, "tusk_worker_up {}", u8::from(worker.is_some()));
    if let Some(w) = worker {
        family(
            &mut out,
            "tusk_gpu_memory_used_bytes",
            "gauge",
            "Device memory in use (all processes).",
        );
        let _ = writeln!(
            out,
            "tusk_gpu_memory_used_bytes {}",
            w.gpu_total_bytes - w.gpu_free_bytes
        );
        family(
            &mut out,
            "tusk_gpu_memory_total_bytes",
            "gauge",
            "Device memory capacity.",
        );
        let _ = writeln!(out, "tusk_gpu_memory_total_bytes {}", w.gpu_total_bytes);
        let c = w.cache;
        for (name, kind, help, v) in [
            (
                "tusk_prefix_cache_hits_total",
                "counter",
                "Prefix cache hits.",
                c.hits as f64,
            ),
            (
                "tusk_prefix_cache_misses_total",
                "counter",
                "Prefix cache misses.",
                c.misses as f64,
            ),
            (
                "tusk_prefix_cache_evictions_total",
                "counter",
                "Prefix cache evictions.",
                c.evictions as f64,
            ),
            (
                "tusk_prefix_cache_entries",
                "gauge",
                "Cached prefixes.",
                c.entries as f64,
            ),
            (
                "tusk_prefix_cache_bytes",
                "gauge",
                "GPU memory held by cached prefixes.",
                c.used_bytes as f64,
            ),
            (
                "tusk_prefix_cache_max_bytes",
                "gauge",
                "Prefix cache budget.",
                c.max_bytes as f64,
            ),
        ] {
            family(&mut out, name, kind, help);
            let _ = writeln!(out, "{name} {v}");
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_unknown_paths_collapse() {
        assert_eq!(normalize_path("/v1/systemone"), "/v1/systemone");
        assert_eq!(normalize_path("/wp-admin.php"), "*");
    }

    #[test]
    fn test_unknown_methods_collapse() {
        assert_eq!(normalize_method("GET"), "GET");
        assert_eq!(normalize_method("POST"), "POST");
        assert_eq!(normalize_method("PROPFIND"), "OTHER");
        assert_eq!(normalize_method("CUSTOM_EXT"), "OTHER");
    }

    #[test]
    fn test_histogram_buckets_are_cumulative() {
        let m = Metrics::new();
        m.observe("/health", "GET", 200, 0.003);
        m.observe("/health", "GET", 200, 0.2);
        m.observe("/health", "GET", 200, 100.0);
        let d = m.durations.lock();
        let h = &d["/health"];
        assert_eq!(h.counts[0], 1); // <= 0.005
        assert_eq!(h.counts[5], 2); // <= 0.25
        assert_eq!(h.counts[BUCKETS.len() - 1], 2); // <= 60; the 100 s request is only in +Inf
        assert_eq!(h.count, 3);
    }

    #[test]
    fn test_label_escaping() {
        assert_eq!(escape_label("a\"b\\c"), "a\\\"b\\\\c");
    }
}
