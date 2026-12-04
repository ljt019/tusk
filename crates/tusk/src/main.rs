mod cache;
mod config;
mod cuda;
mod engine;
mod gemm_tune;
mod media;
mod metrics;
mod prompt;
mod scheduler;
mod schema;
mod server;
mod verify;
mod vision;
mod weights;

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use engine::{ElephantEngine, EngineConfig, ForkMode};
use scheduler::BatchScheduler;
use schema::SystemOneRequest;
use server::{AppState, build_router};
use std::collections::HashSet;
use std::io::Read;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use tracing::info;
use weights::QuantMode;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum QuantArg {
    Fp8,
    Int8,
    Bf16,
}

impl QuantArg {
    fn to_mode(self) -> QuantMode {
        match self {
            QuantArg::Fp8 => QuantMode::Fp8,
            QuantArg::Int8 => QuantMode::Int8,
            QuantArg::Bf16 => QuantMode::Bf16,
        }
    }
}

#[derive(Debug, Args)]
struct CommonEngineArgs {
    /// Model directory or HuggingFace repo ID (e.g. baselabs/elephant-1)
    #[arg(long, env = "TUSK_MODEL", default_value = "baselabs/elephant-1")]
    model: String,

    /// CUDA device index
    #[arg(long, env = "TUSK_DEVICE", default_value_t = 0)]
    device: i32,

    /// Decoder linear quantization: int8 (W8A8 with Hadamard rotation; most accurate quantized
    /// mode), fp8 (sm_89+ only), or bf16 (unquantized; needs a ~16 GiB GPU)
    #[arg(long, value_enum, env = "TUSK_QUANT", default_value_t = QuantArg::Int8)]
    quant: QuantArg,

    /// Force embed_tokens to stay CPU-resident (saves ~1.9 GiB VRAM, automatic on <=14 GiB free)
    #[arg(long, conflicts_with = "gpu_embed")]
    cpu_embed: bool,

    /// Force embed_tokens onto GPU VRAM
    #[arg(long, conflicts_with = "cpu_embed")]
    gpu_embed: bool,

    /// Skip loading the 27-block ViT vision tower (text-only mode, saves ~0.85 GiB VRAM)
    #[arg(long)]
    no_vision: bool,

    /// Fraction of total GPU VRAM pre-allocated to this tusk instance (e.g. 0.90,
    /// or 0.45 each when co-locating two models on one GPU)
    #[arg(long, env = "TUSK_GPU_MEMORY_UTILIZATION", default_value_t = 0.90)]
    gpu_memory_utilization: f64,

    /// Maximum tokens in (prefix + single longest suffix branch)
    #[arg(long, env = "TUSK_MAX_BRANCH_TOKENS", default_value_t = 16384)]
    max_branch_tokens: usize,

    /// Max packed ragged suffix tokens per GPU micro-batch (defaults to min(8192, max_branch_tokens))
    #[arg(long, env = "TUSK_MAX_BATCH_SUFFIX_TOKENS")]
    max_batch_suffix_tokens: Option<usize>,

    /// Maximum total tokens across prefix + all suffix branches in one request
    #[arg(long, env = "TUSK_MAX_REQUEST_TOKENS", default_value_t = 65536)]
    max_request_tokens: usize,

    /// Optional cap on cached prefix retention in MiB (omit to let the cache use the entire
    /// pre-allocated prefix slab; 0 disables retention between batches)
    #[arg(long, env = "TUSK_PREFIX_CACHE_MB")]
    prefix_cache_mb: Option<usize>,

    /// Optional root directory for local media path resolution
    #[arg(long, env = "TUSK_MEDIA_ROOT")]
    media_root: Option<PathBuf>,

    /// Allow reading local image paths outside --media-root
    #[arg(long)]
    allow_local_paths: bool,

    /// Allow fetching http(s) image URLs. Only public addresses are contacted, redirects included.
    #[arg(long, env = "TUSK_ALLOW_REMOTE_MEDIA")]
    allow_remote_media: bool,

    /// Maximum encoded size of one image in bytes (URL downloads and base64 data)
    #[arg(long, env = "TUSK_MAX_IMAGE_BYTES", default_value_t = 32 * 1024 * 1024)]
    max_image_bytes: usize,

    /// calibration.json with temperatures (default: the one next to the weights, if any)
    #[arg(long, env = "TUSK_CALIBRATION")]
    calibration: Option<PathBuf>,

    /// How question branches run: one packed batch, one forward each, or measured at startup
    #[arg(long, env = "TUSK_FORK_MODE", value_enum, default_value_t = ForkModeArg::Auto)]
    fork_mode: ForkModeArg,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum ForkModeArg {
    Auto,
    Batched,
    Sequential,
}

impl From<ForkModeArg> for ForkMode {
    fn from(a: ForkModeArg) -> Self {
        match a {
            ForkModeArg::Auto => ForkMode::Auto,
            ForkModeArg::Batched => ForkMode::Batched,
            ForkModeArg::Sequential => ForkMode::Sequential,
        }
    }
}

impl CommonEngineArgs {
    fn to_engine_config(&self) -> EngineConfig {
        let cpu_embed_override = if self.cpu_embed {
            Some(true)
        } else if self.gpu_embed {
            Some(false)
        } else {
            None
        };
        let max_batch_suffix_tokens = self
            .max_batch_suffix_tokens
            .unwrap_or_else(|| 8192.min(self.max_branch_tokens))
            .max(64);
        EngineConfig {
            model_spec: self.model.clone(),
            device_id: self.device,
            quant: self.quant.to_mode(),
            cpu_embed_override,
            load_vision: !self.no_vision,
            gpu_memory_utilization: self.gpu_memory_utilization,
            max_branch_tokens: self.max_branch_tokens,
            max_batch_suffix_tokens,
            max_request_tokens: self.max_request_tokens,
            prefix_cache_mb: self.prefix_cache_mb,
            media_root: self.media_root.clone(),
            allow_local_paths: self.allow_local_paths,
            allow_remote_media: self.allow_remote_media,
            max_image_bytes: self.max_image_bytes,
            calibration_path: self.calibration.clone(),
            fork_mode: self.fork_mode.into(),
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "tusk",
    version,
    about = "Dedicated Rust + CUDA inference engine for baselabs/joey-1, elephant-1, and mammoth-1"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Serve drop-in /v1/systemone HTTP API with continuous batching & prefix caching
    Serve {
        #[command(flatten)]
        engine: CommonEngineArgs,

        /// Bind address
        #[arg(long, env = "TUSK_HOST", default_value = "0.0.0.0")]
        host: String,

        /// Bind port
        #[arg(long, env = "TUSK_PORT", default_value_t = 8000)]
        port: u16,

        /// Primary model name reported in /v1/models and responses (defaults to --model)
        #[arg(long, env = "TUSK_MODEL_NAME")]
        model_name: Option<String>,

        /// Additional accepted model aliases (repeatable)
        #[arg(long = "alias", value_delimiter = ',')]
        aliases: Vec<String>,

        /// Default cyclic option-order debiasing shifts (1 = off)
        #[arg(long, env = "TUSK_DEBIAS", default_value_t = 1)]
        debias: usize,

        /// Max concurrent requests coalesced per GPU step
        #[arg(long, env = "TUSK_MAX_BATCH_REQUESTS", default_value_t = 32)]
        max_batch_requests: usize,
    },

    /// Run a single SystemOne JSON request from a file or stdin ('-')
    Ask {
        #[command(flatten)]
        engine: CommonEngineArgs,

        /// Path to SystemOne JSON request, or '-' for stdin
        input: String,

        /// Cyclic debiasing shifts
        #[arg(long, default_value_t = 1)]
        debias: usize,

        /// Include slot logits, allowed_token_mass, and timings in output
        #[arg(long)]
        debug: bool,
    },

    /// Run built-in latency, prefix-cache, and multi-question scaling benchmarks
    Bench {
        #[command(flatten)]
        engine: CommonEngineArgs,

        /// Timed iterations per benchmark case
        #[arg(long, default_value_t = 10)]
        iters: usize,

        /// Warmup iterations per benchmark case
        #[arg(long, default_value_t = 2)]
        warmup: usize,

        /// Skip multimodal benchmark even if vision tower is loaded
        #[arg(long)]
        no_vision_bench: bool,
    },

    /// Run end-to-end correctness checks (prefix cache, batching, vision, optional PyTorch oracle)
    Verify {
        #[command(flatten)]
        engine: CommonEngineArgs,

        /// Optional JSON oracle file generated by scripts/ref_oracle.py
        #[arg(long)]
        oracle: Option<PathBuf>,

        /// Maximum allowed absolute slot logit error against oracle
        #[arg(long, default_value_t = 0.25)]
        max_logit_tol: f64,

        /// Maximum allowed absolute probability error against oracle
        #[arg(long, default_value_t = 0.03)]
        max_prob_tol: f64,
    },

    /// Time every W8A8 GEMM variant on this GPU and cache the fastest choices (about 30 s);
    /// `serve`, `ask`, `bench` and `verify` use the cached table automatically
    TuneGemm {
        /// CUDA device index
        #[arg(long, env = "TUSK_DEVICE", default_value_t = 0)]
        device: i32,

        /// Write the table here instead of the per-device cache path
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

fn init_tracing() {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .with_target(false)
        .compact()
        .init();
}

// Not `#[tokio::main]`: only `serve` needs an async runtime, and the other commands call
// `reqwest::blocking` (HTTP image URLs), which panics when run inside one.
fn main() -> Result<()> {
    init_tracing();
    let cli = Cli::parse();

    match cli.cmd {
        Command::Serve {
            engine: eargs,
            host,
            port,
            model_name,
            aliases,
            debias,
            max_batch_requests,
        } => {
            let engine = ElephantEngine::load(eargs.to_engine_config())?;
            let max_batch_suffix_tokens = engine.max_batch_suffix_tokens;
            let scheduler =
                BatchScheduler::spawn(engine, max_batch_requests.max(1), max_batch_suffix_tokens);
            let model_name = model_name.unwrap_or_else(|| eargs.model.clone());
            let mut alias_set: HashSet<String> =
                ["jev-latest"].into_iter().map(String::from).collect();
            alias_set.insert(model_name.clone());
            alias_set.insert(eargs.model.clone());
            if let Some(short) = model_name.rsplit('/').next().filter(|s| !s.is_empty()) {
                alias_set.insert(short.to_string());
                if let Some((stem, _)) = short.split_once('-')
                    && !stem.is_empty()
                {
                    alias_set.insert(stem.to_string());
                }
            }
            for a in aliases {
                let t = a.trim();
                if !t.is_empty() {
                    alias_set.insert(t.to_string());
                }
            }

            let state = AppState {
                scheduler,
                model_name,
                aliases: Arc::new(alias_set),
                default_debias: debias.max(1),
                metrics: metrics::Metrics::new(),
            };
            let app = build_router(state);
            let addr: SocketAddr = format!("{host}:{port}")
                .parse()
                .with_context(|| format!("invalid bind address {host}:{port}"))?;
            tokio::runtime::Runtime::new()?.block_on(async {
                let listener = tokio::net::TcpListener::bind(addr)
                    .await
                    .with_context(|| format!("failed to bind {addr}"))?;
                info!("tusk listening on http://{addr} (/v1/systemone, /v1/models, /health)");
                axum::serve(listener, app).await?;
                anyhow::Ok(())
            })?;
        }

        Command::Ask {
            engine: eargs,
            input,
            debias,
            debug,
        } => {
            let raw = if input == "-" {
                let mut s = String::new();
                std::io::stdin().read_to_string(&mut s)?;
                s
            } else {
                std::fs::read_to_string(&input)
                    .with_context(|| format!("failed to read {input}"))?
            };
            let req: SystemOneRequest =
                serde_json::from_str(&raw).context("failed to parse SystemOneRequest JSON")?;
            let mut engine = ElephantEngine::load(eargs.to_engine_config())?;
            let (mut resp, meta) = engine.decide(req, debias.max(1), debug)?;
            resp.model = eargs.model.clone();
            let mut val = serde_json::to_value(&resp)?;
            if let serde_json::Value::Object(ref mut m) = val {
                m.insert("qev".to_string(), meta);
            }
            println!("{}", serde_json::to_string_pretty(&val)?);
        }

        Command::Bench {
            engine: eargs,
            iters,
            warmup,
            no_vision_bench,
        } => {
            let mut engine = ElephantEngine::load(eargs.to_engine_config())?;
            verify::run_bench(&mut engine, iters.max(1), warmup, !no_vision_bench)?;
        }

        Command::Verify {
            engine: eargs,
            oracle,
            max_logit_tol,
            max_prob_tol,
        } => {
            let mut engine = ElephantEngine::load(eargs.to_engine_config())?;
            verify::run_verify(&mut engine, oracle.as_deref(), max_logit_tol, max_prob_tol)?;
        }

        Command::TuneGemm { device, out } => {
            let gpu = cuda::init_device(device)?;
            let id = gemm_tune::device_id(&gpu)?;
            info!(
                "tuning W8A8 GEMMs on {} (sm_{}, driver {})",
                id.name, id.sm, id.driver
            );
            let table = gemm_tune::tune(&gpu, &mut |line| info!("{line}"))?;
            let path = out.unwrap_or_else(|| gemm_tune::cache_path(&id));
            gemm_tune::save(&table, &path)?;
            println!("{}", path.display());
        }
    }

    Ok(())
}
