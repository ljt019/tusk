#include "common.cuh"
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <new>
#include <unordered_map>

extern "C" {
cudaError_t tusk_dequant_i32_to_bf16(
    const int32_t* acc, const float* sx, const float* sw, void* out_bf16, int M, int N, cudaStream_t stream
);
cudaError_t tusk_gemm_w8a8_fused(
    int sm, int fp8, const void* x_q, const float* sx, const void* w_q, const float* sw, void* y_bf16, int M, int N, int K,
    cudaStream_t stream
);
cudaError_t tusk_dequant_f32_to_bf16(
    const float* acc, const float* sx, const float* sw, void* out_bf16, int M, int N, cudaStream_t stream
);
}

static constexpr size_t MAX_ACC_SCRATCH_BYTES = 64ULL * 1024ULL * 1024ULL; // 64 MiB hard cap

// Collision-free plan key caching both descriptors and deterministic cuBLASLt heuristic algo!
struct PlanKey {
    int kind;   // 1 = INT8, 2 = FP8 outer_vec, 3 = FP8 scalar->fp32 fallback, 4 = BF16
    int M_eff;
    int N;
    int K;
    bool operator==(const PlanKey& o) const {
        return kind == o.kind && M_eff == o.M_eff && N == o.N && K == o.K;
    }
};

struct PlanKeyHash {
    size_t operator()(const PlanKey& k) const {
        uint64_t h = (uint64_t)k.kind * 0x9e3779b97f4a7c15ULL
                   ^ ((uint64_t)k.M_eff << 32)
                   ^ ((uint64_t)k.N << 16)
                   ^ (uint64_t)k.K;
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33;
        return static_cast<size_t>(h);
    }
};

struct CachedPlan {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool has_algo = false;

    void destroy() {
        if (c_desc) cublasLtMatrixLayoutDestroy(c_desc);
        if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
        if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
        if (desc)   cublasLtMatmulDescDestroy(desc);
        desc = nullptr;
        a_desc = b_desc = c_desc = nullptr;
        has_algo = false;
    }
};

struct ShapeKey {
    int kind;
    int N;
    int K;
    bool operator==(const ShapeKey& o) const { return kind == o.kind && N == o.N && K == o.K; }
};

struct ShapeKeyHash {
    size_t operator()(const ShapeKey& k) const {
        return std::hash<uint64_t>()(((uint64_t)k.kind << 48) ^ ((uint64_t)k.N << 24) ^ (uint64_t)k.K);
    }
};

// One cuBLASLt algorithm per FP8 GEMM shape, shared by every M (see select_shared_fp8_algo).
struct SharedAlgo {
    cublasLtMatmulAlgo_t algo{};
    bool ok = false;
    bool fast_accum = false;
};

struct TuskCublasCtx {
    int device_id = 0;
    cublasLtHandle_t lt = nullptr;
    cublasHandle_t blas = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cudaStream_t last_blas_stream = nullptr;
    void* workspace = nullptr;
    size_t workspace_bytes = 32 * 1024 * 1024;
    void* acc_scratch = nullptr;     // pre-capped at 64 MiB
    size_t acc_bytes = 0;
    void* pad_x_scratch = nullptr;   // only used when caller passes unpadded M_cap < M_eff
    size_t pad_x_bytes = 0;
    void* pad_y_scratch = nullptr;
    size_t pad_y_bytes = 0;
    float* pad_sx_scratch = nullptr;
    size_t pad_sx_elems = 0;
    float* d_one_f32 = nullptr;
    int fp8_outer_vec_ok = 0;
    int force_cublaslt = 0;  // benchmarks: bypass the fused kernel (also TUSK_GEMM_BACKEND=cublaslt)
    int sm_major = 0;
    int sm_minor = 0;
    std::unordered_map<PlanKey, CachedPlan, PlanKeyHash> plans;
    std::unordered_map<ShapeKey, SharedAlgo, ShapeKeyHash> shared_algos;
};

static bool ensure_buf(void** ptr, size_t* cap, size_t needed) {
    if (needed <= *cap) return true;
    if (*ptr) {
        if (cudaFree(*ptr) != cudaSuccess) return false;
    }
    *ptr = nullptr;
    *cap = 0;
    if (cudaMalloc(ptr, needed) != cudaSuccess) return false;
    *cap = needed;
    return true;
}

static bool select_deterministic_heuristic(
    TuskCublasCtx* ctx,
    cublasLtMatmulDesc_t desc,
    cublasLtMatrixLayout_t a_desc,
    cublasLtMatrixLayout_t b_desc,
    cublasLtMatrixLayout_t c_desc,
    cublasLtMatmulAlgo_t* out_algo
) {
    constexpr int MAX_CANDS = 8;
    cublasLtMatmulHeuristicResult_t cands[MAX_CANDS];
    int returned = 0;
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
        ctx->lt, desc, a_desc, b_desc, c_desc, c_desc, ctx->pref, MAX_CANDS, cands, &returned
    );
    if (st != CUBLAS_STATUS_SUCCESS || returned <= 0) return false;

    for (int i = 0; i < returned; ++i) {
        if (cands[i].state != CUBLAS_STATUS_SUCCESS) continue;
        // Reject any algorithm configured with non-deterministic INPLACE (atomic) Split-K
        uint32_t red_scheme = CUBLASLT_REDUCTION_SCHEME_NONE;
        size_t sz = 0;
        cublasStatus_t cst = cublasLtMatmulAlgoConfigGetAttribute(
            &cands[i].algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
            &red_scheme, sizeof(red_scheme), &sz
        );
        if (cst == CUBLAS_STATUS_SUCCESS && red_scheme == CUBLASLT_REDUCTION_SCHEME_INPLACE) {
            continue;
        }
        *out_algo = cands[i].algo;
        return true;
    }
    return false;
}

// Creates the matmul descriptor and A/B/C layouts for one (kind, M_eff, N, K); no algorithm yet.
static bool build_plan_descs(TuskCublasCtx* ctx, int kind, int M_eff, int N, int K, CachedPlan& plan) {
    cublasOperation_t op_t = CUBLAS_OP_T;
    cublasOperation_t op_n = CUBLAS_OP_N;
    cublasStatus_t st = CUBLAS_STATUS_SUCCESS;

    if (kind == 1) {
        // INT8: CUDA_R_8I x CUDA_R_8I -> CUDA_R_32I
        st = cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32I, CUDA_R_32I);
        if (st != CUBLAS_STATUS_SUCCESS) goto fail;
        if (cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)) != CUBLAS_STATUS_SUCCESS) goto fail;
        if (cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)) != CUBLAS_STATUS_SUCCESS) goto fail;
        if (cublasLtMatrixLayoutCreate(&plan.a_desc, CUDA_R_8I,  K, N, K) != CUBLAS_STATUS_SUCCESS) goto fail;
        if (cublasLtMatrixLayoutCreate(&plan.b_desc, CUDA_R_8I,  K, M_eff, K) != CUBLAS_STATUS_SUCCESS) goto fail;
        if (cublasLtMatrixLayoutCreate(&plan.c_desc, CUDA_R_32I, N, M_eff, N) != CUBLAS_STATUS_SUCCESS) goto fail;
    } else if (kind == 2) {
#if defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
        // FP8 outer-vector scaled -> BF16
        st = cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        if (st != CUBLAS_STATUS_SUCCESS) goto fail;
        if (cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)) != CUBLAS_STATUS_SUCCESS) goto fail;
        if (cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)) != CUBLAS_STATUS_SUCCESS) goto fail;
        cublasLtMatmulMatrixScale_t mode = CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
        if (cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode)) != CUBLAS_STATUS_SUCCESS) goto fail;
        if (cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode)) != CUBLAS_STATUS_SUCCESS) goto fail;
        // Bind dummy 16B-aligned scale pointers during heuristic lookup (updated per call before Matmul)
        const void* dummy_ptr = ctx->workspace;
        if (cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy_ptr, sizeof(dummy_ptr)) != CUBLAS_STATUS_SUCCESS) goto fail;
        if (cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy_ptr, sizeof(dummy_ptr)) != CUBLAS_STATUS_SUCCESS) goto fail;
        if (cublasLtMatrixLayoutCreate(&plan.a_desc, CUDA_R_8F_E4M3, K, N, K) != CUBLAS_STATUS_SUCCESS) goto fail;
        if (cublasLtMatrixLayoutCreate(&plan.b_desc, CUDA_R_8F_E4M3, K, M_eff, K) != CUBLAS_STATUS_SUCCESS) goto fail;
        if (cublasLtMatrixLayoutCreate(&plan.c_desc, CUDA_R_16BF,    N, M_eff, N) != CUBLAS_STATUS_SUCCESS) goto fail;
#else
        goto fail;
#endif
    } else if (kind == 4) {
        // BF16 x BF16 -> BF16, fp32 accumulation
        st = cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        if (st != CUBLAS_STATUS_SUCCESS) goto fail;
        if (cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)) != CUBLAS_STATUS_SUCCESS) goto fail;
        if (cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)) != CUBLAS_STATUS_SUCCESS) goto fail;
        if (cublasLtMatrixLayoutCreate(&plan.a_desc, CUDA_R_16BF, K, N, K) != CUBLAS_STATUS_SUCCESS) goto fail;
        if (cublasLtMatrixLayoutCreate(&plan.b_desc, CUDA_R_16BF, K, M_eff, K) != CUBLAS_STATUS_SUCCESS) goto fail;
        if (cublasLtMatrixLayoutCreate(&plan.c_desc, CUDA_R_16BF, N, M_eff, N) != CUBLAS_STATUS_SUCCESS) goto fail;
    } else {
        // FP8 scalar-1.0 -> FP32 fallback (compiles on CUDA 12.0+ through 13.x; SCALAR_32F is default)
        st = cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        if (st != CUBLAS_STATUS_SUCCESS) goto fail;
        if (cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)) != CUBLAS_STATUS_SUCCESS) goto fail;
        if (cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)) != CUBLAS_STATUS_SUCCESS) goto fail;
#if defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
        cublasLtMatmulMatrixScale_t mode = CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
        if (cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode)) != CUBLAS_STATUS_SUCCESS) goto fail;
        if (cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode)) != CUBLAS_STATUS_SUCCESS) goto fail;
#endif
        if (cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &ctx->d_one_f32, sizeof(ctx->d_one_f32)) != CUBLAS_STATUS_SUCCESS) goto fail;
        if (cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &ctx->d_one_f32, sizeof(ctx->d_one_f32)) != CUBLAS_STATUS_SUCCESS) goto fail;
        if (cublasLtMatrixLayoutCreate(&plan.a_desc, CUDA_R_8F_E4M3, K, N, K) != CUBLAS_STATUS_SUCCESS) goto fail;
        if (cublasLtMatrixLayoutCreate(&plan.b_desc, CUDA_R_8F_E4M3, K, M_eff, K) != CUBLAS_STATUS_SUCCESS) goto fail;
        if (cublasLtMatrixLayoutCreate(&plan.c_desc, CUDA_R_32F,     N, M_eff, N) != CUBLAS_STATUS_SUCCESS) goto fail;
    }

    return true;

fail:
    plan.destroy();
    return false;
}

static bool gemm_debug() {
    static const int on = [] {
        const char* v = std::getenv("TUSK_GEMM_DEBUG");
        return (v && *v && *v != '0') ? 1 : 0;
    }();
    return on != 0;
}

static void log_algo(const char* what, int kind, int M_eff, int N, int K, const cublasLtMatmulAlgo_t& algo,
                     bool fast_accum) {
    if (!gemm_debug()) return;
    int id = -1, tile = -1, splitk = -1;
    uint32_t red = 0;
    size_t sz = 0;
    cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_ID, &id, sizeof(id), &sz);
    cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz);
    cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz);
    cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red), &sz);
    std::fprintf(stderr, "[tusk gemm] %s kind=%d M_eff=%d N=%d K=%d algo_id=%d tile=%d splitk=%d reduction=%u fast_accum=%d\n",
                 what, kind, M_eff, N, K, id, tile, splitk, red, fast_accum ? 1 : 0);
}

// Rows per call on the FP8 scalar->fp32 path: its fp32 accumulator is capped at MAX_ACC_SCRATCH_BYTES.
static int fp8_scalar_max_rows(int N) {
    int max_rows = static_cast<int>(MAX_ACC_SCRATCH_BYTES / (static_cast<size_t>(N) * sizeof(float)));
    max_rows = (max_rows / 16) * 16;
    return max_rows < 16 ? 16 : max_rows;
}

// Largest M a plan of this kind and N is ever built for; the shared algorithm is chosen there so every smaller
// M is within what was validated (an algorithm picked at a small M can need more workspace than we have at a
// large one). The FP8 outer-vector and BF16 paths are not chunked: they see up to a full prefill (16,384
// tokens by default).
static int shared_algo_reference_m(int kind, int N) {
    return kind == 3 ? fp8_scalar_max_rows(N) : 16384;
}

// Picks the algorithm for an FP8 or BF16 plan. Batch invariance: one cuBLASLt algorithm per (kind, N, K),
// chosen at a fixed reference M and reused for every M. Per-M heuristics pick different kernels (tile shape, split-K) for
// different batch sizes, which changes each output element's summation order, so a token's result would
// depend on what else was batched with it. FP8's coarse rounding then amplifies those last-bit differences.
static bool select_shared_algo(TuskCublasCtx* ctx, int kind, int M_eff, int N, int K, CachedPlan& plan) {
    const int M_REF = shared_algo_reference_m(kind, N);
    ShapeKey skey{kind, N, K};
    auto it = ctx->shared_algos.find(skey);
    if (it == ctx->shared_algos.end()) {
        SharedAlgo shared;
        CachedPlan ref;
        if (build_plan_descs(ctx, kind, M_REF, N, K, ref)) {
            shared.ok = select_deterministic_heuristic(ctx, ref.desc, ref.a_desc, ref.b_desc, ref.c_desc,
                                                       &shared.algo);
            // Some cuBLASLt/driver versions for sm_89/sm_120 FP8 only offer FAST_ACCUM=1 algorithms
            if (!shared.ok && (kind == 2 || kind == 3)) {
                int8_t fast_accum = 1;
                if (cublasLtMatmulDescSetAttribute(ref.desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum,
                                                   sizeof(fast_accum)) == CUBLAS_STATUS_SUCCESS) {
                    shared.ok = select_deterministic_heuristic(ctx, ref.desc, ref.a_desc, ref.b_desc, ref.c_desc,
                                                               &shared.algo);
                    shared.fast_accum = shared.ok;
                }
            }
            ref.destroy();
        }
        if (shared.ok) log_algo("shared", kind, M_REF, N, K, shared.algo, shared.fast_accum);
        it = ctx->shared_algos.emplace(skey, shared).first;
    }
    const SharedAlgo& shared = it->second;
    if (!shared.ok) return false;

    if (shared.fast_accum) {
        int8_t fast_accum = 1;
        if (cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum,
                                           sizeof(fast_accum)) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
    }
    cublasLtMatmulHeuristicResult_t check{};
    cublasStatus_t st = cublasLtMatmulAlgoCheck(ctx->lt, plan.desc, plan.a_desc, plan.b_desc, plan.c_desc,
                                                plan.c_desc, &shared.algo, &check);
    if (st == CUBLAS_STATUS_SUCCESS && check.workspaceSize <= ctx->workspace_bytes) {
        plan.algo = shared.algo;
        return true;
    }
    // The shared algorithm cannot run this M: fall back to a per-M choice. Correct, but this shape is no
    // longer batch-invariant, so say so.
    std::fprintf(stderr,
                 "[tusk gemm] warning: shared algorithm (kind %d) rejected for M_eff=%d N=%d K=%d (status %d); "
                 "using a per-M algorithm, results for this shape may vary with batch size\n",
                 kind, M_eff, N, K, static_cast<int>(st));
    bool ok = select_deterministic_heuristic(ctx, plan.desc, plan.a_desc, plan.b_desc, plan.c_desc, &plan.algo);
    if (ok) log_algo("per-M fallback", kind, M_eff, N, K, plan.algo, shared.fast_accum);
    return ok;
}

static CachedPlan* get_or_build_plan(TuskCublasCtx* ctx, int kind, int M_eff, int N, int K) {
    PlanKey key{kind, M_eff, N, K};
    auto it = ctx->plans.find(key);
    if (it != ctx->plans.end()) {
        return &it->second;
    }

    CachedPlan plan;
    if (!build_plan_descs(ctx, kind, M_eff, N, K, plan)) {
        return nullptr;
    }
    if (kind == 2 || kind == 3 || kind == 4) {
        plan.has_algo = select_shared_algo(ctx, kind, M_eff, N, K, plan);
    } else {
        // INT8 accumulates exactly in int32, so any algorithm gives identical results for every M.
        plan.has_algo = select_deterministic_heuristic(
            ctx, plan.desc, plan.a_desc, plan.b_desc, plan.c_desc, &plan.algo
        );
    }
    auto [inserted, _] = ctx->plans.emplace(key, plan);
    return &inserted->second;
}

// Probe whether cuBLASLt supports OUTER_VEC_32F rowwise FP8 scaling on this GPU/driver
static int probe_fp8_outer_vec(TuskCublasCtx* ctx) {
    if (ctx->sm_major < 8 || (ctx->sm_major == 8 && ctx->sm_minor < 9)) {
        return 0;
    }
#if defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
    CachedPlan* p = get_or_build_plan(ctx, 2, 16, 4096, 4096);
    return (p && p->has_algo) ? 1 : 0;
#else
    return 0;
#endif
}

static int gemm_int8_chunk(
    TuskCublasCtx* ctx,
    const void* x_i8,
    const float* sx,
    const void* w_i8,
    const float* sw,
    void* y_bf16,
    int M, int M_cap, int N, int K,
    cudaStream_t stream
) {
    int M_eff = (M + 3) & ~3;
    const void* x_use = x_i8;
    // Zero-copy fast path when caller pre-padded & zeroed rows [M..M_eff) (M_cap >= M_eff)!
    if (M_eff != M && M_cap < M_eff) {
        size_t need_x = (size_t)M_eff * (size_t)K;
        if (!ensure_buf(&ctx->pad_x_scratch, &ctx->pad_x_bytes, need_x)) return -1;
        if (cudaMemcpyAsync(ctx->pad_x_scratch, x_i8, (size_t)M * (size_t)K,
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess) return -4;
        if (cudaMemsetAsync(static_cast<char*>(ctx->pad_x_scratch) + (size_t)M * (size_t)K, 0,
                            (size_t)(M_eff - M) * (size_t)K, stream) != cudaSuccess) return -4;
        x_use = ctx->pad_x_scratch;
    }

    size_t acc_needed = (size_t)M_eff * (size_t)N * sizeof(int32_t);
    if (!ensure_buf(&ctx->acc_scratch, &ctx->acc_bytes, acc_needed)) return -1;

    CachedPlan* plan = get_or_build_plan(ctx, 1, M_eff, N, K);
    int32_t alpha = 1, beta = 0;
    cublasStatus_t st;
    if (plan && plan->has_algo) {
        st = cublasLtMatmul(
            ctx->lt, plan->desc,
            &alpha,
            w_i8, plan->a_desc,
            x_use, plan->b_desc,
            &beta,
            ctx->acc_scratch, plan->c_desc,
            ctx->acc_scratch, plan->c_desc,
            &plan->algo,
            ctx->workspace, ctx->workspace_bytes,
            stream
        );
    } else {
        if (ctx->last_blas_stream != stream) {
            st = cublasSetStream(ctx->blas, stream);
            if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(st);
            ctx->last_blas_stream = stream;
        }
        st = cublasGemmEx(
            ctx->blas,
            CUBLAS_OP_T, CUBLAS_OP_N,
            N, M_eff, K,
            &alpha,
            w_i8, CUDA_R_8I, K,
            x_use, CUDA_R_8I, K,
            &beta,
            ctx->acc_scratch, CUDA_R_32I, N,
            CUBLAS_COMPUTE_32I,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
    }
    if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(st);

    cudaError_t ce = tusk_dequant_i32_to_bf16(
        reinterpret_cast<const int32_t*>(ctx->acc_scratch), sx, sw, y_bf16, M, N, stream
    );
    return (ce == cudaSuccess) ? 0 : -2;
}

static int gemm_fp8_scalar_chunk(
    TuskCublasCtx* ctx,
    const void* x_fp8,
    const float* sx,
    const void* w_fp8,
    const float* sw,
    void* y_bf16,
    int M, int M_cap, int N, int K,
    cudaStream_t stream
) {
    int M_eff = (M + 15) & ~15;
    const void* x_use = x_fp8;
    if (M_eff != M && M_cap < M_eff) {
        size_t need_x = (size_t)M_eff * (size_t)K;
        if (!ensure_buf(&ctx->pad_x_scratch, &ctx->pad_x_bytes, need_x)) return -1;
        if (cudaMemcpyAsync(ctx->pad_x_scratch, x_fp8, (size_t)M * (size_t)K,
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess) return -4;
        if (cudaMemsetAsync(static_cast<char*>(ctx->pad_x_scratch) + (size_t)M * (size_t)K, 0,
                            (size_t)(M_eff - M) * (size_t)K, stream) != cudaSuccess) return -4;
        x_use = ctx->pad_x_scratch;
    }

    size_t acc_needed = (size_t)M_eff * (size_t)N * sizeof(float);
    if (!ensure_buf(&ctx->acc_scratch, &ctx->acc_bytes, acc_needed)) return -1;

    CachedPlan* plan = get_or_build_plan(ctx, 3, M_eff, N, K);
    if (!plan || !plan->has_algo) return -3;

    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasLtMatmul(
        ctx->lt, plan->desc,
        &alpha,
        w_fp8, plan->a_desc,
        x_use, plan->b_desc,
        &beta,
        ctx->acc_scratch, plan->c_desc,
        ctx->acc_scratch, plan->c_desc,
        &plan->algo,
        ctx->workspace, ctx->workspace_bytes,
        stream
    );
    if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(st);

    // Note: scalar fallback consumes original `sx` directly (zero pad_sx copies!)
    cudaError_t ce = tusk_dequant_f32_to_bf16(
        reinterpret_cast<const float*>(ctx->acc_scratch), sx, sw, y_bf16, M, N, stream
    );
    return (ce == cudaSuccess) ? 0 : -2;
}

extern "C" {

TuskCublasCtx* tusk_cublas_create(int device_id) {
    if (cudaSetDevice(device_id) != cudaSuccess) return nullptr;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) return nullptr;

    TuskCublasCtx* ctx = new (std::nothrow) TuskCublasCtx();
    if (!ctx) return nullptr;
    ctx->device_id = device_id;
    ctx->sm_major = prop.major;
    ctx->sm_minor = prop.minor;

    if (cublasLtCreate(&ctx->lt) != CUBLAS_STATUS_SUCCESS) goto fail;
    if (cublasCreate(&ctx->blas) != CUBLAS_STATUS_SUCCESS) goto fail;
    if (cublasLtMatmulPreferenceCreate(&ctx->pref) != CUBLAS_STATUS_SUCCESS) goto fail;
    if (cublasLtMatmulPreferenceSetAttribute(
            ctx->pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            &ctx->workspace_bytes, sizeof(ctx->workspace_bytes)
        ) != CUBLAS_STATUS_SUCCESS) goto fail;

    // Ban in-place Split-K (`atomicAdd` in FP32) for strict cross-restart determinism!
    {
        uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE | CUBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE;
        if (cublasLtMatmulPreferenceSetAttribute(
                ctx->pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                &red_mask, sizeof(red_mask)
            ) != CUBLAS_STATUS_SUCCESS) goto fail;
    }

    if (cudaMalloc(&ctx->workspace, ctx->workspace_bytes) != cudaSuccess) goto fail;
    if (cudaMalloc(&ctx->d_one_f32, sizeof(float)) != cudaSuccess) goto fail;
    {
        float one = 1.0f;
        if (cudaMemcpy(ctx->d_one_f32, &one, sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) goto fail;
    }

    ctx->fp8_outer_vec_ok = probe_fp8_outer_vec(ctx);
    return ctx;

fail:
    if (ctx->d_one_f32) cudaFree(ctx->d_one_f32);
    if (ctx->workspace) cudaFree(ctx->workspace);
    if (ctx->pref) cublasLtMatmulPreferenceDestroy(ctx->pref);
    if (ctx->blas) cublasDestroy(ctx->blas);
    if (ctx->lt) cublasLtDestroy(ctx->lt);
    delete ctx;
    return nullptr;
}

void tusk_cublas_destroy(TuskCublasCtx* ctx) {
    if (!ctx) return;
    for (auto& kv : ctx->plans) {
        kv.second.destroy();
    }
    ctx->plans.clear();
    if (ctx->d_one_f32) cudaFree(ctx->d_one_f32);
    if (ctx->pad_sx_scratch) cudaFree(ctx->pad_sx_scratch);
    if (ctx->pad_y_scratch) cudaFree(ctx->pad_y_scratch);
    if (ctx->pad_x_scratch) cudaFree(ctx->pad_x_scratch);
    if (ctx->acc_scratch) cudaFree(ctx->acc_scratch);
    if (ctx->workspace) cudaFree(ctx->workspace);
    if (ctx->pref) cublasLtMatmulPreferenceDestroy(ctx->pref);
    if (ctx->blas) cublasDestroy(ctx->blas);
    if (ctx->lt) cublasLtDestroy(ctx->lt);
    delete ctx;
}

int tusk_cublas_fp8_outer_vec_supported(const TuskCublasCtx* ctx) {
    return ctx ? ctx->fp8_outer_vec_ok : 0;
}

// Identity of a device for keying per-device tuning: name (NUL-terminated, truncated to `len`) and
// the driver's CUDA version (e.g. 12090).
cudaError_t tusk_device_identity(int device, char* name, int len, int* driver_version) {
    cudaDeviceProp prop;
    cudaError_t e = cudaGetDeviceProperties(&prop, device);
    if (e != cudaSuccess) return e;
    std::strncpy(name, prop.name, static_cast<size_t>(len) - 1);
    name[len - 1] = '\0';
    return cudaDriverGetVersion(driver_version);
}

void tusk_cublas_set_force_cublaslt(TuskCublasCtx* ctx, int force) {
    if (ctx) ctx->force_cublaslt = force;
}

// Row-major BF16 GEMM: Y[M, N] = X[M, K] @ W[N, K]^T (FP32 compute)
int tusk_gemm_bf16(
    TuskCublasCtx* ctx,
    const void* x_bf16,
    const void* w_bf16,
    void* y_bf16,
    int M, int N, int K,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    float alpha = 1.0f, beta = 0.0f;
    // cuBLASLt with one shared algorithm per (N, K), so results do not depend on M (batch composition).
    CachedPlan* plan = get_or_build_plan(ctx, 4, M, N, K);
    if (plan && plan->has_algo) {
        cublasStatus_t lst = cublasLtMatmul(
            ctx->lt, plan->desc,
            &alpha,
            w_bf16, plan->a_desc,
            x_bf16, plan->b_desc,
            &beta,
            y_bf16, plan->c_desc,
            y_bf16, plan->c_desc,
            &plan->algo,
            ctx->workspace, ctx->workspace_bytes,
            stream
        );
        return (lst == CUBLAS_STATUS_SUCCESS) ? 0 : static_cast<int>(lst);
    }
    // No cuBLASLt algorithm for this shape: plain cuBLAS (correct, but not batch-invariant).
    if (ctx->last_blas_stream != stream) {
        cublasStatus_t sst = cublasSetStream(ctx->blas, stream);
        if (sst != CUBLAS_STATUS_SUCCESS) return static_cast<int>(sst);
        ctx->last_blas_stream = stream;
    }
    cublasStatus_t st = cublasGemmEx(
        ctx->blas,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        w_bf16, CUDA_R_16BF, K,
        x_bf16, CUDA_R_16BF, K,
        &beta,
        y_bf16, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : static_cast<int>(st);
}

// tusk's own W8A8 GEMM (gemm_w8a8.cu) fuses the dequantization into its epilogue; cuBLASLt plus a
// separate rescale pass stays as the fallback for other shapes, and can be forced with
// TUSK_GEMM_BACKEND=cublaslt (A/B benchmarks). Returns true when the fused kernel handled the call.
static bool try_fused_w8a8(TuskCublasCtx* ctx, bool fp8, const void* x, const float* sx, const void* w,
                           const float* sw, void* y, int M, int N, int K, cudaStream_t stream, int* rc) {
    static const bool forced_cublaslt = [] {
        const char* v = std::getenv("TUSK_GEMM_BACKEND");
        return v && std::strcmp(v, "cublaslt") == 0;
    }();
    if (forced_cublaslt || ctx->force_cublaslt) return false;
    if (fp8 && ctx->sm_major * 10 + ctx->sm_minor < 89) return false;
    cudaError_t e =
        tusk_gemm_w8a8_fused(ctx->sm_major * 10 + ctx->sm_minor, fp8 ? 1 : 0, x, sx, w, sw, y, M, N, K, stream);
    if (e == cudaErrorNotSupported) {
        cudaGetLastError();  // clear; fall back to cuBLASLt
        return false;
    }
    *rc = (e == cudaSuccess) ? 0 : -6;
    return true;
}

// Row-major W8A8 INT8 GEMM with 64 MiB capped M-chunking, cached plans, & zero-copy M_cap fast path
int tusk_gemm_int8_w8a8(
    TuskCublasCtx* ctx,
    const void* x_i8,
    const float* sx,
    const void* w_i8,
    const float* sw,
    void* y_bf16,
    int M, int M_cap, int N, int K,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    int fused_rc = 0;
    if (try_fused_w8a8(ctx, false, x_i8, sx, w_i8, sw, y_bf16, M, N, K, stream, &fused_rc)) return fused_rc;
    if (M_cap < M) M_cap = M;
    int max_rows = static_cast<int>(MAX_ACC_SCRATCH_BYTES / (static_cast<size_t>(N) * sizeof(int32_t)));
    max_rows = (max_rows / 16) * 16;
    if (max_rows < 16) max_rows = 16;

    for (int m0 = 0; m0 < M; m0 += max_rows) {
        int mc = (M - m0 < max_rows) ? (M - m0) : max_rows;
        int mc_cap = M_cap - m0;
        const char* xc = static_cast<const char*>(x_i8) + static_cast<size_t>(m0) * K;
        const float* sxc = sx + m0;
        __nv_bfloat16* yc = reinterpret_cast<__nv_bfloat16*>(y_bf16) + static_cast<size_t>(m0) * N;
        int rc = gemm_int8_chunk(ctx, xc, sxc, w_i8, sw, yc, mc, mc_cap, N, K, stream);
        if (rc != 0) return rc;
    }
    return 0;
}

// Row-major W8A8 FP8 GEMM with zero-copy M_cap fast path, cached plans, & hard 64 MiB fallback cap
int tusk_gemm_fp8_w8a8(
    TuskCublasCtx* ctx,
    const void* x_fp8,
    const float* sx,
    const void* w_fp8,
    const float* sw,
    void* y_bf16,
    int M, int M_cap, int N, int K,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    int fused_rc = 0;
    if (try_fused_w8a8(ctx, true, x_fp8, sx, w_fp8, sw, y_bf16, M, N, K, stream, &fused_rc)) return fused_rc;
    if (M_cap < M) M_cap = M;

#if defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
    if (ctx->fp8_outer_vec_ok) {
        int M_eff = (M + 15) & ~15;
        CachedPlan* plan = get_or_build_plan(ctx, 2, M_eff, N, K);
        if (plan && plan->has_algo) {
            const void* x_use = x_fp8;
            const float* sx_use = sx;
            void* y_use = y_bf16;
            bool need_copyback = false;

            if (M_eff != M && M_cap < M_eff) {
                size_t need_x = (size_t)M_eff * (size_t)K;
                if (!ensure_buf(&ctx->pad_x_scratch, &ctx->pad_x_bytes, need_x)) return -1;
                if (cudaMemcpyAsync(ctx->pad_x_scratch, x_fp8, (size_t)M * (size_t)K,
                                    cudaMemcpyDeviceToDevice, stream) != cudaSuccess) return -4;
                if (cudaMemsetAsync(static_cast<char*>(ctx->pad_x_scratch) + (size_t)M * (size_t)K, 0,
                                    (size_t)(M_eff - M) * (size_t)K, stream) != cudaSuccess) return -4;
                x_use = ctx->pad_x_scratch;

                if ((size_t)M_eff > ctx->pad_sx_elems) {
                    if (ctx->pad_sx_scratch && cudaFree(ctx->pad_sx_scratch) != cudaSuccess) return -1;
                    ctx->pad_sx_scratch = nullptr;
                    ctx->pad_sx_elems = 0;
                    if (cudaMalloc(&ctx->pad_sx_scratch, (size_t)M_eff * sizeof(float)) != cudaSuccess) return -1;
                    ctx->pad_sx_elems = (size_t)M_eff;
                }
                if (cudaMemcpyAsync(ctx->pad_sx_scratch, sx, (size_t)M * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream) != cudaSuccess) return -4;
                if (cudaMemsetAsync(ctx->pad_sx_scratch + M, 0,
                                    (size_t)(M_eff - M) * sizeof(float), stream) != cudaSuccess) return -4;
                sx_use = ctx->pad_sx_scratch;

                size_t need_y = (size_t)M_eff * (size_t)N * sizeof(__nv_bfloat16);
                if (!ensure_buf(&ctx->pad_y_scratch, &ctx->pad_y_bytes, need_y)) return -1;
                y_use = ctx->pad_y_scratch;
                need_copyback = true;
            }

            if (cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                               &sw, sizeof(sw)) != CUBLAS_STATUS_SUCCESS) return -5;
            if (cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                               &sx_use, sizeof(sx_use)) != CUBLAS_STATUS_SUCCESS) return -5;

            float alpha = 1.0f, beta = 0.0f;
            cublasStatus_t st = cublasLtMatmul(
                ctx->lt, plan->desc,
                &alpha,
                w_fp8, plan->a_desc,
                x_use, plan->b_desc,
                &beta,
                y_use, plan->c_desc,
                y_use, plan->c_desc,
                &plan->algo,
                ctx->workspace, ctx->workspace_bytes,
                stream
            );
            if (st == CUBLAS_STATUS_SUCCESS) {
                if (need_copyback) {
                    if (cudaMemcpyAsync(y_bf16, y_use, (size_t)M * (size_t)N * sizeof(__nv_bfloat16),
                                        cudaMemcpyDeviceToDevice, stream) != cudaSuccess) return -4;
                }
                return 0;
            }
            if (st == CUBLAS_STATUS_NOT_SUPPORTED || st == CUBLAS_STATUS_ARCH_MISMATCH) {
                // Gracefully demote this shape to the scalar-1.0 -> FP32 + dequant fallback
                plan->has_algo = false;
            } else {
                return static_cast<int>(st);
            }
        }
    }
#endif

    // Scalar-1.0 -> FP32 fallback path (always enforces 64 MiB MAX_ACC_SCRATCH_BYTES cap!)
    int max_rows = fp8_scalar_max_rows(N);

    for (int m0 = 0; m0 < M; m0 += max_rows) {
        int mc = (M - m0 < max_rows) ? (M - m0) : max_rows;
        int mc_cap = M_cap - m0;
        const char* xc = static_cast<const char*>(x_fp8) + static_cast<size_t>(m0) * K;
        const float* sxc = sx + m0;
        __nv_bfloat16* yc = reinterpret_cast<__nv_bfloat16*>(y_bf16) + static_cast<size_t>(m0) * N;
        int rc = gemm_fp8_scalar_chunk(ctx, xc, sxc, w_fp8, sw, yc, mc, mc_cap, N, K, stream);
        if (rc != 0) return rc;
    }
    return 0;
}

} // extern "C"
