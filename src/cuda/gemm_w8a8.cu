#include "common.cuh"

// W8A8 GEMM with the dequantization fused into the epilogue:
//   y[m, n] = bf16(float(sum_k x_q[m, k] * w_q[n, k]) * sx[m] * sw[n])
// x_q [M, K] and w_q [N, K] are both K-contiguous 8-bit (INT8, or FP8 e4m3 on sm_89+), which is
// exactly mma.sync's "row.col" operand layout, so tiles load with ldmatrix and no transposes.
//
// - mma.sync m16n8k32 (s8 x s8 -> s32, or e4m3 x e4m3 -> f32), Ampere-style: multi-stage cp.async
//   pipeline over 64-byte K steps, XOR-swizzled shared memory so ldmatrix is bank-conflict free.
// - Tile shapes are template parameters (CTA BM x BN, warp WM x WN); `kConfigs` lists the variants
//   and `choose_config` picks one per call.
// - Every output element is accumulated by one thread over K in the same fixed order (32-wide
//   mma steps, ascending) whatever the tile shape or M, so every configuration produces
//   bit-identical results and none depends on the batch. For INT8 the int32 sum is exact and the
//   epilogue matches the separate rescale pass bit for bit.
// - FP8: the tensor cores accumulate e4m3 products with reduced internal precision, so each 64-wide
//   K step accumulates into a zeroed partial that is then added to an fp32 master accumulator with
//   ordinary float adds (as cuBLASLt does without FAST_ACCUM, and DeepSeek-V3 describes). The
//   interval is fixed, so the accumulation order is still independent of tile shape and M.
// - No scratch accumulator, no second pass. Shapes with N % BN or K % 64 != 0 keep cuBLASLt.

namespace {

constexpr int BK = 64;  // FP8 promotion interval (bytes = elements of K); also the narrow stage width

__device__ __forceinline__ void cp_async16(uint32_t smem, const void* gmem, bool valid) {
    int src_bytes = valid ? 16 : 0;  // 0 => zero-fill (rows past M)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem), "l"(gmem), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

// Shared-memory byte offset of (row, 16-byte chunk) in a [rows, BKS-byte] stage: chunks are
// XOR-swizzled by row so the 8 rows an ldmatrix reads land in 8 distinct bank groups (128-byte
// windows: 64-byte rows pair up, 128-byte rows fill one each).
template <int BKS>
__device__ __forceinline__ uint32_t swz(int row, int chunk) {
    if constexpr (BKS == 64) {
        return row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4);
    } else {
        static_assert(BKS == 128, "stage width must be 64 or 128 bytes");
        return row * 128 + ((chunk ^ (row & 7)) << 4);
    }
}

__device__ __forceinline__ void mma(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    __trap();  // FP8 tensor cores need sm_89+; the launcher never selects this on older GPUs
#endif
}

template <bool FP8>
struct Acc {
    using T = int;
};
template <>
struct Acc<true> {
    using T = float;
};

template <bool FP8, int BM, int BN, int WM, int WN, int STAGES, int BKS>
__global__ void __launch_bounds__((BM / WM) * (BN / WN) * 32, 1) gemm_w8a8_fused_kernel(
    const int8_t* __restrict__ x,
    const float* __restrict__ sx,
    const int8_t* __restrict__ w,
    const float* __restrict__ sw,
    __nv_bfloat16* __restrict__ y,
    int M,
    int N,
    int K
) {
    constexpr int WARPS_N = BN / WN;
    constexpr int THREADS = (BM / WM) * WARPS_N * 32;
    constexpr int MI = WM / 16;  // m16 tiles per warp
    constexpr int NI = WN / 8;   // n8 tiles per warp
    static_assert(NI % 2 == 0, "B fragments load two n8 tiles per ldmatrix.x4");
    constexpr int A_STAGE = BM * BKS;
    constexpr int B_STAGE = BN * BKS;
    constexpr int CHUNKS = BKS / 16;  // 16-byte chunks per row per stage
    using AccT = typename Acc<FP8>::T;

    extern __shared__ __align__(128) uint8_t smem[];
    const uint32_t a_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const uint32_t b_base = a_base + STAGES * A_STAGE;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp / WARPS_N;
    const int wn = warp % WARPS_N;
    // M-fastest rasterization: CTAs that run together share a weight tile (read from DRAM once,
    // then from L2) and differ only in their small activation tiles.
    const int m0 = blockIdx.x * BM;
    const int n0 = blockIdx.y * BN;
    const int k_tiles = K / BKS;

    auto load_stage = [&](int stage, int kt) {
        const int k0 = kt * BKS;
        #pragma unroll
        for (int i = tid; i < BM * CHUNKS; i += THREADS) {
            int row = i / CHUNKS, chunk = i % CHUNKS;
            int gm = m0 + row;
            bool valid = gm < M;
            const int8_t* src = x + (int64_t)(valid ? gm : 0) * K + k0 + chunk * 16;
            cp_async16(a_base + stage * A_STAGE + swz<BKS>(row, chunk), src, valid);
        }
        #pragma unroll
        for (int i = tid; i < BN * CHUNKS; i += THREADS) {
            int row = i / CHUNKS, chunk = i % CHUNKS;
            const int8_t* src = w + (int64_t)(n0 + row) * K + k0 + chunk * 16;
            cp_async16(b_base + stage * B_STAGE + swz<BKS>(row, chunk), src, true);
        }
    };

    // One 64-wide K step (chunks c_base .. c_base+3 of the stage) from shared memory into `c`.
    auto k_step = [&](AccT (&c)[MI][NI][4], uint32_t a_st, uint32_t b_st, int c_base) {
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 32) {
            const int c0 = c_base + (kk >> 4);  // first 16-byte chunk of this k32 step
            uint32_t a[MI][4];
            #pragma unroll
            for (int i = 0; i < MI; ++i) {
                // x4: (rows 0-7, k 0-15), (rows 8-15, k 0-15), (rows 0-7, k 16-31), (rows 8-15, k 16-31)
                int row = wm * WM + i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                ldmatrix_x4(a[i], a_st + swz<BKS>(row, c0 + (lane >> 4)));
            }
            uint32_t b[NI][2];
            #pragma unroll
            for (int j = 0; j < NI; j += 2) {
                // x4: (n 0-7, k 0-15), (n 0-7, k 16-31), (n 8-15, k 0-15), (n 8-15, k 16-31)
                int row = wn * WN + j * 8 + (lane & 7) + (lane >> 4) * 8;
                uint32_t r[4];
                ldmatrix_x4(r, b_st + swz<BKS>(row, c0 + ((lane >> 3) & 1)));
                b[j][0] = r[0];
                b[j][1] = r[1];
                b[j + 1][0] = r[2];
                b[j + 1][1] = r[3];
            }
            #pragma unroll
            for (int i = 0; i < MI; ++i)
                #pragma unroll
                for (int j = 0; j < NI; ++j) mma(c[i][j], a[i], b[j][0], b[j][1]);
        }
    };

    AccT acc[MI][NI][4];
    #pragma unroll
    for (int i = 0; i < MI; ++i)
        #pragma unroll
        for (int j = 0; j < NI; ++j)
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0;

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < k_tiles) load_stage(s, s);
        cp_async_commit();
    }

    for (int kt = 0; kt < k_tiles; ++kt) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        // Refill the stage every warp finished reading in the previous iteration.
        int next = kt + STAGES - 1;
        if (next < k_tiles) load_stage(next % STAGES, next);
        cp_async_commit();

        const int stage = kt % STAGES;
        const uint32_t a_st = a_base + stage * A_STAGE;
        const uint32_t b_st = b_base + stage * B_STAGE;
        #pragma unroll
        for (int half = 0; half < BKS / BK; ++half) {
            if constexpr (FP8) {
                // Promote every 64 K whatever the stage width, so all configurations agree.
                AccT part[MI][NI][4];
                #pragma unroll
                for (int i = 0; i < MI; ++i)
                    #pragma unroll
                    for (int j = 0; j < NI; ++j)
                        #pragma unroll
                        for (int e = 0; e < 4; ++e) part[i][j][e] = 0.0f;
                k_step(part, a_st, b_st, half * 4);
                #pragma unroll
                for (int i = 0; i < MI; ++i)
                    #pragma unroll
                    for (int j = 0; j < NI; ++j)
                        #pragma unroll
                        for (int e = 0; e < 4; ++e) acc[i][j][e] += part[i][j][e];
            } else {
                k_step(acc, a_st, b_st, half * 4);
            }
        }
    }
    cp_async_wait<0>();

    // Epilogue: y = bf16(float(acc) * sx[m] * sw[n]) -- the same expression as the rescale pass.
    const int group = lane >> 2;
    const int tid4 = lane & 3;
    #pragma unroll
    for (int j = 0; j < NI; ++j) {
        const int col = n0 + wn * WN + j * 8 + tid4 * 2;
        const float w0 = sw[col], w1 = sw[col + 1];
        #pragma unroll
        for (int i = 0; i < MI; ++i) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + wm * WM + i * 16 + group + h * 8;
                if (row < M) {
                    const float s = sx[row];
                    __nv_bfloat162 out = __floats2bfloat162_rn(
                        static_cast<float>(acc[i][j][2 * h]) * s * w0,
                        static_cast<float>(acc[i][j][2 * h + 1]) * s * w1);
                    *reinterpret_cast<__nv_bfloat162*>(y + (int64_t)row * N + col) = out;
                }
            }
        }
    }
}

template <bool FP8, int BM, int BN, int WM, int WN, int STAGES, int BKS>
cudaError_t launch(const void* x, const float* sx, const void* w, const float* sw, void* y, int M, int N, int K,
                   cudaStream_t stream) {
    if (N % BN != 0 || K % BKS != 0) return cudaErrorNotSupported;
    constexpr int THREADS = (BM / WM) * (BN / WN) * 32;
    constexpr int SMEM = STAGES * (BM + BN) * BKS;
    auto kernel = gemm_w8a8_fused_kernel<FP8, BM, BN, WM, WN, STAGES, BKS>;
    // A driver call costing tens of microseconds: do it once per kernel variant, not per launch
    // (a forward pass launches ~130 of these GEMMs; per-launch calls dominated small batches).
    static const cudaError_t attr =
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    if (attr != cudaSuccess) return attr;
    dim3 grid((M + BM - 1) / BM, N / BN);
    kernel<<<grid, THREADS, SMEM, stream>>>(
        static_cast<const int8_t*>(x), sx, static_cast<const int8_t*>(w), sw, static_cast<__nv_bfloat16*>(y), M, N, K);
    return cudaGetLastError();
}

// Candidate configurations: {BM, BN, WM, WN, STAGES, stage width in bytes}. All produce
// bit-identical results.
#define TUSK_W8A8_CONFIGS(X)            \
    X(0, 64, 128, 64, 32, 4, 64)        \
    X(1, 128, 128, 64, 32, 4, 64)       \
    X(2, 128, 256, 64, 64, 3, 64)       \
    X(3, 256, 128, 64, 64, 3, 64)       \
    X(4, 128, 128, 64, 64, 4, 64)       \
    X(5, 64, 64, 32, 32, 4, 64)         \
    X(6, 32, 64, 32, 16, 4, 64)         \
    X(7, 64, 256, 64, 64, 4, 64)        \
    X(8, 32, 128, 32, 32, 4, 64)        \
    X(9, 128, 64, 64, 32, 4, 64)        \
    X(10, 64, 64, 32, 32, 4, 128)       \
    X(11, 32, 64, 32, 16, 6, 128)       \
    X(12, 64, 32, 32, 16, 6, 128)       \
    X(13, 64, 128, 64, 32, 3, 128)      \
    X(14, 128, 128, 64, 32, 3, 128)     \
    X(15, 32, 32, 16, 16, 8, 128)       \
    X(16, 256, 64, 64, 32, 4, 64)       \
    X(17, 128, 64, 64, 32, 4, 128)

constexpr int kNumConfigs = 18;

template <bool FP8>
cudaError_t launch_config(int config, const void* x, const float* sx, const void* w, const float* sw, void* y,
                          int M, int N, int K, cudaStream_t stream) {
    switch (config) {
#define TUSK_CASE(ID, BM, BN, WM, WN, ST, BKS) \
    case ID:                                   \
        return launch<FP8, BM, BN, WM, WN, ST, BKS>(x, sx, w, sw, y, M, N, K, stream);
        TUSK_W8A8_CONFIGS(TUSK_CASE)
#undef TUSK_CASE
        default:
            return cudaErrorInvalidValue;
    }
}

// Measured selection (`sweep_w8a8_configs`, weights streamed from DRAM, on an RTX 3060 for sm_86
// and an L40S for sm_89+): per elephant-1 shape and M bucket, the fastest configuration, or
// kCublas unless the fused kernel was more than 3% faster than cuBLASLt + rescale. Only INT8 may use kCublas: its int32 sums are exact, so both paths give
// bit-identical results. FP8 always runs fused, since cuBLASLt's FP8 accumulation order differs
// and mixing paths by M would break batch invariance.
constexpr int kCublas = -1;
constexpr int kShapes[5][2] = {{12288, 4096}, {10240, 4096}, {4096, 4096}, {24576, 4096}, {4096, 12288}};
// M buckets, centred (geometrically) on the measured M = 16, 63, 128, 256, 629, 1024, 2105, 4096.
constexpr int kBucketMax[7] = {32, 90, 181, 401, 802, 1468, 2936};
constexpr int kInt8Sm86[5][8] = {
    {11, 13, kCublas, 9, kCublas, kCublas, kCublas, 2},
    {10, 13, 14, 0, kCublas, kCublas, kCublas, kCublas},
    {15, 10, kCublas, 13, 14, kCublas, kCublas, kCublas},
    {11, 13, 14, kCublas, kCublas, 2, 2, 2},
    {10, 11, kCublas, kCublas, kCublas, kCublas, kCublas, kCublas},
};
constexpr int kInt8Sm89[5][8] = {
    {15, 12, 10, kCublas, kCublas, kCublas, 14, 14},
    {15, 15, 12, kCublas, 14, kCublas, 2, 14},
    {15, 15, 12, 13, kCublas, kCublas, kCublas, kCublas},
    {15, 12, 11, 14, 14, 14, 14, 3},
    {15, 15, 11, kCublas, kCublas, 3, kCublas, kCublas},
};
constexpr int kFp8Sm89[5][8] = {
    {15, 12, 10, 17, 14, 14, 14, 14},
    {15, 15, 14, 10, 14, 14, 14, 14},
    {15, 15, 10, 17, 5, 14, 14, 14},
    {15, 12, 11, 14, 14, 14, 14, 14},
    {15, 15, 10, 13, 5, 3, 2, 3},
};
// Per-device tuning (`tusk tune-gemm`) installs its measured choices here; kUnset falls back to
// the built-in tables. Indices: [fp8][shape][bucket].
constexpr int kUnset = -2;
int g_tuned[2][5][8] = {
    {{kUnset, kUnset, kUnset, kUnset, kUnset, kUnset, kUnset, kUnset},
     {kUnset, kUnset, kUnset, kUnset, kUnset, kUnset, kUnset, kUnset},
     {kUnset, kUnset, kUnset, kUnset, kUnset, kUnset, kUnset, kUnset},
     {kUnset, kUnset, kUnset, kUnset, kUnset, kUnset, kUnset, kUnset},
     {kUnset, kUnset, kUnset, kUnset, kUnset, kUnset, kUnset, kUnset}},
    {{kUnset, kUnset, kUnset, kUnset, kUnset, kUnset, kUnset, kUnset},
     {kUnset, kUnset, kUnset, kUnset, kUnset, kUnset, kUnset, kUnset},
     {kUnset, kUnset, kUnset, kUnset, kUnset, kUnset, kUnset, kUnset},
     {kUnset, kUnset, kUnset, kUnset, kUnset, kUnset, kUnset, kUnset},
     {kUnset, kUnset, kUnset, kUnset, kUnset, kUnset, kUnset, kUnset}},
};
// The M each bucket was measured at (what tuning measures too).
constexpr int kBucketM[8] = {16, 63, 128, 256, 629, 1024, 2105, 4096};

constexpr int kFp8Default[8] = {15, 15, 10, 17, 14, 14, 14, 14};

int choose_config(int sm, bool fp8, int M, int N, int K) {
    int bucket = 0;
    while (bucket < 7 && M > kBucketMax[bucket]) ++bucket;
    int shape = -1;
    for (int i = 0; i < 5; ++i) {
        if (kShapes[i][0] == N && kShapes[i][1] == K) shape = i;
    }
    if (shape >= 0 && g_tuned[fp8 ? 1 : 0][shape][bucket] != kUnset) return g_tuned[fp8 ? 1 : 0][shape][bucket];
    if (fp8) return shape < 0 ? kFp8Default[bucket] : kFp8Sm89[shape][bucket];
    if (shape < 0) return kCublas;
    return sm >= 89 ? kInt8Sm89[shape][bucket] : kInt8Sm86[shape][bucket];
}

}  // namespace

extern "C" {

// Returns cudaErrorNotSupported when cuBLASLt should run the call instead (shape not covered, or
// INT8 where cuBLASLt measured faster); the caller falls back.
cudaError_t tusk_gemm_w8a8_fused(
    int sm,
    int fp8,
    const void* x_q,
    const float* sx,
    const void* w_q,
    const float* sw,
    void* y_bf16,
    int M,
    int N,
    int K,
    cudaStream_t stream
) {
    if (M <= 0) return cudaSuccess;
    int config = choose_config(sm, fp8 != 0, M, N, K);
    if (config == kCublas) return cudaErrorNotSupported;
    return fp8 ? launch_config<true>(config, x_q, sx, w_q, sw, y_bf16, M, N, K, stream)
               : launch_config<false>(config, x_q, sx, w_q, sw, y_bf16, M, N, K, stream);
}

// Runs one specific configuration (benchmarks and tests). Returns cudaErrorNotSupported if the
// shape does not fit it, cudaErrorInvalidValue for an unknown configuration.
cudaError_t tusk_gemm_w8a8_fused_config(
    int fp8,
    int config,
    const void* x_q,
    const float* sx,
    const void* w_q,
    const float* sw,
    void* y_bf16,
    int M,
    int N,
    int K,
    cudaStream_t stream
) {
    if (M <= 0) return cudaSuccess;
    return fp8 ? launch_config<true>(config, x_q, sx, w_q, sw, y_bf16, M, N, K, stream)
               : launch_config<false>(config, x_q, sx, w_q, sw, y_bf16, M, N, K, stream);
}

int tusk_gemm_w8a8_num_configs() { return kNumConfigs; }

// Tuning interface: the shapes and buckets the selection table covers, and a setter for one cell
// (config index, or -1 for cuBLASLt; INT8 only). Returns cudaErrorInvalidValue when out of range.
int tusk_gemm_w8a8_num_shapes() { return 5; }
int tusk_gemm_w8a8_num_buckets() { return 8; }
void tusk_gemm_w8a8_shape(int i, int* n, int* k) {
    *n = kShapes[i][0];
    *k = kShapes[i][1];
}
int tusk_gemm_w8a8_bucket_m(int b) { return kBucketM[b]; }
cudaError_t tusk_gemm_w8a8_set_tuned(int fp8, int shape, int bucket, int config) {
    if (shape < 0 || shape >= 5 || bucket < 0 || bucket >= 8) return cudaErrorInvalidValue;
    if (config < kCublas || config >= kNumConfigs || (fp8 && config == kCublas)) return cudaErrorInvalidValue;
    g_tuned[fp8 ? 1 : 0][shape][bucket] = config;
    return cudaSuccess;
}

// The configuration `tusk_gemm_w8a8_fused` would pick, or -1 when the call goes to cuBLASLt.
int tusk_gemm_w8a8_choose(int sm, int fp8, int M, int N, int K) {
    return choose_config(sm, fp8 != 0, M, N, K);
}

}  // extern "C"
