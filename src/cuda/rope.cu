#include "common.cuh"
#include <mutex>

// Precomputed inverse frequencies in constant memory (1-cycle warp broadcast, ZERO GPU FP64!)
__constant__ float c_dec_inv_freq[64];
__constant__ float c_vis_inv_freq[64];

static std::mutex g_rope_const_mu;
static double g_dec_theta = 0.0;
static int g_dec_rot_dim = 0;
static double g_vis_theta = 0.0;
static int g_vis_half_dim = 0;

static cudaError_t ensure_dec_inv_freq(int rotary_dim, double rope_theta) {
    int half_rot = rotary_dim / 2;
    if (half_rot <= 0 || half_rot > 64) return cudaErrorInvalidValue;
    if (g_dec_rot_dim == rotary_dim && g_dec_theta == rope_theta) return cudaSuccess;
    std::lock_guard<std::mutex> lock(g_rope_const_mu);
    if (g_dec_rot_dim == rotary_dim && g_dec_theta == rope_theta) return cudaSuccess;
    float host_freq[64];
    for (int j = 0; j < half_rot; ++j) {
        host_freq[j] = static_cast<float>(
            1.0 / pow(rope_theta, (2.0 * j) / static_cast<double>(rotary_dim))
        );
    }
    cudaError_t err = cudaMemcpyToSymbol(c_dec_inv_freq, host_freq, half_rot * sizeof(float));
    if (err == cudaSuccess) {
        g_dec_rot_dim = rotary_dim;
        g_dec_theta = rope_theta;
    }
    return err;
}

static cudaError_t ensure_vis_inv_freq(int head_dim, double rope_theta) {
    int half = head_dim / 2;
    int quarter = head_dim / 4;
    if (quarter <= 0 || quarter > 64) return cudaErrorInvalidValue;
    if (g_vis_half_dim == half && g_vis_theta == rope_theta) return cudaSuccess;
    std::lock_guard<std::mutex> lock(g_rope_const_mu);
    if (g_vis_half_dim == half && g_vis_theta == rope_theta) return cudaSuccess;
    float host_freq[64];
    for (int j = 0; j < quarter; ++j) {
        host_freq[j] = static_cast<float>(
            1.0 / pow(rope_theta, (2.0 * j) / static_cast<double>(half))
        );
    }
    cudaError_t err = cudaMemcpyToSymbol(c_vis_inv_freq, host_freq, quarter * sizeof(float));
    if (err == cudaSuccess) {
        g_vis_half_dim = half;
        g_vis_theta = rope_theta;
    }
    return err;
}

// Shared helper: apply zero-centered RMSNorm + partial interleaved 3D M-RoPE on one head vector
__device__ __forceinline__ float norm_and_mrope_head(
    const __nv_bfloat16* __restrict__ src,
    const __nv_bfloat16* __restrict__ norm_w,
    int32_t pt, int32_t ph, int32_t pw,
    int d,
    int head_dim,
    int rotary_dim,
    int sec1, int sec2,
    float eps,
    float* smem,
    float* s_head,
    float* s_cos,
    float* s_sin
) {
    float v = bf16_to_f32(src[d]);
    float inv_rms = rsqrtf(block_reduce_sum(v * v, smem) / static_cast<float>(head_dim) + eps);
    float vn = bf16_to_f32(f32_to_bf16((v * inv_rms) * (1.0f + bf16_to_f32(norm_w[d]))));
    s_head[d] = vn;

    // Compute cos/sin ONCE per frequency pair j in [0..half_rot) (halves trig work vs computing for both halves!)
    int half_rot = rotary_dim >> 1;
    if (d < half_rot) {
        int32_t pos = pt;
        if ((d % 3 == 1) && (d < sec1 * 3)) {
            pos = ph;
        } else if ((d % 3 == 2) && (d < sec2 * 3)) {
            pos = pw;
        }
        float angle = static_cast<float>(pos) * c_dec_inv_freq[d];
        float s_val, c_val;
        __sincosf(angle, &s_val, &c_val);
        // Match Qwen3_5TextRotaryEmbedding.forward casting cos/sin to bf16 before apply_rotary_pos_emb
        s_cos[d] = bf16_to_f32(f32_to_bf16(c_val));
        s_sin[d] = bf16_to_f32(f32_to_bf16(s_val));
    }
    __syncthreads();

    if (d < rotary_dim) {
        int j = (d < half_rot) ? d : (d - half_rot);
        float partner = (d < half_rot) ? -s_head[d + half_rot] : s_head[d - half_rot];
        return vn * s_cos[j] + partner * s_sin[j];
    }
    return vn;
}

// Fused Full-Attention QKV preparation:
//   Input `qkv_raw` [T, q_heads * 2 * head_dim + 2 * kv_heads * head_dim]
//   Outputs: q_out [T, q_heads, head_dim], gate_out [T, q_heads, head_dim],
//            k_out & v_out (head-major for prefix cache or token-major for ragged suffixes)
__global__ void attn_qkv_prep_kernel(
    const __nv_bfloat16* __restrict__ qkv_raw,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const int32_t* __restrict__ pos_t,
    const int32_t* __restrict__ pos_h,
    const int32_t* __restrict__ pos_w,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int T,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_dim,
    int sec1, int sec2,
    float eps,
    int kv_head_major
) {
    // Grid: (T, num_q_heads + num_kv_heads), blockDim.x = head_dim (256)
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    if (t >= T || d >= head_dim) return;

    __shared__ float smem[32];
    __shared__ float s_head[256];
    __shared__ float s_cos[64];
    __shared__ float s_sin[64];

    int q_stride = num_q_heads * 2 * head_dim;
    int kv_stride = num_kv_heads * head_dim;
    int total_stride = q_stride + 2 * kv_stride;
    const __nv_bfloat16* row = qkv_raw + (int64_t)t * total_stride;

    int32_t pt = pos_t[t];
    int32_t ph = pos_h[t];
    int32_t pw = pos_w[t];

    if (h < num_q_heads) {
        const __nv_bfloat16* q_src = row + h * 2 * head_dim;
        const __nv_bfloat16* g_src = q_src + head_dim;
        gate_out[((int64_t)t * num_q_heads + h) * head_dim + d] = g_src[d];

        float out_v = norm_and_mrope_head(
            q_src, q_norm_w, pt, ph, pw, d, head_dim, rotary_dim, sec1, sec2, eps,
            smem, s_head, s_cos, s_sin
        );
        q_out[((int64_t)t * num_q_heads + h) * head_dim + d] = f32_to_bf16(out_v);
    } else {
        int kh = h - num_q_heads;
        if (kh >= num_kv_heads) return;

        const __nv_bfloat16* k_src = row + q_stride + kh * head_dim;
        const __nv_bfloat16* v_src = row + q_stride + kv_stride + kh * head_dim;

        float out_k = norm_and_mrope_head(
            k_src, k_norm_w, pt, ph, pw, d, head_dim, rotary_dim, sec1, sec2, eps,
            smem, s_head, s_cos, s_sin
        );

        int64_t dst_off = kv_head_major
            ? (((int64_t)kh * T + t) * head_dim + d)
            : (((int64_t)t * num_kv_heads + kh) * head_dim + d);
        k_out[dst_off] = f32_to_bf16(out_k);
        v_out[dst_off] = v_src[d];
    }
}

// Vision bilinear pos_embed addition: hidden[p, d] += sum_{k=0..3} weights[p, k] * pos_embed[indices[p, k], d]
__global__ void vision_pos_embed_add_kernel(
    __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ pos_embed,
    const int32_t* __restrict__ indices,
    const float* __restrict__ weights,
    int N,
    int H
) {
    int p = blockIdx.x;
    if (p >= N) return;
    int i0 = indices[4 * p + 0];
    int i1 = indices[4 * p + 1];
    int i2 = indices[4 * p + 2];
    int i3 = indices[4 * p + 3];
    float w0 = weights[4 * p + 0];
    float w1 = weights[4 * p + 1];
    float w2 = weights[4 * p + 2];
    float w3 = weights[4 * p + 3];

    __nv_bfloat16* h_row = hidden + (int64_t)p * H;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float pe = w0 * bf16_to_f32(pos_embed[(int64_t)i0 * H + d])
                 + w1 * bf16_to_f32(pos_embed[(int64_t)i1 * H + d])
                 + w2 * bf16_to_f32(pos_embed[(int64_t)i2 * H + d])
                 + w3 * bf16_to_f32(pos_embed[(int64_t)i3 * H + d]);
        h_row[d] = f32_to_bf16(bf16_to_f32(h_row[d]) + bf16_to_f32(f32_to_bf16(pe)));
    }
}

// Vision QKV split + 2D axial RoPE (dim=1152, num_heads=16, head_dim=72)
// Uses precomputed constant `c_vis_inv_freq` (ZERO GPU FP64!) and warp-multiple CTA size (96 threads).
__global__ void vision_qkv_rope_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const int32_t* __restrict__ pos_hw, // [N, 2] (row, col)
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int N,
    int num_heads,
    int head_dim
) {
    int p = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    if (p >= N || h >= num_heads) return;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_cos[64];
    __shared__ float s_sin[64];

    int dim = num_heads * head_dim;
    const __nv_bfloat16* base = qkv + (int64_t)p * 3 * dim;
    int half = head_dim >> 1;
    int quarter = head_dim >> 2;

    float qv = 0.0f, kv = 0.0f;
    __nv_bfloat16 vv = f32_to_bf16(0.0f);
    if (d < head_dim) {
        qv = bf16_to_f32(base[0 * dim + h * head_dim + d]);
        kv = bf16_to_f32(base[1 * dim + h * head_dim + d]);
        vv = base[2 * dim + h * head_dim + d];
        s_q[d] = qv;
        s_k[d] = kv;
    }
    if (d < half) {
        int freq_idx = (d < quarter) ? d : (d - quarter);
        int32_t coord = (d < quarter) ? pos_hw[2 * p + 0] : pos_hw[2 * p + 1];
        float angle = static_cast<float>(coord) * c_vis_inv_freq[freq_idx];
        float sv, cv;
        __sincosf(angle, &sv, &cv);
        s_cos[d] = cv;
        s_sin[d] = sv;
    }
    __syncthreads();

    if (d < head_dim) {
        int j = (d < half) ? d : (d - half);
        float c = s_cos[j];
        float s = s_sin[j];
        float q_partner = (d < half) ? -s_q[d + half] : s_q[d - half];
        float k_partner = (d < half) ? -s_k[d + half] : s_k[d - half];
        int64_t out_idx = ((int64_t)p * num_heads + h) * head_dim + d;
        q_out[out_idx] = f32_to_bf16(qv * c + q_partner * s);
        k_out[out_idx] = f32_to_bf16(kv * c + k_partner * s);
        v_out[out_idx] = vv;
    }
}

extern "C" {

cudaError_t tusk_attn_qkv_prep(
    const void* qkv_raw,
    const void* q_norm_w,
    const void* k_norm_w,
    const int32_t* pos_t,
    const int32_t* pos_h,
    const int32_t* pos_w,
    void* q_out,
    void* gate_out,
    void* k_out,
    void* v_out,
    int T,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_dim,
    int sec1, int sec2,
    double rope_theta,
    float eps,
    int kv_head_major,
    cudaStream_t stream
) {
    if (T <= 0) return cudaSuccess;
    if (head_dim <= 0 || head_dim > 256 || (head_dim & 31) != 0 || rotary_dim <= 0 || rotary_dim > 128) {
        return cudaErrorInvalidValue;
    }
    cudaError_t cerr = ensure_dec_inv_freq(rotary_dim, rope_theta);
    if (cerr != cudaSuccess) return cerr;

    dim3 grid(T, num_q_heads + num_kv_heads);
    attn_qkv_prep_kernel<<<grid, head_dim, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv_raw),
        reinterpret_cast<const __nv_bfloat16*>(q_norm_w),
        reinterpret_cast<const __nv_bfloat16*>(k_norm_w),
        pos_t, pos_h, pos_w,
        reinterpret_cast<__nv_bfloat16*>(q_out),
        reinterpret_cast<__nv_bfloat16*>(gate_out),
        reinterpret_cast<__nv_bfloat16*>(k_out),
        reinterpret_cast<__nv_bfloat16*>(v_out),
        T, num_q_heads, num_kv_heads, head_dim, rotary_dim,
        sec1, sec2, eps, kv_head_major
    );
    return cudaGetLastError();
}

cudaError_t tusk_vision_pos_embed_add(
    void* hidden_bf16,
    const void* pos_embed_bf16,
    const int32_t* indices,
    const float* weights,
    int N,
    int H,
    cudaStream_t stream
) {
    if (N <= 0 || H <= 0) return cudaSuccess;
    vision_pos_embed_add_kernel<<<N, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(hidden_bf16),
        reinterpret_cast<const __nv_bfloat16*>(pos_embed_bf16),
        indices, weights, N, H
    );
    return cudaGetLastError();
}

cudaError_t tusk_vision_qkv_rope(
    const void* qkv_bf16,
    const int32_t* pos_hw,
    void* q_out,
    void* k_out,
    void* v_out,
    int N,
    int num_heads,
    int head_dim,
    double rope_theta,
    cudaStream_t stream
) {
    if (N <= 0) return cudaSuccess;
    if (head_dim <= 0 || head_dim > 128 || (head_dim & 3) != 0) {
        return cudaErrorInvalidValue;
    }
    cudaError_t cerr = ensure_vis_inv_freq(head_dim, rope_theta);
    if (cerr != cudaSuccess) return cerr;

    int threads = (head_dim + 31) & ~31; // 96 threads for head_dim=72 (full warps)
    dim3 grid(N, num_heads);
    vision_qkv_rope_kernel<<<grid, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv_bf16),
        pos_hw,
        reinterpret_cast<__nv_bfloat16*>(q_out),
        reinterpret_cast<__nv_bfloat16*>(k_out),
        reinterpret_cast<__nv_bfloat16*>(v_out),
        N, num_heads, head_dim
    );
    return cudaGetLastError();
}

} // extern "C"
