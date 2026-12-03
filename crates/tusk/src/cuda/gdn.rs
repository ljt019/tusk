//! Host launchers for crates/tusk-kernels/src/gdn.rs (Gated DeltaNet linear attention).

use super::launch::{kernel, launch};
use super::{
    CudaView, CudaViewMut, PtrTable, SeqLens, Stream, TokToBranch, bf16, check_len, dev_addr,
    opt_addr,
};
use anyhow::{Result, bail};

const GDN_K_DIM: u32 = 128;
const GDN_V_TILE: u32 = 32;

/// `a[t, v] = x[t] . wa[v]`, `b[t, v] = x[t] . wb[v]` (the GDN decay/beta projections).
pub fn gdn_ab_proj(
    x: CudaView<bf16>,
    wa: CudaView<bf16>,
    wb: CudaView<bf16>,
    out_a: CudaViewMut<bf16>,
    out_b: CudaViewMut<bf16>,
    t: usize,
    v: usize,
    h: usize,
    stream: &Stream,
) -> Result<()> {
    if t == 0 || v == 0 || h == 0 {
        return Ok(());
    }
    check_len("gdn_ab_proj x", x.len(), t * h)?;
    check_len("gdn_ab_proj wa", wa.len(), v * h)?;
    check_len("gdn_ab_proj wb", wb.len(), v * h)?;
    check_len("gdn_ab_proj out_a", out_a.len(), t * v)?;
    check_len("gdn_ab_proj out_b", out_b.len(), t * v)?;
    launch!(kernel!("gdn_ab_proj_bf16_kernel"), (t as u32, v as u32), 128u32, 0, stream;
        dev_addr(&x), dev_addr(&wa), dev_addr(&wb), dev_addr(&out_a), dev_addr(&out_b),
        t as i32, v as i32, h as i32)
}

/// Outputs of the causal depthwise conv1d: q/k `[T, key_dim]`, v/z `[T, value_dim]`.
pub struct ConvOut<'a> {
    pub q: CudaViewMut<'a, bf16>,
    pub k: CudaViewMut<'a, bf16>,
    pub v: CudaViewMut<'a, bf16>,
    pub z: CudaViewMut<'a, bf16>,
}

impl ConvOut<'_> {
    fn check(&self, t: usize, key_dim: usize, value_dim: usize) -> Result<()> {
        check_len("gdn conv q", self.q.len(), t * key_dim)?;
        check_len("gdn conv k", self.k.len(), t * key_dim)?;
        check_len("gdn conv v", self.v.len(), t * value_dim)?;
        check_len("gdn conv z", self.z.len(), t * value_dim)
    }
}

/// Causal depthwise conv1d (kernel 4) + SiLU over a prefix's `qkvz` rows, writing the last three
/// conv inputs to `conv_state_out` (`[3, conv_dim]`, zeroed for an empty prefix).
pub fn gdn_conv1d_prefix(
    qkvz: CudaView<bf16>,
    conv_w: CudaView<bf16>,
    conv_state_out: Option<CudaViewMut<bf16>>,
    out: ConvOut,
    t: usize,
    key_dim: usize,
    value_dim: usize,
    stream: &Stream,
) -> Result<()> {
    let conv_dim = 2 * key_dim + value_dim;
    if let Some(cs) = &conv_state_out {
        check_len("gdn conv state", cs.len(), conv_dim * 3)?;
    }
    if t == 0 {
        if let Some(mut cs) = conv_state_out {
            super::zero(stream, cs.slice_mut(..conv_dim * 3))?;
        }
        return Ok(());
    }
    let total_stride = conv_dim + value_dim;
    check_len("gdn conv qkvz", qkvz.len(), t * total_stride)?;
    check_len("gdn conv weight", conv_w.len(), conv_dim * 4)?;
    out.check(t, key_dim, value_dim)?;
    // Tokens on grid.x (2^31-1 limit), channel tiles on grid.y.
    let threads = 256u32;
    launch!(kernel!("gdn_conv1d_prefix_kernel"), (t as u32, (total_stride as u32).div_ceil(threads)), threads, 0, stream;
        dev_addr(&qkvz), dev_addr(&conv_w), opt_addr(&conv_state_out), dev_addr(&out.q),
        dev_addr(&out.k), dev_addr(&out.v), dev_addr(&out.z), t as i32, key_dim as i32, value_dim as i32)
}

/// The conv1d for ragged suffix branches, each continuing its prefix's conv state.
pub fn gdn_conv1d_suffix_ragged(
    qkvz: CudaView<bf16>,
    conv_w: CudaView<bf16>,
    cu_seqlens: &SeqLens,
    token_to_branch: &TokToBranch,
    prefix_conv_ptrs: PtrTable<bf16>,
    out: ConvOut,
    key_dim: usize,
    value_dim: usize,
    stream: &Stream,
) -> Result<()> {
    let total_t = cu_seqlens.total_tokens();
    if total_t == 0 {
        return Ok(());
    }
    let conv_dim = 2 * key_dim + value_dim;
    let total_stride = conv_dim + value_dim;
    check_len("gdn suffix conv qkvz", qkvz.len(), total_t * total_stride)?;
    check_len("gdn suffix conv weight", conv_w.len(), conv_dim * 4)?;
    if token_to_branch.len() != total_t || token_to_branch.num_branches() != cu_seqlens.num_seqs() {
        bail!("gdn suffix conv: token_to_branch does not match cu_seqlens");
    }
    check_len(
        "gdn suffix conv prefix_conv_ptrs",
        prefix_conv_ptrs.len(),
        cu_seqlens.num_seqs(),
    )?;
    check_len(
        "gdn suffix conv prefix state size",
        prefix_conv_ptrs.min_elems(),
        conv_dim * 3,
    )?;
    out.check(total_t, key_dim, value_dim)?;
    let threads = 256u32;
    launch!(kernel!("gdn_conv1d_suffix_ragged_kernel"), (total_t as u32, (total_stride as u32).div_ceil(threads)), threads, 0, stream;
        dev_addr(&qkvz), dev_addr(&conv_w), cu_seqlens.addr(), token_to_branch.addr(),
        prefix_conv_ptrs.addr(), dev_addr(&out.q), dev_addr(&out.k), dev_addr(&out.v),
        dev_addr(&out.z), total_t as i32, key_dim as i32, value_dim as i32)
}

/// Inputs of [`gdn_recurrence`] (token-major, branches packed back to back).
pub struct RecurrenceIn<'a> {
    pub q: CudaView<'a, bf16>,
    pub k: CudaView<'a, bf16>,
    pub v: CudaView<'a, bf16>,
    pub a_proj: CudaView<'a, bf16>,
    pub b_proj: CudaView<'a, bf16>,
    pub a_log: CudaView<'a, bf16>,
    pub dt_bias: CudaView<'a, bf16>,
}

/// The gated delta-rule recurrence over each branch, starting from its initial state.
pub fn gdn_recurrence(
    input: RecurrenceIn,
    cu_seqlens: &SeqLens,
    init_state_ptrs: Option<PtrTable<f32>>,
    final_state_out: Option<CudaViewMut<f32>>,
    out: CudaViewMut<bf16>,
    num_k_heads: usize,
    num_v_heads: usize,
    stream: &Stream,
) -> Result<()> {
    let num_branches = cu_seqlens.num_seqs();
    if num_branches == 0 {
        return Ok(());
    }
    if num_k_heads == 0 || num_v_heads == 0 || !num_v_heads.is_multiple_of(num_k_heads) {
        bail!("gdn_recurrence: {num_v_heads} value heads over {num_k_heads} key heads");
    }
    let total_t = cu_seqlens.total_tokens();
    let state_elems = num_v_heads * (GDN_K_DIM as usize) * (GDN_K_DIM as usize);
    check_len(
        "gdn_recurrence q",
        input.q.len(),
        total_t * num_k_heads * 128,
    )?;
    check_len(
        "gdn_recurrence k",
        input.k.len(),
        total_t * num_k_heads * 128,
    )?;
    check_len(
        "gdn_recurrence v",
        input.v.len(),
        total_t * num_v_heads * 128,
    )?;
    check_len(
        "gdn_recurrence a_proj",
        input.a_proj.len(),
        total_t * num_v_heads,
    )?;
    check_len(
        "gdn_recurrence b_proj",
        input.b_proj.len(),
        total_t * num_v_heads,
    )?;
    check_len("gdn_recurrence a_log", input.a_log.len(), num_v_heads)?;
    check_len("gdn_recurrence dt_bias", input.dt_bias.len(), num_v_heads)?;
    check_len("gdn_recurrence out", out.len(), total_t * num_v_heads * 128)?;
    if let Some(p) = &init_state_ptrs {
        check_len("gdn_recurrence init states", p.len(), num_branches)?;
        check_len("gdn_recurrence init state size", p.min_elems(), state_elems)?;
    }
    if let Some(f) = &final_state_out {
        check_len(
            "gdn_recurrence final_state_out",
            f.len(),
            num_branches * state_elems,
        )?;
    }
    let init_addr = init_state_ptrs.as_ref().map_or(0, PtrTable::addr);
    let i = &input;
    launch!(kernel!("gdn_recurrence_kernel"), ((num_branches * num_v_heads) as u32, GDN_K_DIM / GDN_V_TILE), GDN_K_DIM, 0, stream;
        dev_addr(&i.q), dev_addr(&i.k), dev_addr(&i.v), dev_addr(&i.a_proj), dev_addr(&i.b_proj),
        dev_addr(&i.a_log), dev_addr(&i.dt_bias), cu_seqlens.addr(), init_addr,
        opt_addr(&final_state_out), dev_addr(&out), num_branches as i32, num_k_heads as i32,
        num_v_heads as i32)
}
