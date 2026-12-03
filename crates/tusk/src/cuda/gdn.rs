//! Host launchers for crates/tusk-kernels/src/gdn.rs (Gated DeltaNet linear attention).

use super::launch::{kernel, launch};
use super::{Dev, DevMut, Stream, bf16, check_len, opt_addr_mut};
use anyhow::{Result, bail};

const GDN_K_DIM: u32 = 128;
const GDN_V_TILE: u32 = 32;

/// `a[t, v] = x[t] . wa[v]`, `b[t, v] = x[t] . wb[v]` (the GDN decay/beta projections).
pub fn gdn_ab_proj(
    x: Dev<bf16>,
    wa: Dev<bf16>,
    wb: Dev<bf16>,
    out_a: DevMut<bf16>,
    out_b: DevMut<bf16>,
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
        x.addr(), wa.addr(), wb.addr(), out_a.addr(), out_b.addr(), t as i32, v as i32, h as i32)
}

/// Outputs of the causal depthwise conv1d: q/k `[T, key_dim]`, v/z `[T, value_dim]`.
pub struct ConvOut<'a> {
    pub q: DevMut<'a, bf16>,
    pub k: DevMut<'a, bf16>,
    pub v: DevMut<'a, bf16>,
    pub z: DevMut<'a, bf16>,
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
    qkvz: Dev<bf16>,
    conv_w: Dev<bf16>,
    conv_state_out: Option<DevMut<bf16>>,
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
            super::zero(stream, &mut cs.reborrow().sub(0, conv_dim * 3))?;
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
        qkvz.addr(), conv_w.addr(), opt_addr_mut(&conv_state_out), out.q.addr(), out.k.addr(),
        out.v.addr(), out.z.addr(), t as i32, key_dim as i32, value_dim as i32)
}

/// The conv1d for ragged suffix branches, each continuing its prefix's conv state.
///
/// # Safety
/// `cu_seqlens` (`[B + 1]`, ending at `total_t`) and `token_to_branch` (`[total_t]`) must be
/// consistent, and `prefix_conv_ptrs[b]` must be the device address of branch `b`'s
/// `[3, conv_dim]` bf16 conv state.
pub unsafe fn gdn_conv1d_suffix_ragged(
    qkvz: Dev<bf16>,
    conv_w: Dev<bf16>,
    cu_seqlens: Dev<i32>,
    token_to_branch: Dev<i32>,
    prefix_conv_ptrs: Dev<u64>,
    out: ConvOut,
    total_t: usize,
    key_dim: usize,
    value_dim: usize,
    stream: &Stream,
) -> Result<()> {
    if total_t == 0 {
        return Ok(());
    }
    let total_stride = 2 * key_dim + 2 * value_dim;
    check_len("gdn suffix conv qkvz", qkvz.len(), total_t * total_stride)?;
    check_len(
        "gdn suffix conv weight",
        conv_w.len(),
        (2 * key_dim + value_dim) * 4,
    )?;
    check_len(
        "gdn suffix conv token_to_branch",
        token_to_branch.len(),
        total_t,
    )?;
    out.check(total_t, key_dim, value_dim)?;
    let threads = 256u32;
    launch!(kernel!("gdn_conv1d_suffix_ragged_kernel"), (total_t as u32, (total_stride as u32).div_ceil(threads)), threads, 0, stream;
        qkvz.addr(), conv_w.addr(), cu_seqlens.addr(), token_to_branch.addr(),
        prefix_conv_ptrs.addr(), out.q.addr(), out.k.addr(), out.v.addr(), out.z.addr(),
        total_t as i32, key_dim as i32, value_dim as i32)
}

/// Inputs of [`gdn_recurrence`] (token-major, branches packed back to back).
pub struct RecurrenceIn<'a> {
    pub q: Dev<'a, bf16>,
    pub k: Dev<'a, bf16>,
    pub v: Dev<'a, bf16>,
    pub a_proj: Dev<'a, bf16>,
    pub b_proj: Dev<'a, bf16>,
    pub a_log: Dev<'a, bf16>,
    pub dt_bias: Dev<'a, bf16>,
}

/// The gated delta-rule recurrence over each branch, starting from its initial state.
///
/// # Safety
/// `cu_seqlens` (`[B + 1]`) must describe token ranges inside the inputs and `out`;
/// `init_state_ptrs` (absent = zero states) entries must be null or the address of an fp32 `[num_v_heads, 128, 128]` state;
/// `final_state_out`, when given, must hold `B` such states.
pub unsafe fn gdn_recurrence(
    input: RecurrenceIn,
    cu_seqlens: Dev<i32>,
    init_state_ptrs: Option<Dev<u64>>,
    final_state_out: Option<DevMut<f32>>,
    out: DevMut<bf16>,
    num_branches: usize,
    num_k_heads: usize,
    num_v_heads: usize,
    stream: &Stream,
) -> Result<()> {
    if num_branches == 0 {
        return Ok(());
    }
    if num_k_heads == 0 || num_v_heads == 0 || !num_v_heads.is_multiple_of(num_k_heads) {
        bail!("gdn_recurrence: {num_v_heads} value heads over {num_k_heads} key heads");
    }
    check_len(
        "gdn_recurrence cu_seqlens",
        cu_seqlens.len(),
        num_branches + 1,
    )?;
    if let Some(p) = &init_state_ptrs {
        check_len("gdn_recurrence init states", p.len(), num_branches)?;
    }
    check_len("gdn_recurrence a_log", input.a_log.len(), num_v_heads)?;
    check_len("gdn_recurrence dt_bias", input.dt_bias.len(), num_v_heads)?;
    let i = &input;
    launch!(kernel!("gdn_recurrence_kernel"), ((num_branches * num_v_heads) as u32, GDN_K_DIM / GDN_V_TILE), GDN_K_DIM, 0, stream;
        i.q.addr(), i.k.addr(), i.v.addr(), i.a_proj.addr(), i.b_proj.addr(), i.a_log.addr(),
        i.dt_bias.addr(), cu_seqlens.addr(), super::opt_addr(&init_state_ptrs), opt_addr_mut(&final_state_out),
        out.addr(), num_branches as i32, num_k_heads as i32, num_v_heads as i32)
}
