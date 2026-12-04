use crate::config::TextConfig;
use crate::gpu::{
    ByteSlab, DeviceBuf, DeviceView, DeviceViewMut, PackedPtrs, PrefixLens, PtrPacker, PtrSlot, Stream,
    bf16,
};
use anyhow::{Result, bail};
use std::collections::HashSet;
use std::ops::Range;
use std::sync::{Arc, Weak};

/// Cache-line alignment (256 bytes) for every sub-slice inside a prefix span.
const SLAB_ALIGN: usize = 256;

#[inline]
const fn align_up(n: usize, a: usize) -> usize {
    (n + a - 1) & !(a - 1)
}

/// Immutable handle to a prefix snapshot stored inside [`PrefixPool`]'s pre-allocated GPU slab.
/// Holding an `Arc<PrefixState>` pins its slab span against eviction while suffix branches read it.
#[derive(Debug)]
pub struct PrefixState {
    pub prefix_len: usize,
    pub rope_delta: i32,
    pub(crate) unit_off: usize,
    pub(crate) units: usize,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub entries: usize,
    pub used_bytes: usize,
    /// Cache retention limit (bytes); equals `pool_bytes` unless `--prefix-cache-mb` caps it lower.
    pub max_bytes: usize,
    /// Total pre-allocated GPU prefix slab size (bytes).
    pub pool_bytes: usize,
}

/// Byte layout of one prefix snapshot inside the unified GPU slab, derived from [`TextConfig`].
///
/// For `elephant-1`:
/// - 24 GDN layers: `24 * (2 MiB recurrent + 48 KiB conv) = 49.125 MiB = exact 1,572 * 32 KiB`
/// - 8 FullAttn layers: `8 * 2 * (4 kv_heads * 256 dim * 2 B) = 32 KiB / token`
///
/// So every prefix of `P` tokens occupies `1,572 + P` exact 32 KiB units with zero padding waste.
#[derive(Debug, Clone, Copy)]
pub struct PrefixLayout {
    pub n_gdn: usize,
    pub n_full: usize,
    pub rec_elems: usize,
    pub rec_stride_bytes: usize,
    pub conv_elems: usize,
    pub conv_stride_bytes: usize,
    pub gdn_bytes: usize,
    pub kv_elems_per_tok: usize,
    pub unit_bytes: usize,
}

impl PrefixLayout {
    pub fn from_config(cfg: &TextConfig) -> Self {
        let n_gdn = cfg.num_linear_attention_layers();
        let n_full = cfg.num_full_attention_layers();
        let rec_elems = cfg.linear_num_value_heads * 128 * 128;
        let rec_stride_bytes = align_up(rec_elems * size_of::<f32>(), SLAB_ALIGN);
        let conv_elems = cfg.gdn_conv_dim() * 3;
        let conv_stride_bytes = align_up(conv_elems * size_of::<bf16>(), SLAB_ALIGN);
        let gdn_bytes = n_gdn * (rec_stride_bytes + conv_stride_bytes);
        let kv_elems_per_tok = cfg.num_key_value_heads * cfg.head_dim;
        let kv_bytes_per_tok = 2 * n_full * kv_elems_per_tok * size_of::<bf16>();
        let unit_bytes = align_up(kv_bytes_per_tok.max(SLAB_ALIGN), SLAB_ALIGN);
        Self {
            n_gdn,
            n_full,
            rec_elems,
            rec_stride_bytes,
            conv_elems,
            conv_stride_bytes,
            gdn_bytes,
            kv_elems_per_tok,
            unit_bytes,
        }
    }

    #[inline]
    pub fn kv_slice_stride_bytes(&self, p_len: usize) -> usize {
        align_up(
            self.kv_elems_per_tok * p_len * size_of::<bf16>(),
            SLAB_ALIGN,
        )
    }

    /// Number of slab units required for a prefix of `p_len` tokens.
    pub fn units_for(&self, p_len: usize) -> usize {
        let raw = self.gdn_bytes + self.n_full * 2 * self.kv_slice_stride_bytes(p_len);
        raw.div_ceil(self.unit_bytes)
    }

    /// Exact slab bytes required for a prefix of `p_len` tokens.
    pub fn bytes_for(&self, p_len: usize) -> usize {
        self.units_for(p_len) * self.unit_bytes
    }

    fn rec_byte_off(&self, unit_off: usize, gdn_layer: usize) -> usize {
        unit_off * self.unit_bytes + gdn_layer * self.rec_stride_bytes
    }

    fn conv_byte_off(&self, unit_off: usize, gdn_layer: usize) -> usize {
        unit_off * self.unit_bytes
            + self.n_gdn * self.rec_stride_bytes
            + gdn_layer * self.conv_stride_bytes
    }

    fn kv_byte_offs(&self, unit_off: usize, p_len: usize, full_layer: usize) -> (usize, usize) {
        let stride = self.kv_slice_stride_bytes(p_len);
        let k_off = unit_off * self.unit_bytes + self.gdn_bytes + full_layer * 2 * stride;
        (k_off, k_off + stride)
    }
}

enum SpanKind {
    /// Cached entry; pinned iff external holders keep `Arc::strong_count > 1`.
    Cached {
        key: [u8; 32],
        state: Arc<PrefixState>,
        last_used: u64,
    },
    /// Uncached live prefix (e.g., `--prefix-cache-mb 0` or larger than retention cap);
    /// automatically reclaimed once all external `Arc`s drop.
    Transient { state: Weak<PrefixState> },
    /// Actively being prefilled; always pinned until committed or cancelled.
    Reserved,
}

struct Span {
    unit_off: usize,
    units: usize,
    kind: SpanKind,
}

impl Span {
    #[inline]
    fn end(&self) -> usize {
        self.unit_off + self.units
    }

    fn is_pinned(&self) -> bool {
        match &self.kind {
            SpanKind::Cached { state, .. } => Arc::strong_count(state) > 1,
            SpanKind::Transient { state } => state.strong_count() > 0,
            SpanKind::Reserved => true,
        }
    }
}

/// Host-side contiguous-span allocator over `0..total_units` with contiguous-window LRU eviction.
struct SpanAllocator {
    total_units: usize,
    retain_max_units: usize,
    /// Sorted by `unit_off`, non-overlapping, all within `0..total_units`.
    spans: Vec<Span>,
    tick: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl SpanAllocator {
    fn new(total_units: usize, retain_max_units: usize) -> Self {
        Self {
            total_units,
            retain_max_units: retain_max_units.min(total_units),
            spans: Vec::new(),
            tick: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    fn next_tick(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    /// Reclaims any transient (uncached) spans whose external `Arc<PrefixState>` holders dropped.
    fn reclaim_dead(&mut self) {
        self.spans.retain(|s| match &s.kind {
            SpanKind::Transient { state } => state.strong_count() > 0,
            _ => true,
        });
    }

    fn contains(&self, key: &[u8; 32]) -> bool {
        self.spans
            .iter()
            .any(|s| matches!(&s.kind, SpanKind::Cached { key: k, .. } if k == key))
    }

    fn get(&mut self, key: &[u8; 32]) -> Option<Arc<PrefixState>> {
        self.reclaim_dead();
        if let Some(idx) = self
            .spans
            .iter()
            .position(|s| matches!(&s.kind, SpanKind::Cached { key: k, .. } if k == key))
        {
            let tick = self.next_tick();
            self.hits += 1;
            if let SpanKind::Cached {
                state, last_used, ..
            } = &mut self.spans[idx].kind
            {
                *last_used = tick;
                return Some(state.clone());
            }
        }
        self.misses += 1;
        None
    }

    /// Whether `need_units` can be reserved right now (either cached already, in a free gap,
    /// or by evicting unpinned cached entries without disturbing pinned live prefixes).
    fn can_reserve(&mut self, key: &[u8; 32], need_units: usize) -> bool {
        if self.contains(key) {
            return true;
        }
        self.reclaim_dead();
        if need_units > self.total_units {
            return false;
        }
        let mut seg_start = 0usize;
        for s in &self.spans {
            if s.is_pinned() {
                if s.unit_off - seg_start >= need_units {
                    return true;
                }
                seg_start = s.end();
            }
        }
        self.total_units - seg_start >= need_units
    }

    /// Reserves a contiguous span of `need_units`, using best-fit on free gaps first and
    /// contiguous-window LRU eviction only when no free gap is large enough.
    fn reserve(&mut self, need_units: usize) -> Option<usize> {
        self.reclaim_dead();
        if need_units == 0 || need_units > self.total_units {
            return None;
        }

        // 1. Fast path: best-fit scan over free gaps.
        let mut best_gap: Option<(usize, usize, usize)> = None; // (gap_len, gap_start, insert_idx)
        let mut cursor = 0usize;
        for (i, s) in self.spans.iter().enumerate() {
            let gap = s.unit_off - cursor;
            if gap >= need_units && best_gap.is_none_or(|(b, _, _)| gap < b) {
                best_gap = Some((gap, cursor, i));
            }
            cursor = s.end();
        }
        let tail_gap = self.total_units - cursor;
        if tail_gap >= need_units && best_gap.is_none_or(|(b, _, _)| tail_gap < b) {
            best_gap = Some((tail_gap, cursor, self.spans.len()));
        }
        if let Some((_, off, idx)) = best_gap {
            self.spans.insert(
                idx,
                Span {
                    unit_off: off,
                    units: need_units,
                    kind: SpanKind::Reserved,
                },
            );
            return Some(off);
        }

        // 2. Eviction path: slide a window over maximal unpinned segments separated by pinned
        //    spans, choosing the contiguous window with minimum `(max_last_used, evicted_units)`.
        //    This avoids scattering evictions across the slab when a large prefix arrives.
        let mut best_win: Option<(u64, usize, usize, usize, usize)> = None;
        // (max_last_used, evicted_units, win_start, first_span_idx, last_span_idx_incl)

        let mut seg_span_start = 0usize;
        let mut seg_unit_start = 0usize;
        let n = self.spans.len();
        let mut idx = 0usize;
        while idx <= n {
            let is_boundary = idx == n || self.spans[idx].is_pinned();
            if is_boundary {
                let seg_unit_end = if idx == n {
                    self.total_units
                } else {
                    self.spans[idx].unit_off
                };
                if seg_unit_end - seg_unit_start >= need_units && seg_span_start < idx {
                    for i in seg_span_start..idx {
                        let win_start = if i == seg_span_start {
                            seg_unit_start
                        } else {
                            self.spans[i - 1].end()
                        };
                        let mut max_lu = 0u64;
                        let mut evicted_units = 0usize;
                        for j in i..idx {
                            let lu = match self.spans[j].kind {
                                SpanKind::Cached { last_used, .. } => last_used,
                                _ => unreachable!("unpinned segment contains only Cached spans"),
                            };
                            max_lu = max_lu.max(lu);
                            evicted_units += self.spans[j].units;
                            let win_end = if j + 1 == idx {
                                seg_unit_end
                            } else {
                                self.spans[j + 1].unit_off
                            };
                            if win_end - win_start >= need_units {
                                let cand = (max_lu, evicted_units, win_start, i, j);
                                if best_win.is_none_or(|b| (cand.0, cand.1) < (b.0, b.1)) {
                                    best_win = Some(cand);
                                }
                                break;
                            }
                        }
                    }
                }
                if idx < n {
                    seg_unit_start = self.spans[idx].end();
                    seg_span_start = idx + 1;
                }
            }
            idx += 1;
        }

        let (_, _, win_start, first_i, last_j) = best_win?;
        let evicted = last_j - first_i + 1;
        self.spans.drain(first_i..=last_j);
        self.evictions += evicted as u64;
        self.spans.insert(
            first_i,
            Span {
                unit_off: win_start,
                units: need_units,
                kind: SpanKind::Reserved,
            },
        );
        Some(win_start)
    }

    fn cancel_reservation(&mut self, unit_off: usize) {
        if let Some(pos) = self
            .spans
            .iter()
            .position(|s| s.unit_off == unit_off && matches!(s.kind, SpanKind::Reserved))
        {
            self.spans.remove(pos);
        }
    }

    fn commit(&mut self, key: [u8; 32], state: Arc<PrefixState>) {
        let unit_off = state.unit_off;
        let keep_cached = self.retain_max_units > 0 && state.units <= self.retain_max_units;

        // If the same key was already cached at another offset, drop the stale copy.
        if keep_cached
            && let Some(old_idx) = self.spans.iter().position(|s| {
                s.unit_off != unit_off
                    && matches!(&s.kind, SpanKind::Cached { key: k, .. } if k == &key)
            })
        {
            self.spans.remove(old_idx);
        }

        let pos = self
            .spans
            .iter()
            .position(|s| s.unit_off == unit_off && matches!(s.kind, SpanKind::Reserved))
            .expect("commit called without active reservation");

        if keep_cached {
            let tick = self.next_tick();
            self.spans[pos].kind = SpanKind::Cached {
                key,
                state,
                last_used: tick,
            };
            self.enforce_retention_cap();
        } else {
            self.spans[pos].kind = SpanKind::Transient {
                state: Arc::downgrade(&state),
            };
        }
    }

    fn enforce_retention_cap(&mut self) {
        loop {
            let cached_units: usize = self
                .spans
                .iter()
                .filter(|s| matches!(s.kind, SpanKind::Cached { .. }))
                .map(|s| s.units)
                .sum();
            if cached_units <= self.retain_max_units {
                break;
            }
            let oldest = self
                .spans
                .iter()
                .enumerate()
                .filter_map(|(i, s)| match &s.kind {
                    SpanKind::Cached { last_used, .. } if !s.is_pinned() => Some((i, *last_used)),
                    _ => None,
                })
                .min_by_key(|&(_, lu)| lu);
            let Some((idx, _)) = oldest else {
                break;
            };
            self.spans.remove(idx);
            self.evictions += 1;
        }
    }

    /// Drops every unpinned cached entry and zeroes statistics (used after startup self-check).
    fn reset(&mut self) {
        self.reclaim_dead();
        self.spans
            .retain(|s| !matches!(s.kind, SpanKind::Cached { .. }) || s.is_pinned());
        self.hits = 0;
        self.misses = 0;
        self.evictions = 0;
    }

    fn stats(&self, unit_bytes: usize) -> CacheStats {
        let mut entries = 0usize;
        let mut used_units = 0usize;
        for s in &self.spans {
            if matches!(s.kind, SpanKind::Cached { .. }) {
                entries += 1;
                used_units += s.units;
            }
        }
        CacheStats {
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            entries,
            used_bytes: used_units * unit_bytes,
            max_bytes: self.retain_max_units * unit_bytes,
            pool_bytes: self.total_units * unit_bytes,
        }
    }
}

/// Pre-allocated unified GPU slab holding all live and cached [`PrefixState`]s (24 GDN layers +
/// 8 FullAttn KV layers together), with zero runtime `gpu::alloc` calls after startup.
pub struct PrefixPool {
    slab: ByteSlab,
    layout: PrefixLayout,
    alloc: SpanAllocator,
}

impl PrefixPool {
    /// Allocates one contiguous GPU slab of `pool_bytes` (rounded down to whole slab units).
    /// `retain_max_bytes` optionally caps how much of the slab may stay cached between batches
    /// (e.g., when `--prefix-cache-mb` is passed); live prefixes still lease from `pool_bytes`.
    pub fn new(
        stream: &Stream,
        cfg: &TextConfig,
        pool_bytes: usize,
        retain_max_bytes: Option<usize>,
    ) -> Result<Self> {
        let layout = PrefixLayout::from_config(cfg);
        let total_units = pool_bytes / layout.unit_bytes;
        if total_units == 0 {
            bail!(
                "prefix pool ({pool_bytes} B) is smaller than one {} B slab unit",
                layout.unit_bytes
            );
        }
        let actual_bytes = total_units * layout.unit_bytes;
        let retain_max_units = match retain_max_bytes {
            Some(b) => (b / layout.unit_bytes).min(total_units),
            None => total_units,
        };
        let slab = ByteSlab::alloc(stream, actual_bytes)?;
        Ok(Self {
            slab,
            layout,
            alloc: SpanAllocator::new(total_units, retain_max_units),
        })
    }

    pub fn compute_key(prefix_ids: &[u32], image_hashes: &[[u8; 32]]) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&(prefix_ids.len() as u64).to_le_bytes());
        hasher.update(bytemuck::cast_slice(prefix_ids));
        hasher.update(&(image_hashes.len() as u64).to_le_bytes());
        for h in image_hashes {
            hasher.update(h);
        }
        *hasher.finalize().as_bytes()
    }

    pub fn layout(&self) -> PrefixLayout {
        self.layout
    }

    pub fn pool_bytes(&self) -> usize {
        self.slab.len_bytes()
    }

    pub fn get(&mut self, key: &[u8; 32]) -> Option<Arc<PrefixState>> {
        self.alloc.get(key)
    }

    pub fn can_fit(&mut self, key: &[u8; 32], p_len: usize) -> bool {
        let need = self.layout.units_for(p_len);
        self.alloc.can_reserve(key, need)
    }

    /// Reserves a contiguous span for a `p_len`-token prefix, returning `(unit_off, units)`.
    pub fn reserve(&mut self, p_len: usize) -> Option<(usize, usize)> {
        let units = self.layout.units_for(p_len);
        self.alloc.reserve(units).map(|off| (off, units))
    }

    pub fn cancel_reservation(&mut self, unit_off: usize) {
        self.alloc.cancel_reservation(unit_off);
    }

    pub fn commit(&mut self, key: [u8; 32], state: Arc<PrefixState>) {
        self.alloc.commit(key, state);
    }

    pub fn reset(&mut self) {
        self.alloc.reset();
    }

    pub fn stats(&self) -> CacheStats {
        self.alloc.stats(self.layout.unit_bytes)
    }

    // ---- Typed GPU views into the pre-allocated slab ----

    pub fn gdn_recurrent_view(
        &self,
        state: &PrefixState,
        gdn_layer: usize,
    ) -> Result<DeviceView<'_, f32>> {
        self.gdn_recurrent_view_at(state.unit_off, gdn_layer)
    }

    pub fn gdn_recurrent_view_at(
        &self,
        unit_off: usize,
        gdn_layer: usize,
    ) -> Result<DeviceView<'_, f32>> {
        let off = self.layout.rec_byte_off(unit_off, gdn_layer);
        self.slab.view::<f32>(off, self.layout.rec_elems)
    }

    pub fn gdn_conv_view(
        &self,
        state: &PrefixState,
        gdn_layer: usize,
    ) -> Result<DeviceView<'_, bf16>> {
        self.gdn_conv_view_at(state.unit_off, gdn_layer)
    }

    pub fn gdn_conv_view_at(
        &self,
        unit_off: usize,
        gdn_layer: usize,
    ) -> Result<DeviceView<'_, bf16>> {
        let off = self.layout.conv_byte_off(unit_off, gdn_layer);
        self.slab.view::<bf16>(off, self.layout.conv_elems)
    }

    pub fn full_k_view(
        &self,
        state: &PrefixState,
        full_layer: usize,
    ) -> Result<DeviceView<'_, bf16>> {
        self.full_k_view_at(state.unit_off, state.prefix_len, full_layer)
    }

    pub fn full_v_view(
        &self,
        state: &PrefixState,
        full_layer: usize,
    ) -> Result<DeviceView<'_, bf16>> {
        self.full_v_view_at(state.unit_off, state.prefix_len, full_layer)
    }

    pub fn full_k_view_at(
        &self,
        unit_off: usize,
        p_len: usize,
        full_layer: usize,
    ) -> Result<DeviceView<'_, bf16>> {
        let (k_off, _) = self.layout.kv_byte_offs(unit_off, p_len, full_layer);
        self.slab
            .view::<bf16>(k_off, self.layout.kv_elems_per_tok * p_len)
    }

    pub fn full_v_view_at(
        &self,
        unit_off: usize,
        p_len: usize,
        full_layer: usize,
    ) -> Result<DeviceView<'_, bf16>> {
        let (_, v_off) = self.layout.kv_byte_offs(unit_off, p_len, full_layer);
        self.slab
            .view::<bf16>(v_off, self.layout.kv_elems_per_tok * p_len)
    }

    /// Element range (in `bf16`) for a GDN conv state inside `slab_mut_bf16()`.
    pub fn gdn_conv_range(&self, unit_off: usize, gdn_layer: usize) -> Range<usize> {
        let start = self.layout.conv_byte_off(unit_off, gdn_layer) / size_of::<bf16>();
        start..start + self.layout.conv_elems
    }

    /// Element range (in `f32`) for a GDN recurrent state inside `slab_mut_f32()`.
    pub fn gdn_rec_range(&self, unit_off: usize, gdn_layer: usize) -> Range<usize> {
        let start = self.layout.rec_byte_off(unit_off, gdn_layer) / size_of::<f32>();
        start..start + self.layout.rec_elems
    }

    /// Adjacent `(k_range, v_range)` (in `bf16`) for a full-attention layer inside `slab_mut_bf16()`.
    pub fn full_kv_ranges(
        &self,
        unit_off: usize,
        p_len: usize,
        full_layer: usize,
    ) -> (Range<usize>, Range<usize>) {
        let (k_off, v_off) = self.layout.kv_byte_offs(unit_off, p_len, full_layer);
        let elems = self.layout.kv_elems_per_tok * p_len;
        let ks = k_off / size_of::<bf16>();
        let vs = v_off / size_of::<bf16>();
        (ks..ks + elems, vs..vs + elems)
    }

    pub fn slab_mut_bf16(&mut self) -> Result<DeviceViewMut<'_, bf16>> {
        self.slab.as_mut::<bf16>()
    }

    pub fn slab_mut_f32(&mut self) -> Result<DeviceViewMut<'_, f32>> {
        self.slab.as_mut::<f32>()
    }

    /// Validates that `reservations` `(unit_off, units, p_len)` refer to pairwise disjoint active
    /// `Reserved` spans in this slab and packs all per-layer `(k, v, rec, conv)` device pointers
    /// into `dst` in one H2D transfer. Taking `&mut self` guarantees exclusive access to the slab
    /// while the returned [`PackedPtrs`] is alive.
    pub fn pack_reserved_ptrs<'pool, 'tbl>(
        &'pool mut self,
        reservations: &[(usize, usize, usize)],
        prefix_lens: &PrefixLens<'_>,
        stream: &Stream,
        dst: &'tbl mut DeviceBuf<u64>,
    ) -> Result<(PackedPtrs<'pool, 'tbl>, PrefillPtrSlots)> {
        let mut seen = HashSet::with_capacity(reservations.len());
        for &(unit_off, units, p_len) in reservations {
            if !seen.insert(unit_off) {
                bail!("duplicate reserved span unit_off {unit_off}");
            }
            let expected_units = self.layout.units_for(p_len);
            if units != expected_units {
                bail!(
                    "reserved span units {units} != layout units {expected_units} for p_len={p_len}"
                );
            }
            let is_reserved = self.alloc.spans.iter().any(|s| {
                s.unit_off == unit_off && s.units == units && matches!(s.kind, SpanKind::Reserved)
            });
            if !is_reserved {
                bail!("span ({unit_off}, {units}) is not an active reservation");
            }
        }
        let n_full = self.layout.n_full;
        let n_gdn = self.layout.n_gdn;
        let n_tables = 2 * n_full + 2 * n_gdn;
        let mut packer = PtrPacker::with_capacity(n_tables * reservations.len());
        let k_slots: Vec<_> = (0..n_full)
            .map(|fl| {
                let views: Vec<_> = reservations
                    .iter()
                    .map(|&(off, _, p_len)| self.full_k_view_at(off, p_len, fl))
                    .collect::<Result<_>>()?;
                packer.push_scaled(views, prefix_lens, self.layout.kv_elems_per_tok)
            })
            .collect::<Result<_>>()?;
        let v_slots: Vec<_> = (0..n_full)
            .map(|fl| {
                let views: Vec<_> = reservations
                    .iter()
                    .map(|&(off, _, p_len)| self.full_v_view_at(off, p_len, fl))
                    .collect::<Result<_>>()?;
                packer.push_scaled(views, prefix_lens, self.layout.kv_elems_per_tok)
            })
            .collect::<Result<_>>()?;
        let rec_slots: Vec<_> = (0..n_gdn)
            .map(|gl| {
                let views: Vec<_> = reservations
                    .iter()
                    .map(|&(off, _, _)| self.gdn_recurrent_view_at(off, gl))
                    .collect::<Result<_>>()?;
                packer.push_fixed(views, self.layout.rec_elems)
            })
            .collect::<Result<_>>()?;
        let conv_slots: Vec<_> = (0..n_gdn)
            .map(|gl| {
                let views: Vec<_> = reservations
                    .iter()
                    .map(|&(off, _, _)| self.gdn_conv_view_at(off, gl))
                    .collect::<Result<_>>()?;
                packer.push_fixed(views, self.layout.conv_elems)
            })
            .collect::<Result<_>>()?;
        let packed = packer.write_into(stream, dst)?;
        Ok((
            packed,
            PrefillPtrSlots {
                k_slots,
                v_slots,
                rec_slots,
                conv_slots,
            },
        ))
    }
}

/// Per-layer pointer slots returned by [`PrefixPool::pack_reserved_ptrs`].
pub struct PrefillPtrSlots {
    pub k_slots: Vec<PtrSlot<bf16>>,
    pub v_slots: Vec<PtrSlot<bf16>>,
    pub rec_slots: Vec<PtrSlot<f32>>,
    pub conv_slots: Vec<PtrSlot<bf16>>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(id: u8) -> [u8; 32] {
        [id; 32]
    }

    fn make_state(unit_off: usize, units: usize) -> Arc<PrefixState> {
        Arc::new(PrefixState {
            prefix_len: units,
            rope_delta: 0,
            unit_off,
            units,
        })
    }

    #[test]
    fn best_fit_and_contiguous_window_lru() {
        let mut a = SpanAllocator::new(100, 100);
        // Fill slab with 4 x 25-unit prefixes: [0..25]=k1, [25..50]=k2, [50..75]=k3, [75..100]=k4
        for id in 1..=4u8 {
            let off = a.reserve(25).unwrap();
            let s = make_state(off, 25);
            a.commit(key(id), s);
        }
        // Touch k1 and k4 so [k2, k3] (25..75) is the coldest contiguous 50-unit window.
        assert!(a.get(&key(1)).is_some());
        assert!(a.get(&key(4)).is_some());

        let off = a.reserve(50).unwrap();
        assert_eq!(off, 25, "should evict coldest contiguous window [k2, k3]");
        a.commit(key(5), make_state(off, 50));
        assert!(a.contains(&key(1)));
        assert!(!a.contains(&key(2)));
        assert!(!a.contains(&key(3)));
        assert!(a.contains(&key(4)));
        assert!(a.contains(&key(5)));
        assert_eq!(a.stats(1).evictions, 2);
    }

    #[test]
    fn pinned_middle_blocks_until_released() {
        let mut a = SpanAllocator::new(100, 100);
        let mut holds = Vec::new();
        for id in 1..=3u8 {
            let off = a.reserve(30).unwrap();
            let s = make_state(off, 30);
            a.commit(key(id), s.clone());
            holds.push(s);
        }
        // Release k1 (0..30) and k3 (60..90), keep k2 (30..60) pinned!
        let _pin_k2 = holds.remove(1);
        drop(holds);

        // Largest unpinned contiguous segment is 40 units (60..100), so 60 won't fit yet.
        assert!(!a.can_reserve(&key(9), 60));
        assert!(a.reserve(60).is_none());

        // Dropping the pin unblocks the entire 100-unit slab.
        drop(_pin_k2);
        assert!(a.can_reserve(&key(9), 60));
        let off = a.reserve(60).unwrap();
        a.commit(key(9), make_state(off, 60));
        assert!(a.contains(&key(9)));
    }

    #[test]
    fn transient_lease_reclaims_when_caching_disabled() {
        let mut a = SpanAllocator::new(100, 0); // --prefix-cache-mb 0
        let off = a.reserve(80).unwrap();
        let s = make_state(off, 80);
        a.commit(key(1), s.clone());
        assert_eq!(a.stats(1).entries, 0);
        assert!(!a.can_reserve(&key(2), 50), "live transient span is pinned");
        drop(s);
        assert!(
            a.can_reserve(&key(2), 80),
            "dropped transient span reclaims"
        );
        let off2 = a.reserve(80).unwrap();
        assert_eq!(off2, 0);
    }
}
