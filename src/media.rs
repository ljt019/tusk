use crate::config::ImageProcessorConfig;
use crate::schema::MediaItem;
use anyhow::{Context, Result, bail};
use base64::Engine as _;
use image::DynamicImage;
use std::fmt;
use std::io::Read as _;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tracing::warn;

/// Largest accepted image width or height, in pixels. Every image is resized to the vision
/// tower's budget anyway; this stops a small file from decoding into a huge pixel buffer.
pub const MAX_IMAGE_SIDE: u32 = 8192;
const MAX_REDIRECTS: usize = 5;

type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// Where images may be loaded from, and how large they may be.
#[derive(Debug, Clone)]
pub struct MediaPolicy {
    /// Root directory for relative local `path` items.
    pub media_root: Option<PathBuf>,
    /// Allow local `path` items outside `media_root`.
    pub allow_local_paths: bool,
    /// Allow fetching `http(s)` image URLs. Only public addresses are ever contacted.
    pub allow_remote: bool,
    /// Maximum encoded size of one image (URL download or base64 payload).
    pub max_image_bytes: usize,
    /// Test-only: permit loopback/private destinations so tests can use a local server.
    pub(crate) allow_private_addrs: bool,
}

/// Result of preprocessing one image identically to `Qwen2VLImageProcessor`.
#[derive(Debug, Clone)]
pub struct PreprocessedImage {
    /// Flat patch tensor `[grid_h * grid_w, 3 * temporal_patch_size * patch_size * patch_size]` (1536),
    /// ordered in 2x2 spatial-merge blocks matching `image_processing_qwen2_vl.py:patchify`.
    pub pixel_values: Vec<f32>,
    /// `(t=1, grid_h, grid_w)`
    pub grid_thw: [usize; 3],
    /// Number of merged LLM vision tokens `(grid_h / merge_size) * (grid_w / merge_size)`.
    pub num_llm_tokens: usize,
    /// BLAKE3 digest of raw encoded image bytes for prefix caching.
    pub content_hash: [u8; 32],
}

/// Precomputed vision geometry for a batch of images in one request (matching `transformers/vision_utils.py`).
#[derive(Debug, Clone)]
pub struct VisionBatchMeta {
    pub total_patches: usize,
    pub total_llm_tokens: usize,
    /// Concatenated `pixel_values` `[total_patches, 1536]`.
    pub pixel_values: Vec<f32>,
    /// `cu_seqlens` `[num_frames + 1]` (i32) for bidirectional varlen vision attention.
    pub cu_seqlens: Vec<i32>,
    pub max_seqlen: usize,
    /// `[total_patches, 2]` (i32) — `(h, w)` patch coordinates in 2x2 merge-block order for 2D axial RoPE.
    pub vision_pos_ids: Vec<i32>,
    /// `[total_patches, 4]` (i32) — 4 bilinear tap indices into `48x48` `pos_embed`.
    pub interp_indices: Vec<i32>,
    /// `[total_patches, 4]` (f32) — 4 bilinear tap weights (`align_corners=True`).
    pub interp_weights: Vec<f32>,
    /// Per-image `(t, grid_h, grid_w)`.
    pub grids: Vec<[usize; 3]>,
}

/// Python-exact half-to-even rounding (`round(x)`).
fn round_half_to_even(x: f64) -> i64 {
    let f = x.floor();
    let frac = x - f;
    if frac < 0.5 {
        f as i64
    } else if frac > 0.5 {
        (f + 1.0) as i64
    } else {
        let fi = f as i64;
        if fi % 2 == 0 { fi } else { fi + 1 }
    }
}

/// Exact port of `transformers.models.qwen2_vl.image_processing_qwen2_vl.smart_resize`.
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize)> {
    let h = height as f64;
    let w = width as f64;
    let ratio = h.max(w) / h.min(w);
    if ratio > 200.0 {
        bail!("absolute aspect ratio must be smaller than 200, got {ratio:.2}");
    }
    let f = factor as f64;
    let mut h_bar = (round_half_to_even(h / f) as usize).max(1) * factor;
    let mut w_bar = (round_half_to_even(w / f) as usize).max(1) * factor;

    if h_bar * w_bar > max_pixels {
        let beta = ((h * w) / (max_pixels as f64)).sqrt();
        h_bar = (((h / beta / f).floor() as usize) * factor).max(factor);
        w_bar = (((w / beta / f).floor() as usize) * factor).max(factor);
    } else if h_bar * w_bar < min_pixels {
        let beta = ((min_pixels as f64) / (h * w)).sqrt();
        h_bar = ((h * beta / f).ceil() as usize) * factor;
        w_bar = ((w * beta / f).ceil() as usize) * factor;
    }
    Ok((h_bar, w_bar))
}

/// Keys bicubic kernel with `a = -0.5` (matches Pillow `BICUBIC` / torchvision `BICUBIC(antialias=True)`).
#[inline]
fn bicubic_kernel(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 1.0 {
        ((1.5 * ax - 2.5) * ax) * ax + 1.0
    } else if ax < 2.0 {
        ((-0.5 * ax + 2.5) * ax - 4.0) * ax + 2.0
    } else {
        0.0
    }
}

/// High-precision separable antialiased bicubic resize matching Pillow's `Image.BICUBIC`
/// (`a = -0.5`, support scaled by downsample ratio, half-pixel center alignment).
fn resize_rgb_bicubic(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<f32> {
    if src_w == dst_w && src_h == dst_h {
        return src.iter().map(|&b| b as f32).collect();
    }

    // Horizontal pass: [src_h, dst_w, 3]
    let mut tmp = vec![0.0f32; src_h * dst_w * 3];
    let scale_x = (src_w as f64) / (dst_w as f64);
    let filter_scale_x = scale_x.max(1.0);
    let support_x = 2.0 * filter_scale_x;

    let mut x_taps: Vec<(usize, Vec<(usize, f32)>)> = Vec::with_capacity(dst_w);
    for dx in 0..dst_w {
        let center = (dx as f64 + 0.5) * scale_x - 0.5;
        let left = (center - support_x).ceil() as isize;
        let right = (center + support_x).floor() as isize;
        let mut wsum = 0.0f64;
        let mut weights = Vec::with_capacity((right - left + 1).max(1) as usize);
        for sx in left..=right {
            let clamped = sx.clamp(0, (src_w - 1) as isize) as usize;
            let w = bicubic_kernel((sx as f64 - center) / filter_scale_x);
            if w != 0.0 {
                weights.push((clamped, w));
                wsum += w;
            }
        }
        let inv = if wsum != 0.0 { 1.0 / wsum } else { 1.0 };
        let norm_w: Vec<(usize, f32)> = weights
            .into_iter()
            .map(|(i, w)| (i, (w * inv) as f32))
            .collect();
        x_taps.push((dx, norm_w));
    }

    for y in 0..src_h {
        let row_in = &src[y * src_w * 3..(y + 1) * src_w * 3];
        let row_out = &mut tmp[y * dst_w * 3..(y + 1) * dst_w * 3];
        for (dx, taps) in &x_taps {
            let mut r = 0.0f32;
            let mut g = 0.0f32;
            let mut b = 0.0f32;
            for &(sx, w) in taps {
                let off = sx * 3;
                r += row_in[off] as f32 * w;
                g += row_in[off + 1] as f32 * w;
                b += row_in[off + 2] as f32 * w;
            }
            let out_off = dx * 3;
            row_out[out_off] = r;
            row_out[out_off + 1] = g;
            row_out[out_off + 2] = b;
        }
    }

    // Vertical pass: [dst_h, dst_w, 3]
    let mut dst = vec![0.0f32; dst_h * dst_w * 3];
    let scale_y = (src_h as f64) / (dst_h as f64);
    let filter_scale_y = scale_y.max(1.0);
    let support_y = 2.0 * filter_scale_y;

    for dy in 0..dst_h {
        let center = (dy as f64 + 0.5) * scale_y - 0.5;
        let top = (center - support_y).ceil() as isize;
        let bot = (center + support_y).floor() as isize;
        let mut wsum = 0.0f64;
        let mut weights = Vec::with_capacity((bot - top + 1).max(1) as usize);
        for sy in top..=bot {
            let clamped = sy.clamp(0, (src_h - 1) as isize) as usize;
            let w = bicubic_kernel((sy as f64 - center) / filter_scale_y);
            if w != 0.0 {
                weights.push((clamped, w));
                wsum += w;
            }
        }
        let inv = if wsum != 0.0 { 1.0 / wsum } else { 1.0 };
        let row_out = &mut dst[dy * dst_w * 3..(dy + 1) * dst_w * 3];
        for (sy, w64) in weights {
            let w = (w64 * inv) as f32;
            let row_in = &tmp[sy * dst_w * 3..(sy + 1) * dst_w * 3];
            for i in 0..dst_w * 3 {
                row_out[i] += row_in[i] * w;
            }
        }
        for v in row_out.iter_mut() {
            *v = v.clamp(0.0, 255.0);
        }
    }

    dst
}

fn decode_base64_data(s: &str, max_bytes: usize) -> Result<Vec<u8>> {
    let payload = if let Some(rest) = s.strip_prefix("data:") {
        rest.split_once(',')
            .map(|(_, b)| b)
            .context("malformed data: URI (missing comma)")?
    } else {
        s
    }
    .trim();
    // 4 base64 characters encode 3 bytes; reject clearly oversized payloads before decoding.
    if payload.len() / 4 * 3 > max_bytes + 2 {
        bail!("image data exceeds the {max_bytes}-byte limit");
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(payload)
        .context("failed to base64 decode image data")?;
    if bytes.len() > max_bytes {
        bail!("image data exceeds the {max_bytes}-byte limit");
    }
    Ok(bytes)
}

/// A URL or DNS answer that points at a non-public address.
#[derive(Debug)]
struct BlockedAddress(IpAddr);

impl fmt::Display for BlockedAddress {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} is not a public address", self.0)
    }
}

impl std::error::Error for BlockedAddress {}

fn is_public_v4(ip: Ipv4Addr) -> bool {
    let [a, b, c, _] = ip.octets();
    !(a == 0 // "this network"
        || a == 10 // private
        || a == 127 // loopback
        || (a == 100 && (b & 0xc0) == 64) // 100.64.0.0/10 carrier-grade NAT
        || (a == 169 && b == 254) // link-local, including cloud metadata endpoints
        || (a == 172 && (b & 0xf0) == 16) // private
        || (a == 192 && b == 0 && (c == 0 || c == 2)) // IETF protocol assignments, TEST-NET-1
        || (a == 192 && b == 168) // private
        || (a == 198 && (b & 0xfe) == 18) // benchmarking
        || (a == 198 && b == 51 && c == 100) // TEST-NET-2
        || (a == 203 && b == 0 && c == 113) // TEST-NET-3
        || a >= 224) // multicast, reserved, broadcast
}

fn embedded_v4(seg: &[u16; 8], hi: usize) -> Ipv4Addr {
    let [a, b] = seg[hi].to_be_bytes();
    let [c, d] = seg[hi + 1].to_be_bytes();
    Ipv4Addr::new(a, b, c, d)
}

fn is_public_v6(ip: Ipv6Addr) -> bool {
    if let Some(v4) = ip.to_ipv4_mapped() {
        return is_public_v4(v4);
    }
    let seg = ip.segments();
    if seg[0] == 0x0064 && seg[1] == 0xff9b && seg[2..6] == [0; 4] {
        return is_public_v4(embedded_v4(&seg, 6)); // NAT64 64:ff9b::/96
    }
    if seg[0] == 0x2002 {
        return is_public_v4(embedded_v4(&seg, 1)); // 6to4 2002::/16
    }
    !(ip.is_unspecified()
        || ip.is_loopback()
        || ip.is_multicast()
        || seg[..6] == [0; 6] // deprecated IPv4-compatible ::a.b.c.d
        || (seg[0] & 0xfe00) == 0xfc00 // unique local fc00::/7
        || (seg[0] & 0xffc0) == 0xfe80 // link-local fe80::/10
        || (seg[0] & 0xffc0) == 0xfec0 // site-local fec0::/10
        || (seg[0] == 0x2001 && seg[1] == 0) // Teredo 2001::/32
        || (seg[0] == 0x2001 && seg[1] == 0x0db8)) // documentation
}

/// Whether `ip` is a globally routable address the server may contact for a remote image.
pub(crate) fn is_public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_public_v4(v4),
        IpAddr::V6(v6) => is_public_v6(v6),
    }
}

/// Checks the scheme, and the host when it is a literal IP (those never reach the resolver).
fn check_url(url: &reqwest::Url, allow_private: bool) -> std::result::Result<(), BoxError> {
    if !matches!(url.scheme(), "http" | "https") {
        return Err(format!("unsupported URL scheme {:?}", url.scheme()).into());
    }
    let host = url.host_str().ok_or("URL has no host")?;
    let bare = host.trim_start_matches('[').trim_end_matches(']');
    if let Ok(ip) = bare.parse::<IpAddr>()
        && !allow_private
        && !is_public_ip(ip)
    {
        return Err(Box::new(BlockedAddress(ip)));
    }
    Ok(())
}

/// DNS resolver that refuses names resolving to any non-public address. reqwest connects only
/// to the addresses returned here, so a name cannot pass the check and then connect elsewhere.
struct PublicOnlyResolver {
    allow_private: bool,
}

impl reqwest::dns::Resolve for PublicOnlyResolver {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        let allow_private = self.allow_private;
        let host = name.as_str().to_owned();
        Box::pin(async move {
            let addrs: Vec<SocketAddr> =
                tokio::net::lookup_host((host.as_str(), 0)).await?.collect();
            if !allow_private && let Some(bad) = addrs.iter().find(|a| !is_public_ip(a.ip())) {
                return Err(Box::new(BlockedAddress(bad.ip())) as BoxError);
            }
            Ok(Box::new(addrs.into_iter()) as reqwest::dns::Addrs)
        })
    }
}

fn find_blocked<'a>(mut err: &'a (dyn std::error::Error + 'static)) -> Option<&'a BlockedAddress> {
    loop {
        if let Some(b) = err.downcast_ref::<BlockedAddress>() {
            return Some(b);
        }
        err = err.source()?;
    }
}

fn fetch_image_url(u: &str, policy: &MediaPolicy) -> Result<Vec<u8>> {
    if !policy.allow_remote {
        bail!(
            "remote image URLs are disabled on this server (start it with --allow-remote-media); \
             send the image as base64 `data` or a data: URI instead"
        );
    }
    let url = reqwest::Url::parse(u).with_context(|| format!("invalid image URL {u:?}"))?;
    let allow_private = policy.allow_private_addrs;
    if let Err(e) = check_url(&url, allow_private) {
        bail!("image URL {u} rejected: {e}");
    }
    let redirects = reqwest::redirect::Policy::custom(move |attempt| {
        if attempt.previous().len() >= MAX_REDIRECTS {
            return attempt.error("too many redirects");
        }
        match check_url(attempt.url(), allow_private) {
            Ok(()) => attempt.follow(),
            Err(e) => attempt.error(e),
        }
    });
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(20))
        .connect_timeout(Duration::from_secs(5))
        .user_agent("tusk")
        // A proxy would resolve names itself, bypassing the resolver check.
        .no_proxy()
        .redirect(redirects)
        .dns_resolver(Arc::new(PublicOnlyResolver { allow_private }))
        .build()?;

    // Fetch failures are logged in full but reported generically, so callers cannot use
    // error details to probe the network.
    let resp = match client.get(url).send() {
        Ok(r) => r,
        Err(e) => {
            if let Some(b) = find_blocked(&e) {
                bail!("image URL {u} rejected: {b}");
            }
            warn!("fetching image URL {u} failed: {e:?}");
            bail!("failed to fetch image URL {u}");
        }
    };
    if !resp.status().is_success() {
        bail!("HTTP {} fetching image URL {u}", resp.status());
    }
    let max = policy.max_image_bytes;
    if resp.content_length().is_some_and(|len| len > max as u64) {
        bail!("image at {u} exceeds the {max}-byte limit");
    }
    // Bounded read: also covers chunked responses and a missing or wrong Content-Length.
    let mut buf = Vec::new();
    if let Err(e) = resp.take(max as u64 + 1).read_to_end(&mut buf) {
        warn!("reading image URL {u} failed: {e:?}");
        bail!("failed to fetch image URL {u}");
    }
    if buf.len() > max {
        bail!("image at {u} exceeds the {max}-byte limit");
    }
    Ok(buf)
}

pub fn load_image_bytes(item: &MediaItem, policy: &MediaPolicy) -> Result<Vec<u8>> {
    match item {
        MediaItem::Video { .. } => {
            bail!("video inputs are not yet supported in tusk v1 (use images)")
        }
        MediaItem::Image { path, url, data } => {
            if let Some(d) = data {
                return decode_base64_data(d, policy.max_image_bytes);
            }
            if let Some(u) = url {
                if u.starts_with("data:") {
                    return decode_base64_data(u, policy.max_image_bytes);
                }
                if u.starts_with("http://") || u.starts_with("https://") {
                    return fetch_image_url(u, policy);
                }
                bail!("unsupported image url scheme: {u:?}");
            }
            if let Some(p_str) = path {
                if !policy.allow_local_paths {
                    bail!("local paths are disabled on this server; pass a URL or base64 data");
                }
                let raw_p = Path::new(p_str);
                let resolved = if let Some(root) = policy.media_root.as_deref() {
                    let base = std::fs::canonicalize(root)?;
                    let full = if raw_p.is_absolute() {
                        raw_p.to_path_buf()
                    } else {
                        base.join(raw_p)
                    };
                    let canon = std::fs::canonicalize(&full)
                        .with_context(|| format!("image path not found: {}", full.display()))?;
                    if !canon.starts_with(&base) {
                        bail!("path {p_str:?} escapes media_root {}", base.display());
                    }
                    canon
                } else {
                    raw_p.to_path_buf()
                };
                return std::fs::read(&resolved)
                    .with_context(|| format!("failed to read image {}", resolved.display()));
            }
            bail!("image media item requires one of data, url, or path")
        }
    }
}

/// Decodes, resizes, normalizes, and patchifies an RGB image identically to `Qwen2VLImageProcessor`.
pub fn preprocess_image_bytes(
    raw_bytes: &[u8],
    cfg: &ImageProcessorConfig,
) -> Result<PreprocessedImage> {
    let content_hash = *blake3::hash(raw_bytes).as_bytes();
    let mut reader = image::ImageReader::new(std::io::Cursor::new(raw_bytes))
        .with_guessed_format()
        .context("failed to read image bytes")?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_IMAGE_SIDE);
    limits.max_image_height = Some(MAX_IMAGE_SIDE);
    reader.limits(limits);
    let img: DynamicImage = reader.decode().with_context(|| {
        format!(
            "failed to decode image bytes (supported: png/jpeg/webp/gif/bmp, \
             at most {MAX_IMAGE_SIDE}x{MAX_IMAGE_SIDE} pixels)"
        )
    })?;
    let rgb = img.to_rgb8();
    let (src_w, src_h) = (rgb.width() as usize, rgb.height() as usize);

    let factor = cfg.patch_size * cfg.merge_size;
    let (dst_h, dst_w) = smart_resize(
        src_h,
        src_w,
        factor,
        cfg.size.shortest_edge,
        cfg.size.longest_edge,
    )?;

    let resized = resize_rgb_bicubic(rgb.as_raw(), src_w, src_h, dst_w, dst_h);

    let ps = cfg.patch_size;
    let ms = cfg.merge_size;
    let tp = cfg.temporal_patch_size;
    let grid_h = dst_h / ps;
    let grid_w = dst_w / ps;
    let blocks_h = grid_h / ms;
    let blocks_w = grid_w / ms;
    let patch_dim = 3 * tp * ps * ps;
    let num_patches = grid_h * grid_w;

    // Rescale (1/255) & normalize, then pack in exact Qwen2VL spatial-merge block order:
    // [grid_h/ms, grid_w/ms, ms_h, ms_w, C=3, T=tp, ph=ps, pw=ps]
    let mut pixel_values = vec![0.0f32; num_patches * patch_dim];
    let inv_255 = 1.0f32 / 255.0f32;
    let mut patch_idx = 0usize;

    for bh in 0..blocks_h {
        for bw in 0..blocks_w {
            for mh in 0..ms {
                for mw in 0..ms {
                    let y0 = (bh * ms + mh) * ps;
                    let x0 = (bw * ms + mw) * ps;
                    let out_base = patch_idx * patch_dim;
                    for c in 0..3usize {
                        let mean = cfg.image_mean[c];
                        let inv_std = 1.0f32 / cfg.image_std[c];
                        for t in 0..tp {
                            let ct_off = out_base + (c * tp + t) * (ps * ps);
                            for py in 0..ps {
                                let row_off = (y0 + py) * dst_w * 3;
                                for px in 0..ps {
                                    let val = resized[row_off + (x0 + px) * 3 + c];
                                    pixel_values[ct_off + py * ps + px] =
                                        (val * inv_255 - mean) * inv_std;
                                }
                            }
                        }
                    }
                    patch_idx += 1;
                }
            }
        }
    }

    Ok(PreprocessedImage {
        pixel_values,
        grid_thw: [1, grid_h, grid_w],
        num_llm_tokens: blocks_h * blocks_w,
        content_hash,
    })
}

/// Builds packed vision metadata (`cu_seqlens`, `vision_pos_ids`, bilinear `pos_embed` interpolation
/// indices & weights) identically to `transformers/vision_utils.py`.
pub fn build_vision_batch_meta(
    images: &[PreprocessedImage],
    spatial_merge_size: usize,
    num_grid_per_side: usize,
) -> VisionBatchMeta {
    let total_patches: usize = images
        .iter()
        .map(|im| im.grid_thw[0] * im.grid_thw[1] * im.grid_thw[2])
        .sum();
    let total_llm_tokens: usize = images.iter().map(|im| im.num_llm_tokens).sum();
    let patch_dim = images
        .first()
        .map(|im| im.pixel_values.len() / (im.grid_thw[0] * im.grid_thw[1] * im.grid_thw[2]))
        .unwrap_or(1536);

    let mut pixel_values = Vec::with_capacity(total_patches * patch_dim);
    let mut cu_seqlens = vec![0i32];
    let mut max_seqlen = 0usize;
    let mut vision_pos_ids = Vec::with_capacity(total_patches * 2);
    let mut interp_indices = Vec::with_capacity(total_patches * 4);
    let mut interp_weights = Vec::with_capacity(total_patches * 4);
    let mut grids = Vec::with_capacity(images.len());

    let side = num_grid_per_side;
    let side_m1 = (side - 1) as f32;
    let ms = spatial_merge_size;

    for im in images {
        let [t, h, w] = im.grid_thw;
        grids.push(im.grid_thw);
        pixel_values.extend_from_slice(&im.pixel_values);

        let frame_len = h * w;
        max_seqlen = max_seqlen.max(frame_len);
        for _ in 0..t {
            let last = *cu_seqlens.last().unwrap();
            cu_seqlens.push(last + frame_len as i32);
        }

        let blocks_h = h / ms;
        let blocks_w = w / ms;
        let h_denom = ((h as isize - 1).max(1)) as f32;
        let w_denom = ((w as isize - 1).max(1)) as f32;

        for _ in 0..t {
            for bh in 0..blocks_h {
                for bw in 0..blocks_w {
                    for mh in 0..ms {
                        for mw in 0..ms {
                            let row = bh * ms + mh;
                            let col = bw * ms + mw;
                            vision_pos_ids.push(row as i32);
                            vision_pos_ids.push(col as i32);

                            // Bilinear align_corners=True into [side, side]
                            let src_h = (row as f32) * side_m1 / h_denom;
                            let h0 = src_h.floor() as isize;
                            let h1 = (h0 + 1).clamp(0, (side - 1) as isize);
                            let h0c = h0.clamp(0, (side - 1) as isize);
                            let dh = src_h - (h0 as f32);
                            let wh0 = (1.0f32 - dh).max(0.0);
                            let wh1 = (1.0f32 - (src_h - (h0 as f32 + 1.0)).abs()).max(0.0);

                            let src_w = (col as f32) * side_m1 / w_denom;
                            let w0 = src_w.floor() as isize;
                            let w1 = (w0 + 1).clamp(0, (side - 1) as isize);
                            let w0c = w0.clamp(0, (side - 1) as isize);
                            let dw = src_w - (w0 as f32);
                            let ww0 = (1.0f32 - dw).max(0.0);
                            let ww1 = (1.0f32 - (src_w - (w0 as f32 + 1.0)).abs()).max(0.0);

                            let side_i = side as i32;
                            interp_indices.push(h0c as i32 * side_i + w0c as i32);
                            interp_indices.push(h0c as i32 * side_i + w1 as i32);
                            interp_indices.push(h1 as i32 * side_i + w0c as i32);
                            interp_indices.push(h1 as i32 * side_i + w1 as i32);

                            interp_weights.push(wh0 * ww0);
                            interp_weights.push(wh0 * ww1);
                            interp_weights.push(wh1 * ww0);
                            interp_weights.push(wh1 * ww1);
                        }
                    }
                }
            }
        }
    }

    VisionBatchMeta {
        total_patches,
        total_llm_tokens,
        pixel_values,
        cu_seqlens,
        max_seqlen,
        vision_pos_ids,
        interp_indices,
        interp_weights,
        grids,
    }
}

/// Exact port of `Qwen3_5Model.get_rope_index` (`modeling_qwen3_5.py:1368-1459`) for a single prefix.
/// Returns `(pos_t, pos_h, pos_w)` each of length `P = mm_token_type_ids.len()`, plus `mrope_delta`.
pub fn compute_prefix_mrope_positions(
    mm_token_type_ids: &[i32],
    image_grids: &[[usize; 3]],
    spatial_merge_size: usize,
) -> Result<(Vec<i32>, Vec<i32>, Vec<i32>, i32)> {
    let p_len = mm_token_type_ids.len();
    let mut pos_t = Vec::with_capacity(p_len);
    let mut pos_h = Vec::with_capacity(p_len);
    let mut pos_w = Vec::with_capacity(p_len);

    if image_grids.is_empty() {
        for i in 0..p_len as i32 {
            pos_t.push(i);
            pos_h.push(i);
            pos_w.push(i);
        }
        return Ok((pos_t, pos_h, pos_w, 0));
    }

    let mut current_pos: i32 = 0;
    let mut img_iter = image_grids.iter();
    let mut idx = 0usize;

    while idx < p_len {
        let mod_type = mm_token_type_ids[idx];
        let start = idx;
        while idx < p_len && mm_token_type_ids[idx] == mod_type {
            idx += 1;
        }
        let span = idx - start;

        if mod_type == 0 {
            for d in 0..span as i32 {
                let p = current_pos + d;
                pos_t.push(p);
                pos_h.push(p);
                pos_w.push(p);
            }
            current_pos += span as i32;
        } else if mod_type == 1 {
            // Note: multiple adjacent images without text between them are still grouped by `itertools.groupby`,
            // Wait: in Qwen3.5 prompts every image is wrapped in `<|vision_start|>` (text=0) and `<|vision_end|>` (text=0),
            // so each contiguous run of `1`s corresponds to exactly one image!
            let grid = img_iter
                .next()
                .context("more image runs in mm_token_type_ids than image_grids")?;
            let llm_t = grid[0];
            let llm_h = grid[1] / spatial_merge_size;
            let llm_w = grid[2] / spatial_merge_size;
            if llm_t * llm_h * llm_w != span {
                bail!(
                    "image token run len {span} != grid {grid:?} merged ({llm_t}*{llm_h}*{llm_w})"
                );
            }
            for it in 0..llm_t as i32 {
                for ih in 0..llm_h as i32 {
                    for iw in 0..llm_w as i32 {
                        pos_t.push(current_pos + it);
                        pos_h.push(current_pos + ih);
                        pos_w.push(current_pos + iw);
                    }
                }
            }
            current_pos += (llm_h.max(llm_w)) as i32;
        } else {
            bail!("unsupported mm_token_type_id {mod_type}");
        }
    }

    let max_pos = pos_t
        .iter()
        .chain(pos_h.iter())
        .chain(pos_w.iter())
        .copied()
        .max()
        .unwrap_or(0);
    let delta = max_pos + 1 - (p_len as i32);
    Ok((pos_t, pos_h, pos_w, delta))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_smart_resize_matches_qwen2vl() {
        // 320x240 with factor=32, min=65536, max=16777216
        let (h, w) = smart_resize(240, 320, 32, 65536, 16777216).unwrap();
        assert_eq!(h % 32, 0);
        assert_eq!(w % 32, 0);
        assert!(h * w >= 65536);
        assert_eq!((h, w), (256, 320));
    }

    #[test]
    fn test_mrope_positions_single_image() {
        // 2 text tokens, 6 image tokens (grid [1, 4, 6] -> merged 2x3=6), 2 text tokens
        let mm_types = [0, 0, 1, 1, 1, 1, 1, 1, 0, 0];
        let grids = [[1, 4, 6]];
        let (pt, ph, pw, delta) = compute_prefix_mrope_positions(&mm_types, &grids, 2).unwrap();
        assert_eq!(pt, vec![0, 1, 2, 2, 2, 2, 2, 2, 5, 6]);
        assert_eq!(ph, vec![0, 1, 2, 2, 2, 3, 3, 3, 5, 6]);
        assert_eq!(pw, vec![0, 1, 2, 3, 4, 2, 3, 4, 5, 6]);
        // max_pos = 6, P = 10 -> delta = 6 + 1 - 10 = -3
        assert_eq!(delta, -3);
    }

    fn remote_policy(max_image_bytes: usize, allow_private_addrs: bool) -> MediaPolicy {
        MediaPolicy {
            media_root: None,
            allow_local_paths: false,
            allow_remote: true,
            max_image_bytes,
            allow_private_addrs,
        }
    }

    fn url_item(url: &str) -> MediaItem {
        MediaItem::Image {
            path: None,
            url: Some(url.to_string()),
            data: None,
        }
    }

    /// Serves one canned HTTP response on loopback and returns its URL.
    fn serve_once(response: Vec<u8>) -> String {
        use std::io::Write;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            if let Ok((mut sock, _)) = listener.accept() {
                let mut req = [0u8; 4096];
                let _ = sock.read(&mut req);
                let _ = sock.write_all(&response);
            }
        });
        format!("http://{addr}/img")
    }

    fn err_text(r: Result<Vec<u8>>) -> String {
        format!("{:#}", r.expect_err("expected an error"))
    }

    #[test]
    fn test_public_ip_classification() {
        let blocked = [
            "0.0.0.0",
            "10.1.2.3",
            "100.64.0.1",
            "127.0.0.1",
            "169.254.169.254",
            "172.16.0.1",
            "172.31.255.255",
            "192.0.2.1",
            "192.168.1.1",
            "198.18.0.1",
            "224.0.0.1",
            "255.255.255.255",
            "::",
            "::1",
            "::ffff:127.0.0.1",
            "::ffff:169.254.169.254",
            "::127.0.0.1",
            "64:ff9b::a9fe:a9fe",
            "2002:7f00:1::",
            "fc00::1",
            "fd12:3456::1",
            "fe80::1",
            "ff02::1",
            "2001::1",
            "2001:db8::1",
        ];
        for ip in blocked {
            assert!(!is_public_ip(ip.parse().unwrap()), "{ip} should be blocked");
        }
        let public = [
            "1.1.1.1",
            "8.8.8.8",
            "172.32.0.1",
            "100.128.0.1",
            "::ffff:8.8.8.8",
            "64:ff9b::808:808",
            "2606:4700::1111",
        ];
        for ip in public {
            assert!(is_public_ip(ip.parse().unwrap()), "{ip} should be allowed");
        }
    }

    #[test]
    fn test_remote_urls_disabled_by_default() {
        let mut policy = remote_policy(1024, true);
        policy.allow_remote = false;
        let err = err_text(load_image_bytes(
            &url_item("https://example.com/a.png"),
            &policy,
        ));
        assert!(err.contains("--allow-remote-media"), "{err}");
    }

    #[test]
    fn test_literal_private_ip_rejected_without_connecting() {
        let policy = remote_policy(1024, false);
        for url in [
            "http://127.0.0.1:9/a.png",
            "http://169.254.169.254/latest/meta-data/",
            "http://[::1]:9/a.png",
            "http://[::ffff:10.0.0.1]/a.png",
            "http://2130706433/a.png", // 127.0.0.1 written as an integer
        ] {
            let err = err_text(load_image_bytes(&url_item(url), &policy));
            assert!(err.contains("not a public address"), "{url}: {err}");
        }
    }

    #[test]
    fn test_hostname_resolving_to_loopback_rejected() {
        let policy = remote_policy(1024, false);
        let err = err_text(load_image_bytes(
            &url_item("http://localhost:9/a.png"),
            &policy,
        ));
        assert!(err.contains("not a public address"), "{err}");
    }

    #[test]
    fn test_download_within_limit() {
        let body = vec![7u8; 1000];
        let mut resp =
            format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", body.len()).into_bytes();
        resp.extend_from_slice(&body);
        let url = serve_once(resp);
        let got = load_image_bytes(&url_item(&url), &remote_policy(1024, true)).unwrap();
        assert_eq!(got, body);
    }

    #[test]
    fn test_download_rejected_by_content_length() {
        let url = serve_once(b"HTTP/1.1 200 OK\r\nContent-Length: 999999999\r\n\r\nxx".to_vec());
        let err = err_text(load_image_bytes(
            &url_item(&url),
            &remote_policy(1024, true),
        ));
        assert!(err.contains("exceeds the 1024-byte limit"), "{err}");
    }

    #[test]
    fn test_download_rejected_without_content_length() {
        // No Content-Length: the body runs until the connection closes.
        let mut resp = b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n".to_vec();
        resp.extend(vec![7u8; 4096]);
        let url = serve_once(resp);
        let err = err_text(load_image_bytes(
            &url_item(&url),
            &remote_policy(1024, true),
        ));
        assert!(err.contains("exceeds the 1024-byte limit"), "{err}");
    }

    #[test]
    fn test_base64_size_limit() {
        let b64 = |n: usize| base64::engine::general_purpose::STANDARD.encode(vec![1u8; n]);
        assert_eq!(decode_base64_data(&b64(1024), 1024).unwrap().len(), 1024);
        assert_eq!(decode_base64_data(&b64(1022), 1024).unwrap().len(), 1022);
        let uri = format!("data:image/png;base64,{}", b64(1025));
        let err = format!("{:#}", decode_base64_data(&uri, 1024).unwrap_err());
        assert!(err.contains("exceeds the 1024-byte limit"), "{err}");
    }

    #[test]
    fn test_oversized_dimensions_rejected() {
        // One pixel wider than allowed: rejected from the header, before pixels are decoded.
        let img = image::RgbImage::new(MAX_IMAGE_SIDE + 1, 1);
        let mut png = Vec::new();
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        let cfg: ImageProcessorConfig = serde_json::from_value(serde_json::json!({})).unwrap();
        let err = format!("{:#}", preprocess_image_bytes(&png, &cfg).unwrap_err());
        assert!(err.contains("at most 8192x8192"), "{err}");
    }
}
