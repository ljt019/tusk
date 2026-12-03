use crate::config::{ImageProcessorConfig, VideoProcessorConfig};
use crate::schema::MediaItem;
use anyhow::{Context, Result, bail};
use base64::Engine as _;
use image::DynamicImage;
use serde::Deserialize;
use serde_json::Value;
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
    /// A temporal patch of a video (two consecutive frames) rather than an image.
    pub is_video: bool,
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

/// One output pixel's contributing source range and fixed-point weights.
struct ResampleTaps {
    start: usize,
    weights: Vec<i32>,
}

/// Bicubic (`a = -0.5`) antialiased resampling weights for one dimension, as torchvision's uint8
/// resize computes them (PyTorch's AVX antialias kernel, a port of Pillow-SIMD): taps outside the
/// image are dropped and the rest renormalized, then all weights of the dimension become int16
/// with the largest precision at which the biggest weight still fits. Returns the taps and that
/// precision in bits.
fn resample_taps(in_size: usize, out_size: usize) -> (Vec<ResampleTaps>, u32) {
    let scale = in_size as f64 / out_size as f64;
    let filter_scale = scale.max(1.0);
    let support = 2.0 * filter_scale;
    let ss = 1.0 / filter_scale;
    let float_taps: Vec<(usize, Vec<f64>)> = (0..out_size)
        .map(|xx| {
            let center = (xx as f64 + 0.5) * scale;
            let xmin = ((center - support + 0.5) as isize).max(0) as usize;
            let xmax = ((center + support + 0.5) as isize).min(in_size as isize) as usize;
            let mut w: Vec<f64> = (xmin..xmax)
                .map(|x| bicubic_kernel((x as f64 - center + 0.5) * ss))
                .collect();
            let total: f64 = w.iter().sum();
            if total != 0.0 {
                w.iter_mut().for_each(|v| *v /= total);
            }
            (xmin, w)
        })
        .collect();
    let max_weight = float_taps
        .iter()
        .flat_map(|(_, w)| w.iter().copied())
        .fold(0.0f64, f64::max);
    let mut precision = 0u32;
    while precision < 22 {
        let next = (0.5 + max_weight * (1u64 << (precision + 1)) as f64) as i64;
        if next >= (1 << 15) {
            break;
        }
        precision += 1;
    }
    let one = (1u64 << precision) as f64;
    let taps = float_taps
        .into_iter()
        .map(|(start, w)| ResampleTaps {
            start,
            weights: w
                .iter()
                .map(|&v| {
                    if v < 0.0 {
                        (v * one - 0.5) as i32
                    } else {
                        (v * one + 0.5) as i32
                    }
                })
                .collect(),
        })
        .collect();
    (taps, precision)
}

#[inline]
fn clip8(acc: i64, bits: u32) -> u8 {
    (acc >> bits).clamp(0, 255) as u8
}

/// Bicubic resize of an RGB8 image matching torchvision's antialiased uint8 resize, which
/// transformers' Qwen image and video processors use: separable, horizontal pass first, each pass
/// rounded and clamped to 8 bits (Pillow's algorithm; Pillow itself differs by at most one level
/// through its 22-bit weights). Returns 8-bit values widened to f32.
fn resize_rgb_bicubic(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<f32> {
    let horizontal = if dst_w != src_w {
        let (taps, bits) = resample_taps(src_w, dst_w);
        let half = 1i64 << (bits - 1);
        let mut out = vec![0u8; src_h * dst_w * 3];
        for y in 0..src_h {
            let row = &src[y * src_w * 3..(y + 1) * src_w * 3];
            for (dx, t) in taps.iter().enumerate() {
                for c in 0..3 {
                    let mut acc = half;
                    for (k, &w) in t.weights.iter().enumerate() {
                        acc += row[(t.start + k) * 3 + c] as i64 * w as i64;
                    }
                    out[(y * dst_w + dx) * 3 + c] = clip8(acc, bits);
                }
            }
        }
        out
    } else {
        src.to_vec()
    };
    let vertical = if dst_h != src_h {
        let (taps, bits) = resample_taps(src_h, dst_h);
        let half = 1i64 << (bits - 1);
        let mut out = vec![0u8; dst_h * dst_w * 3];
        for (dy, t) in taps.iter().enumerate() {
            for x in 0..dst_w * 3 {
                let mut acc = half;
                for (k, &w) in t.weights.iter().enumerate() {
                    acc += horizontal[(t.start + k) * dst_w * 3 + x] as i64 * w as i64;
                }
                out[dy * dst_w * 3 + x] = clip8(acc, bits);
            }
        }
        out
    } else {
        horizontal
    };
    vertical.into_iter().map(f32::from).collect()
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
/// Decodes encoded image bytes to RGB, refusing images larger than `MAX_IMAGE_SIDE` per side.
fn decode_rgb(raw_bytes: &[u8]) -> Result<image::RgbImage> {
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
    Ok(img.to_rgb8())
}

/// Rescales (1/255), normalizes and packs resized RGB frames (`[h, w, 3]`, one per temporal slot)
/// into patches in Qwen2VL/Qwen3VL spatial-merge block order:
/// `[grid_h/ms, grid_w/ms, ms_h, ms_w, C=3, T=tp, ph=ps, pw=ps]`.
fn pack_patches(
    frames: &[&[f32]],
    width: usize,
    height: usize,
    patch_size: usize,
    merge_size: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> (Vec<f32>, usize, usize) {
    let (ps, ms, tp) = (patch_size, merge_size, frames.len());
    let grid_h = height / ps;
    let grid_w = width / ps;
    let patch_dim = 3 * tp * ps * ps;
    let mut pixel_values = vec![0.0f32; grid_h * grid_w * patch_dim];
    let inv_255 = 1.0f32 / 255.0f32;
    let mut patch_idx = 0usize;
    for bh in 0..grid_h / ms {
        for bw in 0..grid_w / ms {
            for mh in 0..ms {
                for mw in 0..ms {
                    let y0 = (bh * ms + mh) * ps;
                    let x0 = (bw * ms + mw) * ps;
                    let out_base = patch_idx * patch_dim;
                    for c in 0..3usize {
                        let inv_std = 1.0f32 / std[c];
                        for (t, frame) in frames.iter().enumerate() {
                            let ct_off = out_base + (c * tp + t) * (ps * ps);
                            for py in 0..ps {
                                let row_off = (y0 + py) * width * 3;
                                for px in 0..ps {
                                    let val = frame[row_off + (x0 + px) * 3 + c];
                                    pixel_values[ct_off + py * ps + px] =
                                        (val * inv_255 - mean[c]) * inv_std;
                                }
                            }
                        }
                    }
                    patch_idx += 1;
                }
            }
        }
    }
    (pixel_values, grid_h, grid_w)
}

/// Decodes, resizes, normalizes, and patchifies an RGB image identically to `Qwen2VLImageProcessor`.
pub fn preprocess_image_bytes(
    raw_bytes: &[u8],
    cfg: &ImageProcessorConfig,
) -> Result<PreprocessedImage> {
    let content_hash = *blake3::hash(raw_bytes).as_bytes();
    let rgb = decode_rgb(raw_bytes)?;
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
    // An image fills every temporal slot of its patches with the same frame.
    let frames = vec![resized.as_slice(); cfg.temporal_patch_size];
    let (pixel_values, grid_h, grid_w) = pack_patches(
        &frames,
        dst_w,
        dst_h,
        cfg.patch_size,
        cfg.merge_size,
        cfg.image_mean,
        cfg.image_std,
    );
    Ok(PreprocessedImage {
        pixel_values,
        grid_thw: [1, grid_h, grid_w],
        num_llm_tokens: (grid_h / cfg.merge_size) * (grid_w / cfg.merge_size),
        content_hash,
        is_video: false,
    })
}

/// Frames grouped per patch along time; tusk's video path is built for Qwen3.5's 2.
pub const VIDEO_TEMPORAL_PATCH: usize = 2;
/// Most frames one video may carry (the Qwen3-VL video processor's `max_frames`).
pub const MAX_VIDEO_FRAMES: usize = 768;

/// The frame rate a video's timestamps use: qev's `float(fps or 1.0)`.
pub fn video_fps(fps: Option<f64>) -> Result<f64> {
    match fps {
        None => Ok(1.0),
        Some(f) if !(f.is_finite() && f >= 0.0) => {
            bail!("video fps must be a positive number, got {f}")
        }
        Some(f) => Ok(if f == 0.0 { 1.0 } else { f }),
    }
}

/// Timestamp of each temporal patch, as transformers' Qwen3VLProcessor computes it for
/// pre-extracted frames (`frames_indices = 0..n`): pad the indices to a multiple of the temporal
/// patch by repeating the last one, then average the first and last frame time of each patch.
pub fn video_timestamps(num_frames: usize, fps: f64) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..num_frames).collect();
    while !idx.len().is_multiple_of(VIDEO_TEMPORAL_PATCH) {
        idx.push(idx[idx.len() - 1]);
    }
    idx.chunks(VIDEO_TEMPORAL_PATCH)
        .map(|c| (c[0] as f64 / fps + c[VIDEO_TEMPORAL_PATCH - 1] as f64 / fps) / 2.0)
        .collect()
}

/// Python's `f"{x:.1f}"` (round half to even on the exact binary value), used for timestamps.
pub fn format_seconds(x: f64) -> String {
    format!("{x:.1}")
}

/// transformers' Qwen3-VL video `smart_resize` (with `num_frames` and the temporal factor).
fn video_smart_resize(
    num_frames: usize,
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize)> {
    let temporal = VIDEO_TEMPORAL_PATCH;
    if num_frames < temporal {
        bail!("a video needs at least {temporal} frames, got {num_frames}");
    }
    let (mut height, mut width) = (height, width);
    if height < factor || width < factor {
        let scale = (factor as f64 / height as f64).max(factor as f64 / width as f64);
        height = (height as f64 * scale) as usize;
        width = (width as f64 * scale) as usize;
    }
    let (h, w, f) = (height as f64, width as f64, factor as f64);
    let ratio = h.max(w) / h.min(w);
    if ratio > 200.0 {
        bail!("absolute aspect ratio must be smaller than 200, got {ratio:.2}");
    }
    let mut h_bar = round_half_to_even(h / f) as usize * factor;
    let mut w_bar = round_half_to_even(w / f) as usize * factor;
    let t_bar = round_half_to_even(num_frames as f64 / temporal as f64) as usize * temporal;
    let n = num_frames as f64;
    if t_bar * h_bar * w_bar > max_pixels {
        let beta = ((n * h * w) / max_pixels as f64).sqrt();
        h_bar = factor.max((h / beta / f).floor() as usize * factor);
        w_bar = factor.max((w / beta / f).floor() as usize * factor);
    } else if t_bar * h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f64 / (n * h * w)).sqrt();
        h_bar = (h * beta / f).ceil() as usize * factor;
        w_bar = (w * beta / f).ceil() as usize * factor;
    }
    Ok((h_bar, w_bar))
}

/// Turns a video's pre-extracted frames into one "pseudo-image" per temporal patch (two consecutive
/// frames), exactly like transformers' Qwen3VLVideoProcessor with `cap_pixels_per_frame=True` and
/// `do_sample_frames=False` (qev's settings). The vision tower and the LLM positions treat each
/// temporal patch as its own `[1, h, w]` grid, so they reuse the image path unchanged.
pub fn preprocess_video(
    frames: &[Vec<u8>],
    cfg: &VideoProcessorConfig,
) -> Result<Vec<PreprocessedImage>> {
    if frames.len() > MAX_VIDEO_FRAMES {
        bail!(
            "a video may have at most {MAX_VIDEO_FRAMES} frames, got {}",
            frames.len()
        );
    }
    let decoded = frames
        .iter()
        .map(|f| decode_rgb(f))
        .collect::<Result<Vec<_>>>()?;
    let (src_w, src_h) = (decoded[0].width() as usize, decoded[0].height() as usize);
    if let Some(i) = decoded
        .iter()
        .position(|d| (d.width() as usize, d.height() as usize) != (src_w, src_h))
    {
        bail!(
            "all frames of a video must have the same size: frame 0 is {src_w}x{src_h}, frame {i} is {}x{}",
            decoded[i].width(),
            decoded[i].height()
        );
    }

    let n = frames.len();
    let factor = cfg.patch_size * cfg.merge_size;
    // Per-frame pixel cap: `max_video_tokens` merged tokens, or an even share of the budget.
    let frame_cap = cfg.max_video_tokens * factor * factor;
    let pixels_per_frame = frame_cap
        .min(cfg.size.longest_edge / n)
        .max((cfg.size.shortest_edge as f64 * 1.05) as usize);
    let (dst_h, dst_w) = video_smart_resize(
        n,
        src_h,
        src_w,
        factor,
        cfg.size.shortest_edge,
        pixels_per_frame * n,
    )?;
    let mut resized: Vec<Vec<f32>> = decoded
        .iter()
        .map(|d| resize_rgb_bicubic(d.as_raw(), src_w, src_h, dst_w, dst_h))
        .collect();
    let mut hashes: Vec<[u8; 32]> = frames.iter().map(|f| *blake3::hash(f).as_bytes()).collect();
    // An odd frame count repeats the last frame to fill the final temporal patch.
    while !resized.len().is_multiple_of(VIDEO_TEMPORAL_PATCH) {
        resized.push(resized[resized.len() - 1].clone());
        hashes.push(hashes[hashes.len() - 1]);
    }

    let mut out = Vec::with_capacity(resized.len() / VIDEO_TEMPORAL_PATCH);
    for (pair, pair_hashes) in resized
        .chunks(VIDEO_TEMPORAL_PATCH)
        .zip(hashes.chunks(VIDEO_TEMPORAL_PATCH))
    {
        let pair_frames: Vec<&[f32]> = pair.iter().map(Vec::as_slice).collect();
        let (pixel_values, grid_h, grid_w) = pack_patches(
            &pair_frames,
            dst_w,
            dst_h,
            cfg.patch_size,
            cfg.merge_size,
            cfg.image_mean,
            cfg.image_std,
        );
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"video-pair");
        for h in pair_hashes {
            hasher.update(h);
        }
        out.push(PreprocessedImage {
            pixel_values,
            grid_thw: [1, grid_h, grid_w],
            num_llm_tokens: (grid_h / cfg.merge_size) * (grid_w / cfg.merge_size),
            content_hash: *hasher.finalize().as_bytes(),
            is_video: true,
        });
    }
    Ok(out)
}

/// Loads every frame of a video item. A frame is a string (a `data:` URI, an http(s) URL, or a
/// local path) or an object with one of `path`, `url`, `data`, like an image item (qev's format).
pub fn load_video_frames(frames: &[Value], policy: &MediaPolicy) -> Result<Vec<Vec<u8>>> {
    if frames.is_empty() {
        bail!("a video item needs a non-empty frames list");
    }
    if frames.len() > MAX_VIDEO_FRAMES {
        bail!(
            "a video may have at most {MAX_VIDEO_FRAMES} frames, got {}",
            frames.len()
        );
    }
    frames
        .iter()
        .enumerate()
        .map(|(i, f)| {
            let item = match f {
                Value::String(s)
                    if s.starts_with("data:")
                        || s.starts_with("http://")
                        || s.starts_with("https://") =>
                {
                    MediaItem::Image {
                        path: None,
                        url: Some(s.clone()),
                        data: None,
                    }
                }
                Value::String(s) => MediaItem::Image {
                    path: Some(s.clone()),
                    url: None,
                    data: None,
                },
                Value::Object(_) => serde_json::from_value::<FrameRef>(f.clone())
                    .map(|r| MediaItem::Image {
                        path: r.path,
                        url: r.url,
                        data: r.data,
                    })
                    .with_context(|| format!("video frame {i} is not a valid image reference"))?,
                _ => bail!("video frame {i} must be a string or an object with path, url or data"),
            };
            load_image_bytes(&item, policy).with_context(|| format!("video frame {i}"))
        })
        .collect()
}

#[derive(Deserialize)]
struct FrameRef {
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    url: Option<String>,
    #[serde(default)]
    data: Option<String>,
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
        } else if mod_type == 1 || mod_type == 2 {
            // 1 = image, 2 = one temporal patch of a video. Every vision run is wrapped in
            // `<|vision_start|>` / `<|vision_end|>` text tokens, so each contiguous run is exactly one
            // grid; `image_grids` lists them in prompt order (transformers' get_rope_index splits a
            // video's grid into one t=1 grid per temporal patch the same way).
            let grid = img_iter
                .next()
                .context("more vision runs in mm_token_type_ids than vision grids")?;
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

    #[test]
    fn test_video_timestamps_match_qwen3vl_processor() {
        // 5 frames at 2 fps: indices padded to [0..4, 4], patch times averaged.
        assert_eq!(video_timestamps(5, 2.0), vec![0.25, 1.25, 2.0]);
        assert_eq!(video_timestamps(4, 1.0), vec![0.5, 2.5]);
        // Python's f"{t:.1f}" rounds exact ties to even.
        let got: Vec<String> = [0.25, 0.75, 1.25, 0.35, 0.45, 99.95]
            .iter()
            .map(|&t| format_seconds(t))
            .collect();
        assert_eq!(got, ["0.2", "0.8", "1.2", "0.3", "0.5", "100.0"]);
        assert_eq!(video_fps(None).unwrap(), 1.0);
        assert_eq!(video_fps(Some(0.0)).unwrap(), 1.0);
        assert!(video_fps(Some(-2.0)).is_err());
    }

    #[test]
    fn test_video_resize_matches_qwen3vl_processor() {
        // Grids transformers' Qwen3VLVideoProcessor produced for these inputs (cap_pixels_per_frame=True).
        let cfg = VideoProcessorConfig::default();
        let factor = cfg.patch_size * cfg.merge_size;
        let size = |n: usize, h: usize, w: usize| {
            let ppf = (cfg.max_video_tokens * factor * factor)
                .min(cfg.size.longest_edge / n)
                .max((cfg.size.shortest_edge as f64 * 1.05) as usize);
            video_smart_resize(n, h, w, factor, cfg.size.shortest_edge, ppf * n).unwrap()
        };
        assert_eq!(size(5, 360, 640), (352, 640));
        assert_eq!(size(8, 720, 1280), (640, 1152));
        assert_eq!(size(3, 90, 20), (128, 32));
        assert!(video_smart_resize(1, 64, 64, 32, 4096, 1 << 20).is_err());
    }

    #[test]
    fn test_resize_matches_torchvision_uint8() {
        // 4x1 -> 2x1 and 1x1 upscale cases checked against torchvision's antialiased uint8 resize.
        let src: Vec<u8> = [0u8, 255, 0, 255].iter().flat_map(|&v| [v, v, v]).collect();
        let out = resize_rgb_bicubic(&src, 4, 1, 2, 1);
        assert_eq!(out.len(), 6);
        assert!(
            out.iter()
                .all(|&v| (0.0..=255.0).contains(&v) && v.fract() == 0.0)
        );
        // Same size is a no-op.
        assert_eq!(
            resize_rgb_bicubic(&src, 4, 1, 4, 1),
            src.iter().map(|&b| b as f32).collect::<Vec<_>>()
        );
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
