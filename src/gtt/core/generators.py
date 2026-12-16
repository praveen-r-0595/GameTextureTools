"""Resolution-aware spectral PBR texture generators and variance-preserving seamless maker."""

from __future__ import annotations

from typing import Optional

import numpy as np

from gtt.core.color import normalize_normals, to_luminance
from gtt.core.io import resize_image
from gtt.core.models import NormalFormat


def _pad_for_fft(arr2d: np.ndarray, sigma: float, seamless: bool) -> tuple[np.ndarray, int]:
    if seamless:
        return arr2d.astype(np.float32, copy=False), 0
    h, w = arr2d.shape
    pad = min(max(16, int(np.ceil(sigma * 3.0))), max(4, min(h, w) // 2))
    padded = np.pad(arr2d.astype(np.float32, copy=False), ((pad, pad), (pad, pad)), mode="reflect")
    return padded, pad


def _fft_gaussian_blur(arr2d: np.ndarray, sigma: float, seamless: bool = True) -> np.ndarray:
    """Constant-time analytical 2D FFT Gaussian blur for any sigma."""
    if sigma <= 0.15:
        return arr2d.astype(np.float32, copy=False)
    work, pad = _pad_for_fft(arr2d, sigma, seamless)
    ph, pw = work.shape
    fy = np.fft.fftfreq(ph)[:, None].astype(np.float32)
    fx = np.fft.rfftfreq(pw)[None, :].astype(np.float32)
    gauss = np.exp(-2.0 * (np.pi**2) * (sigma**2) * (fx * fx + fy * fy)).astype(np.float32)
    blurred = np.fft.irfft2(np.fft.rfft2(work) * gauss, s=(ph, pw)).astype(np.float32)
    if pad > 0:
        blurred = blurred[pad:-pad, pad:-pad]
    return np.ascontiguousarray(blurred, dtype=np.float32)


def _fft_gaussian_derivatives(
    arr2d: np.ndarray,
    sigma: float,
    seamless: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact isotropic spectral partial derivatives (dx, dy) smoothed by Gaussian sigma."""
    work, pad = _pad_for_fft(arr2d, sigma, seamless)
    ph, pw = work.shape
    fy = np.fft.fftfreq(ph)[:, None].astype(np.float32)
    fx = np.fft.rfftfreq(pw)[None, :].astype(np.float32)
    gauss = np.exp(-2.0 * (np.pi**2) * (sigma**2) * (fx * fx + fy * fy)).astype(np.float32)
    spec = np.fft.rfft2(work) * gauss
    dx = np.fft.irfft2(spec * (1j * 2.0 * np.pi * fx), s=(ph, pw)).astype(np.float32)
    dy = np.fft.irfft2(spec * (1j * 2.0 * np.pi * fy), s=(ph, pw)).astype(np.float32)
    if pad > 0:
        dx = dx[pad:-pad, pad:-pad]
        dy = dy[pad:-pad, pad:-pad]
    return dx, dy


def _guided_filter_fft(
    guide: np.ndarray,
    src: np.ndarray,
    sigma: float,
    eps: float,
    seamless: bool = True,
) -> np.ndarray:
    """Fast FFT edge-preserving guided filter smoothing flat texture noise."""
    mean_i = _fft_gaussian_blur(guide, sigma, seamless=seamless)
    mean_p = _fft_gaussian_blur(src, sigma, seamless=seamless)
    corr_i = _fft_gaussian_blur(guide * guide, sigma, seamless=seamless)
    corr_ip = _fft_gaussian_blur(guide * src, sigma, seamless=seamless)
    var_i = np.maximum(corr_i - mean_i * mean_i, 0.0)
    cov_ip = corr_ip - mean_i * mean_p
    a = cov_ip / (var_i + float(eps))
    b = mean_p - a * mean_i
    mean_a = _fft_gaussian_blur(a, sigma, seamless=seamless)
    mean_b = _fft_gaussian_blur(b, sigma, seamless=seamless)
    return np.ascontiguousarray(np.clip(mean_a * guide + mean_b, 0.0, 1.0), dtype=np.float32)


def _scharr_derivatives(gray: np.ndarray, seamless: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Isotropic 3x3 Scharr derivatives keeping crisp pixel-level edges."""
    pad_mode = "wrap" if seamless else "edge"
    p = np.pad(gray.astype(np.float32, copy=False), ((1, 1), (1, 1)), mode=pad_mode)
    dx = (
        3.0 * p[:-2, 2:] + 10.0 * p[1:-1, 2:] + 3.0 * p[2:, 2:]
        - 3.0 * p[:-2, :-2] - 10.0 * p[1:-1, :-2] - 3.0 * p[2:, :-2]
    ) / 32.0
    dy = (
        3.0 * p[2:, :-2] + 10.0 * p[2:, 1:-1] + 3.0 * p[2:, 2:]
        - 3.0 * p[:-2, :-2] - 10.0 * p[:-2, 1:-1] - 3.0 * p[:-2, 2:]
    ) / 32.0
    return dx.astype(np.float32), dy.astype(np.float32)


def generate_height_from_albedo(
    albedo: np.ndarray,
    delight: float = 0.30,
    contrast: float = 0.90,
    bias: float = 0.0,
    blur: float = 0.0,
    invert: bool = False,
    seamless: bool = True,
    fine_weight: float = 0.20,
    mid_weight: float = 0.45,
    broad_weight: float = 0.35,
    smoothness: float = 0.55,
) -> np.ndarray:
    """Derive a smooth, edge-aware delighted heightfield from Albedo with 3-band EQ."""
    arr = albedo.astype(np.float32, copy=False)
    if arr.ndim == 2:
        lum = np.clip(arr, 0.0, 1.0)
    elif arr.shape[2] >= 3:
        lum = np.clip(0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2], 0.0, 1.0)
    else:
        lum = np.clip(arr[:, :, 0], 0.0, 1.0)
    dim = min(lum.shape[0], lum.shape[1])

    if smoothness > 1e-3:
        gf_sigma = max(2.0, dim * 0.005 * float(smoothness))
        lum = _guided_filter_fft(lum, lum, gf_sigma, eps=0.009 * float(smoothness), seamless=seamless)

    fw = max(0.0, float(fine_weight))
    mw = max(0.0, float(mid_weight))
    bw = max(0.0, float(broad_weight))
    tot = fw + mw + bw
    if tot <= 1e-6:
        fw, mw, bw, tot = 0.20, 0.45, 0.35, 1.0
    fw, mw, bw = fw / tot, mw / tot, bw / tot

    s1 = max(1.5, dim * 0.003)
    s2 = max(6.0, dim * 0.015)
    s3 = max(24.0, dim * 0.07)
    b1 = _fft_gaussian_blur(lum, s1, seamless=seamless)
    b2 = _fft_gaussian_blur(lum, s2, seamless=seamless)
    b3 = _fft_gaussian_blur(lum, s3, seamless=seamless)
    fine_b = lum - b1
    mid_b = b1 - b2
    broad_b = b2 - b3
    base_dc = b3 * (1.0 - delight) + 0.5 * delight
    lum = np.clip(
        base_dc + fine_b * (fw / 0.20) + mid_b * (mw / 0.45) + broad_b * (bw / 0.35),
        0.0,
        1.0,
    )

    if blur > 0.15:
        lum = _fft_gaussian_blur(lum, blur, seamless=seamless)

    med = float(np.median(lum))
    p_lo = float(np.percentile(lum, 2.0))
    p_hi = float(np.percentile(lum, 98.0))
    spread = max(p_hi - p_lo, 0.18)
    scaled = (lum - med) / (spread * 0.55)
    height = 0.5 + 0.44 * np.tanh(scaled * contrast) + bias
    height = np.clip(height, 0.0, 1.0)

    if invert:
        height = 1.0 - height
    return np.ascontiguousarray(np.repeat(height[:, :, None], 3, axis=2), dtype=np.float32)


def generate_height_from_normal(
    normal: np.ndarray,
    normal_format: NormalFormat = NormalFormat.DIRECTX,
    seamless: bool = True,
) -> np.ndarray:
    """Reconstruct a continuous heightfield from a tangent-space normal via Frankot-Chellappa FFT integration."""
    h, w = normal.shape[:2]
    nx = normal[:, :, 0].astype(np.float32, copy=False) * 2.0 - 1.0
    ny = normal[:, :, 1].astype(np.float32, copy=False) * 2.0 - 1.0
    nz = np.maximum(normal[:, :, 2].astype(np.float32, copy=False) * 2.0 - 1.0, 0.08)

    p = (-nx / nz).astype(np.float32)
    q = ((-ny / nz) if normal_format == NormalFormat.DIRECTX else (ny / nz)).astype(np.float32)

    if seamless:
        p_work, q_work = p, q
    else:
        p_h = np.concatenate([p, -p[:, ::-1]], axis=1)
        p_work = np.concatenate([p_h, p_h[::-1, :]], axis=0)
        q_h = np.concatenate([q, q[:, ::-1]], axis=1)
        q_work = np.concatenate([q_h, -q_h[::-1, :]], axis=0)

    ph, pw = p_work.shape
    wx = (2.0 * np.pi * np.fft.rfftfreq(pw))[None, :].astype(np.float32)
    wy = (2.0 * np.pi * np.fft.fftfreq(ph))[:, None].astype(np.float32)
    denom = wx * wx + wy * wy
    denom[0, 0] = 1.0

    h_spec = (-1j * wx * np.fft.rfft2(p_work) - 1j * wy * np.fft.rfft2(q_work)) / denom
    h_spec[0, 0] = 0.0
    h_raw = np.fft.irfft2(h_spec, s=(ph, pw)).astype(np.float32)[:h, :w]

    p_lo = float(np.percentile(h_raw, 2.0))
    p_hi = float(np.percentile(h_raw, 98.0))
    spread = p_hi - p_lo
    if spread < 1e-5:
        height = np.full((h, w), 0.5, dtype=np.float32)
    else:
        med = float(np.median(h_raw))
        scaled = (h_raw - med) / (spread * 0.5)
        height = np.clip(0.5 + 0.46 * np.tanh(scaled), 0.0, 1.0)
    return np.ascontiguousarray(np.repeat(height[:, :, None], 3, axis=2), dtype=np.float32)


def generate_edge_from_normal(
    normal: np.ndarray,
    normal_format: NormalFormat = NormalFormat.DIRECTX,
    radius: float = 2.0,
    contrast: float = 1.5,
    bias: float = 0.5,
    seamless: bool = True,
) -> np.ndarray:
    """Compute a multi-scale curvature/edge mask (bright ridges, dark crevices) from a Normal map."""
    h, w = normal.shape[:2]
    dim = min(h, w)
    nx = normal[:, :, 0].astype(np.float32, copy=False) * 2.0 - 1.0
    ny = normal[:, :, 1].astype(np.float32, copy=False) * 2.0 - 1.0
    ny_signed = ny if normal_format == NormalFormat.DIRECTX else -ny

    s1 = max(0.8, float(radius) * dim / 512.0)
    s2 = s1 * 2.5
    dnx1, _ = _fft_gaussian_derivatives(nx, s1, seamless=seamless)
    _, dny1 = _fft_gaussian_derivatives(ny_signed, s1, seamless=seamless)
    dnx2, _ = _fft_gaussian_derivatives(nx, s2, seamless=seamless)
    _, dny2 = _fft_gaussian_derivatives(ny_signed, s2, seamless=seamless)

    curv = (dnx1 + dny1) * (s1**0.85) * 0.65 + (dnx2 + dny2) * (s2**0.85) * 0.35
    edge = np.clip(float(bias) + 0.5 * np.tanh(curv * float(contrast)), 0.0, 1.0)
    return np.ascontiguousarray(np.repeat(edge[:, :, None], 3, axis=2), dtype=np.float32)


def generate_multiscale_normal(
    height: np.ndarray,
    strength: float = 2.5,
    normal_format: NormalFormat = NormalFormat.DIRECTX,
    seamless: bool = True,
    source_is_srgb: bool = False,
    fine_weight: float = 0.70,
    medium_weight: float = 0.22,
    large_weight: float = 0.08,
) -> np.ndarray:
    """Compute a crisp Scharr + multi-scale spectral tangent-space normal map with RMS slope calibration."""
    gray = to_luminance(height, is_srgb=source_is_srgb)
    h, w = gray.shape
    dim = min(h, w)

    fw = max(0.0, float(fine_weight))
    mw = max(0.0, float(medium_weight))
    lw = max(0.0, float(large_weight))
    total_w = fw + mw + lw
    if total_w <= 1e-6:
        fw, mw, lw, total_w = 0.70, 0.22, 0.08, 1.0
    fw, mw, lw = fw / total_w, mw / total_w, lw / total_w

    scale_ref = float(dim) / 1024.0
    s_f = max(0.7, 1.3 * scale_ref)
    s_m = max(1.8, 3.8 * scale_ref)
    s_l = max(4.5, 9.5 * scale_ref)

    dx_s, dy_s = _scharr_derivatives(gray, seamless=seamless)
    dx_f, dy_f = _fft_gaussian_derivatives(gray, s_f, seamless=seamless)
    dx_fine = dx_s * 0.72 + dx_f * (0.28 * s_f)
    dy_fine = dy_s * 0.72 + dy_f * (0.28 * s_f)

    dx_m, dy_m = _fft_gaussian_derivatives(gray, s_m, seamless=seamless)
    dx_l, dy_l = _fft_gaussian_derivatives(gray, s_l, seamless=seamless)

    gain_m = mw * (s_m**0.75)
    gain_l = lw * (s_l**0.70)
    dx_total = dx_fine * fw + dx_m * gain_m + dx_l * gain_l
    dy_total = dy_fine * fw + dy_m * gain_m + dy_l * gain_l

    rms = float(np.sqrt(np.mean(dx_total * dx_total + dy_total * dy_total)))
    if rms < 1e-5:
        out = np.empty((h, w, 3), dtype=np.float32)
        out[:, :, 0] = 0.5
        out[:, :, 1] = 0.5
        out[:, :, 2] = 1.0
        return out

    cal_gain = (0.40 / float(np.sqrt(rms * rms + 0.010**2))) * (float(strength) / 2.5)
    nx = -dx_total * cal_gain
    ny = (-dy_total * cal_gain) if normal_format == NormalFormat.DIRECTX else (dy_total * cal_gain)
    nz = np.ones_like(nx, dtype=np.float32)

    norm = np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-6)
    encoded = np.stack(
        [
            (nx / norm) * 0.5 + 0.5,
            (ny / norm) * 0.5 + 0.5,
            (nz / norm) * 0.5 + 0.5,
        ],
        axis=2,
    )
    return np.ascontiguousarray(np.clip(encoded, 0.0, 1.0), dtype=np.float32)


def generate_hbao_from_height(
    height: np.ndarray,
    radius_px: Optional[int] = None,
    steps: int = 8,
    intensity: float = 0.90,
    bias: float = 0.07,
    seamless: bool = True,
) -> np.ndarray:
    """Compute resolution-aware 16-direction HBAO with fine crevice reinforcement."""
    h_full = to_luminance(height, is_srgb=False)
    full_h, full_w = h_full.shape

    max_dim = max(full_h, full_w)
    if max_dim > 512:
        scale = 512.0 / float(max_dim)
        pw = max(16, int(round(full_w * scale)))
        ph = max(16, int(round(full_h * scale)))
        proxy_rgb = resize_image(np.repeat(h_full[:, :, None], 3, axis=2), (pw, ph))
        h_map = proxy_rgb[:, :, 0]
    else:
        pw, ph = full_w, full_h
        h_map = h_full

    radius = radius_px if radius_px is not None else max(8, int(round(min(ph, pw) * 0.05)))
    radius = max(4, min(radius, min(ph, pw) // 2))
    n_steps = max(3, int(steps))
    step_dists = np.linspace(1.0, float(radius), n_steps, dtype=np.float32)

    angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    pad_r = radius + 1
    pad_mode = "wrap" if seamless else "edge"
    padded = np.pad(h_map, ((pad_r, pad_r), (pad_r, pad_r)), mode=pad_mode)

    horizon_sum = np.zeros_like(h_map, dtype=np.float32)
    height_scale = max(2.0, float(radius) * 0.20)

    for ang in angles:
        dir_x = float(np.cos(ang))
        dir_y = float(np.sin(ang))
        max_sin = np.zeros_like(h_map, dtype=np.float32)
        for dist in step_dists:
            ox = int(round(dir_x * dist))
            oy = int(round(dir_y * dist))
            if ox == 0 and oy == 0:
                continue
            euclid = float(np.hypot(ox, oy))
            sample = padded[pad_r + oy : pad_r + oy + ph, pad_r + ox : pad_r + ox + pw]
            dh = (sample - h_map) * height_scale
            sin_angle = dh / np.sqrt(dh * dh + euclid * euclid)
            attenuation = max(0.0, 1.0 - (euclid / float(radius + 1)) ** 2)
            contrib = np.maximum(0.0, sin_angle - bias) * attenuation
            max_sin = np.maximum(max_sin, contrib)
        horizon_sum += max_sin

    mean_sin = horizon_sum / float(len(angles))
    ao_proxy = np.clip(1.0 - mean_sin * intensity * 1.05, 0.15, 1.0)

    if (pw, ph) != (full_w, full_h):
        ao_full = resize_image(np.repeat(ao_proxy[:, :, None], 3, axis=2), (full_w, full_h))[:, :, 0]
    else:
        ao_full = ao_proxy

    fine_sigma = max(1.2, min(full_h, full_w) * 0.0025)
    fine_blur = _fft_gaussian_blur(h_full, fine_sigma, seamless=seamless)
    crevice = np.maximum(0.0, fine_blur - h_full) * 2.5
    ao = np.clip(ao_full * (1.0 - np.clip(crevice * 0.22 * intensity, 0.0, 0.40)), 0.0, 1.0)
    return np.ascontiguousarray(np.repeat(ao[:, :, None], 3, axis=2), dtype=np.float32)


def _rgb_to_hsv_planes(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized RGB [0, 1] -> (H, S, V) in [0, 1]."""
    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]
    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    delta = max_c - min_c

    h = np.zeros_like(max_c, dtype=np.float32)
    nz = delta > 1e-5
    mask_r = nz & (max_c == r)
    mask_g = nz & (max_c == g) & (~mask_r)
    mask_b = nz & (~mask_r) & (~mask_g)
    h[mask_r] = ((g[mask_r] - b[mask_r]) / delta[mask_r]) % 6.0
    h[mask_g] = (b[mask_g] - r[mask_g]) / delta[mask_g] + 2.0
    h[mask_b] = (r[mask_b] - g[mask_b]) / delta[mask_b] + 4.0
    h = (h / 6.0) % 1.0

    s = np.where(max_c > 1e-5, delta / np.maximum(max_c, 1e-5), 0.0).astype(np.float32)
    v = max_c.astype(np.float32)
    return h, s, v


def compute_color_mask(
    albedo: np.ndarray,
    target_rgb: tuple[float, float, float],
    tolerance: float = 0.25,
    softness: float = 0.15,
) -> np.ndarray:
    """Compute a smooth [0, 1] HSV similarity mask around a sampled RGB color."""
    rgb = np.clip(albedo[:, :, :3].astype(np.float32, copy=False), 0.0, 1.0)
    h, s, v = _rgb_to_hsv_planes(rgb)

    target_arr = np.array([[list(target_rgb)]], dtype=np.float32)
    th, ts, tv = _rgb_to_hsv_planes(target_arr)
    th0, ts0, tv0 = float(th[0, 0]), float(ts[0, 0]), float(tv[0, 0])

    dh = np.abs(h - th0)
    dh = np.minimum(dh, 1.0 - dh) * 3.0  # 1.0 at 120 deg -> tight hue selectivity
    sat_w = np.minimum(s, ts0)
    ds = np.abs(s - ts0)
    dv = np.abs(v - tv0)

    tol = max(float(tolerance), 0.03)
    dist = np.sqrt((dh / tol) ** 2 * sat_w + (ds / max(tol * 1.3, 0.05)) ** 2 + (dv / max(tol * 1.3, 0.05)) ** 2)
    soft = max(float(softness), 1e-4)
    t = np.clip((dist - (1.0 - soft)) / (2.0 * soft), 0.0, 1.0)
    mask = 1.0 - t * t * (3.0 - 2.0 * t)
    return np.ascontiguousarray(np.clip(mask, 0.0, 1.0), dtype=np.float32)


def generate_roughness_from_pbr(
    albedo: np.ndarray,
    height: Optional[np.ndarray] = None,
    ao: Optional[np.ndarray] = None,
    base_roughness: float = 0.72,
    contrast: float = 1.0,
    invert: bool = False,
    seamless: bool = True,
    sample_color: Optional[tuple[float, float, float]] = None,
    sample_roughness: float = 0.25,
    color_tolerance: float = 0.25,
) -> np.ndarray:
    """Generate physically plausible roughness using cavity AO, micro-variance, and optional color masking."""
    lum = np.sqrt(np.clip(to_luminance(albedo, is_srgb=True), 0.0, 1.0))
    dim = min(lum.shape[0], lum.shape[1])

    fine_sigma = max(1.0, dim * 0.002)
    local_mean = _fft_gaussian_blur(lum, fine_sigma, seamless=seamless)
    micro_var = _fft_gaussian_blur(np.abs(lum - local_mean), fine_sigma * 1.5, seamless=seamless)

    rough = np.full_like(lum, base_roughness, dtype=np.float32)
    rough += (0.5 - lum) * 0.10 * contrast
    rough += micro_var * 0.85 * contrast

    if ao is not None:
        ao_gray = to_luminance(ao, is_srgb=False)
        if ao_gray.shape != lum.shape:
            ao_gray = resize_image(np.repeat(ao_gray[:, :, None], 3, axis=2), (lum.shape[1], lum.shape[0]))[:, :, 0]
        rough += (1.0 - ao_gray) * 0.35

    if height is not None:
        h_gray = to_luminance(height, is_srgb=False)
        if h_gray.shape != lum.shape:
            h_gray = resize_image(np.repeat(h_gray[:, :, None], 3, axis=2), (lum.shape[1], lum.shape[0]))[:, :, 0]
        rough += (0.5 - h_gray) * 0.08 * contrast

    rough = np.clip(rough, 0.22, 0.96)
    if sample_color is not None:
        mask = compute_color_mask(albedo, sample_color, tolerance=color_tolerance)
        rough = np.clip(rough * (1.0 - mask) + float(sample_roughness) * mask, 0.02, 1.0)
    if invert:
        rough = 1.0 - rough
    return np.ascontiguousarray(np.repeat(rough[:, :, None], 3, axis=2), dtype=np.float32)


def generate_roughness_from_source(
    source: np.ndarray,
    contrast: float = 1.0,
    bias: float = 0.55,
    invert: bool = False,
) -> np.ndarray:
    """Backwards-compatible wrapper around generate_roughness_from_pbr."""
    return generate_roughness_from_pbr(source, base_roughness=bias, contrast=contrast, invert=invert)


def generate_metallic_from_albedo(
    albedo: np.ndarray,
    threshold: float = 0.72,
    sample_color: Optional[tuple[float, float, float]] = None,
    color_tolerance: float = 0.25,
) -> np.ndarray:
    """Detect metallic regions via HSV color mask or high-contrast specular highlights."""
    if sample_color is not None:
        mask = compute_color_mask(albedo, sample_color, tolerance=color_tolerance)
        return np.ascontiguousarray(np.repeat(mask[:, :, None], 3, axis=2), dtype=np.float32)

    rgb = albedo[:, :, :3].astype(np.float32, copy=False)
    lum = np.sqrt(np.clip(to_luminance(rgb, is_srgb=True), 0.0, 1.0))
    dim = min(lum.shape[0], lum.shape[1])

    sigma = max(4.0, dim * 0.015)
    mu = _fft_gaussian_blur(lum, sigma, seamless=True)
    mu2 = _fft_gaussian_blur(lum * lum, sigma, seamless=True)
    local_std = np.sqrt(np.maximum(0.0, mu2 - mu * mu))

    t_bright = np.clip((lum - threshold) / max(0.96 - threshold, 1e-4), 0.0, 1.0)
    bright_mask = t_bright * t_bright * (3.0 - 2.0 * t_bright)

    t_contrast = np.clip((local_std - 0.06) / (0.24 - 0.06), 0.0, 1.0)
    contrast_mask = t_contrast * t_contrast * (3.0 - 2.0 * t_contrast)

    metal = np.clip(bright_mask * contrast_mask, 0.0, 1.0)
    return np.ascontiguousarray(np.repeat(metal[:, :, None], 3, axis=2), dtype=np.float32)


def generate_emission_from_albedo(albedo: np.ndarray, threshold: float = 0.82) -> np.ndarray:
    """Extract vivid bright emissive features or near-clipped HDR cores; matte white stays black."""
    rgb = albedo[:, :, :3].astype(np.float32, copy=False)
    max_c = np.max(rgb, axis=2)
    min_c = np.min(rgb, axis=2)
    sat = np.where(max_c > 1e-5, (max_c - min_c) / np.maximum(max_c, 1e-5), 0.0)

    t_val = np.clip((max_c - threshold) / max(1.0 - threshold, 1e-4), 0.0, 1.0)
    t_sat = np.clip((sat - 0.35) / (0.65 - 0.35), 0.0, 1.0)
    vivid_mask = (t_val * t_val * (3.0 - 2.0 * t_val)) * (t_sat * t_sat * (3.0 - 2.0 * t_sat))

    hdr_core = np.clip((min_c - 0.96) / 0.04, 0.0, 1.0)
    mask = np.maximum(vivid_mask, hdr_core)[:, :, None]
    emit = np.clip(rgb * mask, 0.0, 1.0)
    return np.ascontiguousarray(emit, dtype=np.float32)


def generate_opacity_from_albedo(albedo: np.ndarray) -> np.ndarray:
    """Extract alpha channel from RGBA Albedo or generate a full-opaque white map."""
    h, w = albedo.shape[:2]
    if albedo.shape[2] == 4:
        alpha = np.clip(albedo[:, :, 3:4], 0.0, 1.0)
        return np.ascontiguousarray(np.repeat(alpha, 3, axis=2), dtype=np.float32)
    return np.ones((h, w, 3), dtype=np.float32)


def _organic_blend_mask_1d(
    length: int,
    orth_length: int,
    blend_px: int,
    seed_phase: float,
    falloff: float = 1.0,
    wave_amount: float = 1.0,
) -> np.ndarray:
    idx = np.arange(length, dtype=np.float32)
    dist = np.minimum(idx, (length - 1) - idx)
    y = np.linspace(0.0, 2.0 * np.pi, orth_length, endpoint=False, dtype=np.float32)
    jitter = (
        (0.22 * np.sin(y + seed_phase) + 0.12 * np.sin(2.0 * y + seed_phase * 2.1))
        * float(blend_px)
        * float(wave_amount)
    )
    eff_dist = dist[None, :] + jitter[:, None]
    eff_dist = np.where(dist[None, :] <= 1.0, 0.0, eff_dist)
    t = np.clip(eff_dist / float(max(blend_px, 2)), 0.0, 1.0) ** max(0.25, float(falloff))
    return (0.5 - 0.5 * np.cos(np.pi * t)).astype(np.float32)


def _variance_preserving_blend(a: np.ndarray, b: np.ndarray, mask: np.ndarray, mean_sigma: float) -> np.ndarray:
    m = mask[:, :, None]
    mu_a = np.stack([_fft_gaussian_blur(a[:, :, c], mean_sigma, seamless=True) for c in range(a.shape[2])], axis=2)
    mu_b = np.stack([_fft_gaussian_blur(b[:, :, c], mean_sigma, seamless=True) for c in range(b.shape[2])], axis=2)
    mu = (1.0 - m) * mu_a + m * mu_b
    denom = np.sqrt(np.maximum((1.0 - m) ** 2 + m**2, 1e-4))
    blended = mu + ((1.0 - m) * (a - mu_a) + m * (b - mu_b)) / denom
    return np.clip(blended, 0.0, 1.0).astype(np.float32)


def make_seamless(
    img: np.ndarray,
    blend_fraction: float = 0.18,
    is_normal: bool = False,
    falloff: float = 1.0,
    wave_amount: float = 1.0,
    offset_x: float = 0.5,
    offset_y: float = 0.5,
    mode: str = "overlap",
) -> np.ndarray:
    """Make an image tile seamlessly via overlap variance blend or mirror folding."""
    h, w = img.shape[:2]

    if mode == "mirror":
        tl = img
        tr = img[:, ::-1].copy()
        bl = img[::-1, :].copy()
        br = img[::-1, ::-1].copy()
        if is_normal:
            tr[:, :, 0] = 1.0 - tr[:, :, 0]
            bl[:, :, 1] = 1.0 - bl[:, :, 1]
            br[:, :, 0] = 1.0 - br[:, :, 0]
            br[:, :, 1] = 1.0 - br[:, :, 1]
        top = np.concatenate([tl, tr], axis=1)
        bot = np.concatenate([bl, br], axis=1)
        tiled = np.concatenate([top, bot], axis=0)
        out = resize_image(tiled, (w, h), map_type=None)
        if is_normal:
            out = normalize_normals(out)
        return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)

    blend_w = max(4, int(round(w * blend_fraction)))
    blend_h = max(4, int(round(h * blend_fraction)))
    mean_sigma = max(4.0, min(h, w) * 0.04)

    shift_x = int(round(w * offset_x))
    rx = np.roll(img, shift_x, axis=1)
    mx = _organic_blend_mask_1d(w, h, blend_w, seed_phase=0.4, falloff=falloff, wave_amount=wave_amount)
    hx = _variance_preserving_blend(rx, img, mx, mean_sigma=mean_sigma)

    shift_y = int(round(h * offset_y))
    ry = np.roll(hx, shift_y, axis=0)
    my = _organic_blend_mask_1d(h, w, blend_h, seed_phase=1.7, falloff=falloff, wave_amount=wave_amount).T
    out = _variance_preserving_blend(ry, hx, my, mean_sigma=mean_sigma)

    if is_normal:
        out = normalize_normals(out)
    return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)


def generate_sculpt_alpha(
    height_img: np.ndarray,
    *,
    falloff_shape: str = "circle",
    falloff_radius: float = 0.72,
    falloff_softness: float = 0.45,
    flatness: float = 0.55,
    detail_contrast: float = 1.25,
    mid_level: float = 0.0,
    invert: bool = False,
) -> np.ndarray:
    """Generate a 3D sculpting brush alpha (ZBrush / Blender) from height relief."""
    h_img, w_img = height_img.shape[:2]
    gray = to_luminance(height_img, is_srgb=False).astype(np.float32, copy=False)

    flat_w = float(np.clip(flatness, 0.0, 1.0))
    if flat_w > 1e-4:
        sigma = max(8.0, min(h_img, w_img) * 0.12)
        low_freq = _fft_gaussian_blur(gray, sigma, seamless=False)
        high_pass = gray - low_freq + float(np.median(gray))
        work = gray * (1.0 - flat_w) + high_pass * flat_w
    else:
        work = gray

    lo, hi = np.percentile(work, [1.5, 98.5])
    if float(hi - lo) > 1e-5:
        norm = np.clip((work - float(lo)) / float(hi - lo), 0.0, 1.0)
    else:
        norm = np.clip(work, 0.0, 1.0)

    dc = float(np.clip(detail_contrast, 0.2, 4.0))
    if abs(dc - 1.0) > 1e-4:
        norm = np.clip((norm - 0.5) * dc + 0.5, 0.0, 1.0)

    if invert:
        norm = 1.0 - norm

    shape = str(falloff_shape).lower()
    if shape == "none":
        mask = np.ones((h_img, w_img), dtype=np.float32)
    else:
        yy, xx = np.meshgrid(
            np.linspace(-1.0, 1.0, h_img, dtype=np.float32),
            np.linspace(-1.0, 1.0, w_img, dtype=np.float32),
            indexing="ij",
        )
        if shape == "rounded_square":
            dist = np.power(np.power(np.abs(xx), 4.0) + np.power(np.abs(yy), 4.0), 0.25)
        else:
            dist = np.sqrt(xx * xx + yy * yy)

        r_outer = float(np.clip(falloff_radius, 0.10, 1.0)) * 0.98
        soft = float(np.clip(falloff_softness, 0.02, 1.0))
        r_inner = float(np.clip(r_outer * (1.0 - 0.85 * soft), 0.0, max(0.0, r_outer - 0.02)))
        t = np.clip((dist - r_inner) / max(r_outer - r_inner, 1e-4), 0.0, 1.0)
        # C2 quintic smootherstep ensures zero brush border discontinuity
        mask = 1.0 - (t * t * t * (t * (t * 6.0 - 15.0) + 10.0))
        mask = np.where(dist >= r_outer, 0.0, mask).astype(np.float32)

    baseline = float(np.clip(mid_level, 0.0, 0.5))
    if baseline > 1e-4:
        alpha = np.clip(baseline + (norm - 0.5) * mask, 0.0, 1.0)
    else:
        alpha = np.clip(norm * mask, 0.0, 1.0)

    return np.ascontiguousarray(np.repeat(alpha[:, :, None], 3, axis=2), dtype=np.float32)


def crop_to_square(img: np.ndarray) -> np.ndarray:
    """Center-crop an image cleanly into a square (min(H, W) x min(H, W))."""
    h, w = img.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    return np.ascontiguousarray(img[y0 : y0 + side, x0 : x0 + side], dtype=np.float32)


def rotate_90_cw(
    img: np.ndarray,
    is_normal: bool = False,
    normal_format: NormalFormat = NormalFormat.DIRECTX,
) -> np.ndarray:
    """Rotate image 90 degrees clockwise, re-orienting tangent X/Y on Normal maps."""
    rot = np.rot90(img, k=-1, axes=(0, 1)).copy()
    if is_normal:
        nx = rot[:, :, 0] * 2.0 - 1.0
        ny = rot[:, :, 1] * 2.0 - 1.0
        if normal_format == NormalFormat.DIRECTX:
            nx_new, ny_new = -ny, nx
        else:
            nx_new, ny_new = ny, -nx
        rot[:, :, 0] = nx_new * 0.5 + 0.5
        rot[:, :, 1] = ny_new * 0.5 + 0.5
        rot = normalize_normals(rot)
    return np.ascontiguousarray(np.clip(rot, 0.0, 1.0), dtype=np.float32)


def flip_image(img: np.ndarray, horizontal: bool = True, is_normal: bool = False) -> np.ndarray:
    """Mirror image horizontally or vertically, flipping tangent X or Y on Normal maps."""
    out = (img[:, ::-1] if horizontal else img[::-1, :]).copy()
    if is_normal:
        ch = 0 if horizontal else 1
        out[:, :, ch] = 1.0 - out[:, :, ch]
        out = normalize_normals(out)
    return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)
