"""IEC 61966-2-1 sRGB/Linear color math, luminance, blur, and streamlined adjustments."""

from __future__ import annotations

import numpy as np

from gtt.core.models import MapAdjustments, MapType

PBR_ALBEDO_MIN: float = 40.0 / 255.0
PBR_ALBEDO_MAX: float = 240.0 / 255.0


def srgb_to_linear(arr: np.ndarray) -> np.ndarray:
    """Convert sRGB [0, 1] values to linear light [0, 1] using IEC 61966-2-1."""
    c = np.clip(arr.astype(np.float32, copy=False), 0.0, 1.0)
    out = np.where(c <= 0.04045, c / 12.92, np.power(np.maximum((c + 0.055) / 1.055, 0.0), 2.4))
    return np.ascontiguousarray(out, dtype=np.float32)


def linear_to_srgb(arr: np.ndarray) -> np.ndarray:
    """Convert linear light [0, 1] values to sRGB [0, 1] using IEC 61966-2-1."""
    c = np.clip(arr.astype(np.float32, copy=False), 0.0, 1.0)
    out = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(np.maximum(c, 1e-12), 1.0 / 2.4) - 0.055)
    return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)


def to_luminance(img: np.ndarray, is_srgb: bool = False) -> np.ndarray:
    """Compute Rec.709 perceptual luminance (H, W) float32; optionally decode sRGB first."""
    if img.ndim == 2:
        arr = srgb_to_linear(img) if is_srgb else img.astype(np.float32, copy=False)
        return np.ascontiguousarray(arr, dtype=np.float32)
    if img.shape[2] == 1:
        ch = img[:, :, 0]
        arr = srgb_to_linear(ch) if is_srgb else ch.astype(np.float32, copy=False)
        return np.ascontiguousarray(arr, dtype=np.float32)
    rgb = srgb_to_linear(img[:, :, :3]) if is_srgb else img[:, :, :3].astype(np.float32, copy=False)
    lum = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    return np.ascontiguousarray(np.clip(lum, 0.0, 1.0), dtype=np.float32)


def _gaussian_kernel_1d(radius: float) -> np.ndarray:
    sigma = max(radius * 0.5, 0.1)
    half = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-half, half + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    return kernel.astype(np.float32)


def gaussian_blur(img: np.ndarray, radius: float, seamless: bool = False) -> np.ndarray:
    """Apply separable float32 Gaussian blur without 8-bit quantization."""
    if radius <= 0.05:
        return img
    kernel = _gaussian_kernel_1d(radius)
    half = len(kernel) // 2
    pad_mode = "wrap" if seamless else "edge"

    squeeze_back = img.ndim == 2
    arr = img[:, :, None] if squeeze_back else img
    h, w, _ = arr.shape

    pad_x = np.pad(arr, ((0, 0), (half, half), (0, 0)), mode=pad_mode)
    horiz = np.zeros_like(arr, dtype=np.float32)
    for i, weight in enumerate(kernel):
        horiz += weight * pad_x[:, i : i + w, :]

    pad_y = np.pad(horiz, ((half, half), (0, 0), (0, 0)), mode=pad_mode)
    out = np.zeros_like(arr, dtype=np.float32)
    for i, weight in enumerate(kernel):
        out += weight * pad_y[i : i + h, :, :]

    out = np.clip(out, 0.0, 1.0)
    return out[:, :, 0] if squeeze_back else out


def normalize_normals(rgb: np.ndarray) -> np.ndarray:
    """Re-normalize encoded [0, 1] tangent-space normal vectors to strict unit length."""
    vec = rgb[:, :, :3].astype(np.float32, copy=False) * 2.0 - 1.0
    norms = np.maximum(np.linalg.norm(vec, axis=2, keepdims=True), 1e-6)
    unit = vec / norms
    encoded = np.clip(unit * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)
    if rgb.shape[2] == 4:
        return np.ascontiguousarray(np.concatenate([encoded, rgb[:, :, 3:4]], axis=2), dtype=np.float32)
    return np.ascontiguousarray(encoded, dtype=np.float32)


def _rotate_hue_rgb(rgb: np.ndarray, degrees: float) -> np.ndarray:
    """Rotate hue around the neutral gray axis (1, 1, 1)/sqrt(3) via Rodrigues' formula."""
    rad = np.deg2rad(float(degrees))
    cos_a = float(np.cos(rad))
    sin_a = float(np.sin(rad))
    inv_sqrt3 = 1.0 / float(np.sqrt(3.0))

    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]

    # k x v = (b - g, r - b, g - r) / sqrt(3), k * (k . v) = (r + g + b) / 3
    gray = (r + g + b) * (1.0 / 3.0)
    kx_r = (b - g) * inv_sqrt3
    kx_g = (r - b) * inv_sqrt3
    kx_b = (g - r) * inv_sqrt3

    one_m_cos = 1.0 - cos_a
    out = np.empty_like(rgb, dtype=np.float32)
    out[:, :, 0] = r * cos_a + kx_r * sin_a + gray * one_m_cos
    out[:, :, 1] = g * cos_a + kx_g * sin_a + gray * one_m_cos
    out[:, :, 2] = b * cos_a + kx_b * sin_a + gray * one_m_cos
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _fft_blur_2d(arr2d: np.ndarray, sigma: float) -> np.ndarray:
    """Fast FFT Gaussian blur with reflect padding for large-radius delighting."""
    if sigma <= 0.15:
        return arr2d.astype(np.float32, copy=False)
    h, w = arr2d.shape
    pad = min(max(16, int(np.ceil(sigma * 2.0))), max(4, min(h, w) // 2))
    work = np.pad(arr2d.astype(np.float32, copy=False), ((pad, pad), (pad, pad)), mode="reflect")
    ph, pw = work.shape
    fy = np.fft.fftfreq(ph)[:, None].astype(np.float32)
    fx = np.fft.rfftfreq(pw)[None, :].astype(np.float32)
    gauss = np.exp(-2.0 * (np.pi**2) * (sigma**2) * (fx * fx + fy * fy)).astype(np.float32)
    blurred = np.fft.irfft2(np.fft.rfft2(work) * gauss, s=(ph, pw)).astype(np.float32)
    return np.ascontiguousarray(blurred[pad:-pad, pad:-pad], dtype=np.float32)


def _delight_linear_rgb(
    lin: np.ndarray,
    remove_shadow: float,
    remove_highlight: float,
    light_equalize: float,
) -> np.ndarray:
    """Flatten uneven illumination, deep shadows, and hotspots while preserving hue."""
    lum = np.clip(0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2], 0.0, 1.0)
    lum_safe = np.maximum(lum, 1e-4)
    target_lum = lum.copy()

    if light_equalize > 1e-5:
        sigma = max(12.0, min(lum.shape[0], lum.shape[1]) * 0.07)
        illum = np.maximum(_fft_blur_2d(lum, sigma), 1e-3)
        mean_l = max(float(np.mean(lum)), 1e-3)
        eq_lum = np.clip(lum * (mean_l / illum), 0.0, 1.0)
        target_lum = target_lum * (1.0 - light_equalize) + eq_lum * light_equalize

    med = float(np.median(target_lum))
    if remove_shadow > 1e-5:
        s_mask = np.clip((med - target_lum) / max(med, 0.15), 0.0, 1.0) ** 1.3
        target_lum = np.clip(target_lum + s_mask * (med - target_lum) * remove_shadow * 0.85, 0.0, 1.0)

    if remove_highlight > 1e-5:
        h_mask = np.clip((target_lum - med) / max(1.0 - med, 0.15), 0.0, 1.0) ** 1.3
        target_lum = np.clip(target_lum - h_mask * (target_lum - med) * remove_highlight * 0.85, 0.0, 1.0)

    gain = np.clip(target_lum / lum_safe, 0.0, 6.0)[:, :, None]
    out = np.clip(lin * gain, 0.0, 1.0)
    out = np.where(lum[:, :, None] < 1e-3, np.clip(target_lum[:, :, None], 0.0, 1.0), out)
    return out.astype(np.float32)


def apply_adjustments(img: np.ndarray, map_type: MapType, adj: MapAdjustments) -> np.ndarray:
    """Apply non-destructive adjustments in physically appropriate color space."""
    if adj.is_default():
        return img

    has_alpha = img.shape[2] == 4
    rgb = img[:, :, :3].copy()
    alpha = img[:, :, 3:4] if has_alpha else None

    if map_type == MapType.NORMAL:
        if adj.blur > 1e-5:
            rgb = gaussian_blur(rgb, adj.blur)
        vec = rgb * 2.0 - 1.0
        vec[:, :, 0] *= adj.normal_strength
        vec[:, :, 1] *= adj.normal_strength
        if adj.flip_green:
            vec[:, :, 1] = -vec[:, :, 1]
        norms = np.maximum(np.linalg.norm(vec, axis=2, keepdims=True), 1e-6)
        rgb = np.clip((vec / norms) * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)
        if adj.invert:
            rgb = 1.0 - rgb

    elif map_type.is_srgb:
        has_delight = map_type == MapType.ALBEDO and (
            adj.remove_shadow > 1e-5 or adj.remove_highlight > 1e-5 or adj.light_equalize > 1e-5
        )
        needs_lin = (
            has_delight
            or abs(adj.brightness) > 1e-5
            or abs(adj.contrast - 1.0) > 1e-5
            or abs(adj.saturation - 1.0) > 1e-5
            or abs(adj.hue_shift) > 1e-5
            or adj.blur > 1e-5
            or (map_type == MapType.EMISSION and abs(adj.emission_intensity - 1.0) > 1e-5)
        )
        if needs_lin:
            lin = srgb_to_linear(rgb)
            if has_delight:
                lin = _delight_linear_rgb(lin, adj.remove_shadow, adj.remove_highlight, adj.light_equalize)
            if adj.blur > 1e-5:
                lin = gaussian_blur(lin, adj.blur)
            if abs(adj.brightness) > 1e-5:
                lin = np.clip(lin + adj.brightness, 0.0, 1.0)
            if abs(adj.contrast - 1.0) > 1e-5:
                lin = np.clip((lin - 0.214) * adj.contrast + 0.214, 0.0, 1.0)
            if abs(adj.saturation - 1.0) > 1e-5:
                lum = (
                    0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]
                )[:, :, None]
                lin = np.clip(lum + (lin - lum) * adj.saturation, 0.0, 1.0)
            if abs(adj.hue_shift) > 1e-5:
                lin = _rotate_hue_rgb(lin, adj.hue_shift)
            if map_type == MapType.EMISSION and abs(adj.emission_intensity - 1.0) > 1e-5:
                lin = np.clip(lin * adj.emission_intensity, 0.0, 1.0)
            rgb = linear_to_srgb(lin)
        if adj.invert:
            rgb = 1.0 - rgb
        if map_type == MapType.ALBEDO and adj.pbr_albedo_clamp:
            rgb = np.clip(rgb, PBR_ALBEDO_MIN, PBR_ALBEDO_MAX)

    else:
        if adj.blur > 1e-5:
            rgb = gaussian_blur(rgb, adj.blur)
        if abs(adj.brightness) > 1e-5:
            rgb = rgb + adj.brightness
        if abs(adj.contrast - 1.0) > 1e-5:
            rgb = (rgb - 0.5) * adj.contrast + 0.5
        rgb = np.clip(rgb, 0.0, 1.0)
        if adj.invert:
            rgb = 1.0 - rgb
        if map_type in (MapType.ROUGHNESS, MapType.METALLIC, MapType.HEIGHT, MapType.SCULPT_ALPHA) and (
            abs(adj.range_min) > 1e-5 or abs(adj.range_max - 1.0) > 1e-5
        ):
            rgb = np.clip(adj.range_min + rgb * (adj.range_max - adj.range_min), 0.0, 1.0)
        if map_type == MapType.AO and abs(adj.ao_intensity - 1.0) > 1e-5:
            rgb = np.power(np.clip(rgb, 0.0, 1.0), max(0.05, float(adj.ao_intensity)))
        if map_type == MapType.OPACITY and adj.alpha_cutoff > 1e-5:
            rgb = np.where(rgb >= adj.alpha_cutoff, 1.0, 0.0).astype(np.float32)

    rgb = np.clip(rgb, 0.0, 1.0).astype(np.float32)
    if alpha is not None:
        return np.ascontiguousarray(np.concatenate([rgb, alpha], axis=2), dtype=np.float32)
    return np.ascontiguousarray(rgb, dtype=np.float32)
