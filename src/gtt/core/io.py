"""Image I/O, normal-safe Lanczos resizing, 16-bit PNG export, and map-type auto-detection."""

from __future__ import annotations

import re
import struct
import zlib
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

from gtt.core.color import linear_to_srgb, normalize_normals, srgb_to_linear
from gtt.core.models import MapType, NormalFormat

SUPPORTED_EXTENSIONS: set[str] = {
    ".png",
    ".jpg",
    ".jpeg",
    ".tga",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}

_RESOLUTION_TOKENS = {
    "512",
    "1024",
    "2048",
    "4096",
    "8192",
    "1k",
    "2k",
    "4k",
    "8k",
}

_TOKEN_TO_MAP: dict[str, tuple[MapType, dict[str, Any]]] = {
    "normalgl": (MapType.NORMAL, {"normal_format": NormalFormat.OPENGL}),
    "norgl": (MapType.NORMAL, {"normal_format": NormalFormat.OPENGL}),
    "opengl": (MapType.NORMAL, {"normal_format": NormalFormat.OPENGL}),
    "normaldx": (MapType.NORMAL, {"normal_format": NormalFormat.DIRECTX}),
    "nordx": (MapType.NORMAL, {"normal_format": NormalFormat.DIRECTX}),
    "directx": (MapType.NORMAL, {"normal_format": NormalFormat.DIRECTX}),
    "normal": (MapType.NORMAL, {}),
    "norm": (MapType.NORMAL, {}),
    "nrm": (MapType.NORMAL, {}),
    "nor": (MapType.NORMAL, {}),
    "bump": (MapType.NORMAL, {}),
    "basecolor": (MapType.ALBEDO, {}),
    "base_color": (MapType.ALBEDO, {}),
    "albedo": (MapType.ALBEDO, {}),
    "diffuse": (MapType.ALBEDO, {}),
    "color": (MapType.ALBEDO, {}),
    "col": (MapType.ALBEDO, {}),
    "alb": (MapType.ALBEDO, {}),
    "diff": (MapType.ALBEDO, {}),
    "bc": (MapType.ALBEDO, {}),
    "roughness": (MapType.ROUGHNESS, {}),
    "rough": (MapType.ROUGHNESS, {}),
    "rgh": (MapType.ROUGHNESS, {}),
    "glossiness": (MapType.ROUGHNESS, {"invert": True}),
    "gloss": (MapType.ROUGHNESS, {"invert": True}),
    "smoothness": (MapType.ROUGHNESS, {"invert": True}),
    "metallic": (MapType.METALLIC, {}),
    "metalness": (MapType.METALLIC, {}),
    "metal": (MapType.METALLIC, {}),
    "met": (MapType.METALLIC, {}),
    "ambientocclusion": (MapType.AO, {}),
    "occlusion": (MapType.AO, {}),
    "cavity": (MapType.AO, {}),
    "occ": (MapType.AO, {}),
    "ao": (MapType.AO, {}),
    "displacement": (MapType.HEIGHT, {}),
    "height": (MapType.HEIGHT, {}),
    "disp": (MapType.HEIGHT, {}),
    "hgt": (MapType.HEIGHT, {}),
    "emission": (MapType.EMISSION, {}),
    "emissive": (MapType.EMISSION, {}),
    "emit": (MapType.EMISSION, {}),
    "glow": (MapType.EMISSION, {}),
    "transparency": (MapType.OPACITY, {}),
    "opacity": (MapType.OPACITY, {}),
    "alpha": (MapType.OPACITY, {}),
    "mask": (MapType.OPACITY, {}),
    "opa": (MapType.OPACITY, {}),
    "curvature": (MapType.EDGE, {}),
    "edge": (MapType.EDGE, {}),
    "curv": (MapType.EDGE, {}),
    "sculptalpha": (MapType.SCULPT_ALPHA, {}),
    "sculpt_alpha": (MapType.SCULPT_ALPHA, {}),
    "sculpt": (MapType.SCULPT_ALPHA, {}),
    "brushalpha": (MapType.SCULPT_ALPHA, {}),
    "vdmalpha": (MapType.SCULPT_ALPHA, {}),
    "vdm": (MapType.SCULPT_ALPHA, {}),
}


def load_image(path: Path) -> np.ndarray:
    """Load an image file into a contiguous float32 array in [0, 1] (RGB or RGBA)."""
    with Image.open(path) as img:
        mode = img.mode
        if mode.startswith("I;16"):
            arr16 = np.clip(np.asarray(img, dtype=np.float32) / 65535.0, 0.0, 1.0)
            return np.ascontiguousarray(np.repeat(arr16[:, :, None], 3, axis=2), dtype=np.float32)
        if mode == "I":
            arr32 = np.asarray(img, dtype=np.float32)
            max_val = float(arr32.max()) if arr32.size else 1.0
            if max_val > 1.0:
                arr32 = arr32 / (65535.0 if max_val > 255.0 else 255.0)
            arr32 = np.clip(arr32, 0.0, 1.0)
            return np.ascontiguousarray(np.repeat(arr32[:, :, None], 3, axis=2), dtype=np.float32)
        if mode == "F":
            arrf = np.clip(np.asarray(img, dtype=np.float32), 0.0, 1.0)
            return np.ascontiguousarray(np.repeat(arrf[:, :, None], 3, axis=2), dtype=np.float32)

        has_alpha = mode in {"RGBA", "LA", "PA"} or ("transparency" in img.info)
        converted = img.convert("RGBA" if has_alpha else "RGB")
        arr = np.asarray(converted, dtype=np.float32) / 255.0
        return np.ascontiguousarray(arr, dtype=np.float32)


def resize_image(
    img: np.ndarray,
    size: tuple[int, int],
    map_type: Optional[MapType] = None,
) -> np.ndarray:
    """Resize float32 HxWxC image to (w, h); handles linear light for sRGB and renormalizes normals."""
    target_w, target_h = size
    h, w = img.shape[:2]
    if w == target_w and h == target_h:
        return img

    use_linear = map_type is not None and map_type.is_srgb
    work = img.copy()
    if use_linear:
        work[:, :, :3] = srgb_to_linear(work[:, :, :3])

    channels = []
    for c in range(work.shape[2]):
        ch_img = Image.fromarray(work[:, :, c], mode="F")
        resized = ch_img.resize((target_w, target_h), Image.Resampling.LANCZOS)
        channels.append(np.asarray(resized, dtype=np.float32))
    stacked = np.clip(np.stack(channels, axis=2), 0.0, 1.0).astype(np.float32)

    if use_linear:
        stacked[:, :, :3] = linear_to_srgb(stacked[:, :, :3])
    elif map_type == MapType.NORMAL:
        stacked = normalize_normals(stacked)

    return np.ascontiguousarray(stacked, dtype=np.float32)


def make_preview_proxy(
    img: np.ndarray,
    max_dim: int = 1024,
    map_type: Optional[MapType] = None,
) -> np.ndarray:
    """Downscale large images proportionally for responsive live previews."""
    h, w = img.shape[:2]
    largest = max(h, w)
    if largest <= max_dim:
        return img
    scale = max_dim / float(largest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return resize_image(img, (new_w, new_h), map_type=map_type)


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def _write_png16(arr_u16: np.ndarray, path: Path) -> None:
    """Write a 16-bit PNG (1-ch Grayscale, 3-ch RGB, or 4-ch RGBA) using stdlib zlib."""
    if arr_u16.ndim == 2:
        h, w = arr_u16.shape
        color_type = 0
    else:
        h, w, c = arr_u16.shape
        if c == 1:
            arr_u16 = arr_u16[:, :, 0]
            color_type = 0
        elif c == 3:
            color_type = 2
        elif c == 4:
            color_type = 6
        else:
            raise ValueError(f"Unsupported channel count for 16-bit PNG: {c}")

    be = np.ascontiguousarray(arr_u16, dtype=">u2")
    raw_rows = be.reshape(h, -1).view(np.uint8)
    with_filter = np.hstack([np.zeros((h, 1), dtype=np.uint8), raw_rows])
    compressed = zlib.compress(with_filter.tobytes(), level=6)

    ihdr = struct.pack(">IIBBBBB", w, h, 16, color_type, 0, 0, 0)
    with path.open("wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(_png_chunk(b"IHDR", ihdr))
        f.write(_png_chunk(b"IDAT", compressed))
        f.write(_png_chunk(b"IEND", b""))


def save_image(img: np.ndarray, path: Path, file_format: str, bit_depth: int = 8) -> Path:
    """Save a float32 [0, 1] RGB or RGBA image to disk in 8-bit or 16-bit format."""
    fmt = file_format.upper()
    ext = "jpg" if fmt == "JPG" else fmt.lower()
    out_path = path.with_suffix(f".{ext}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    clipped = np.clip(img, 0.0, 1.0)
    if bit_depth == 16 and fmt == "PNG":
        arr_u16 = np.rint(clipped * 65535.0).astype(np.uint16)
        _write_png16(arr_u16, out_path)
        return out_path

    if bit_depth == 16 and fmt == "TIFF" and clipped.shape[2] >= 3:
        is_gray = np.allclose(clipped[:, :, 0], clipped[:, :, 1], atol=1e-4) and np.allclose(
            clipped[:, :, 0], clipped[:, :, 2], atol=1e-4
        )
        if is_gray:
            arr_u16 = np.rint(clipped[:, :, 0] * 65535.0).astype(np.uint16)
            Image.fromarray(arr_u16).save(out_path, format="TIFF")
            return out_path

    arr_u8 = np.rint(clipped * 255.0).astype(np.uint8)
    if fmt in {"JPG", "JPEG"} and arr_u8.shape[2] == 4:
        arr_u8 = arr_u8[:, :, :3]

    mode = "RGBA" if arr_u8.shape[2] == 4 else "RGB"
    pil_img = Image.fromarray(arr_u8, mode=mode)
    pil_format = "JPEG" if fmt in {"JPG", "JPEG"} else fmt
    save_kwargs: dict[str, Any] = {}
    if pil_format == "JPEG":
        save_kwargs["quality"] = 95
    elif pil_format == "WEBP":
        save_kwargs["lossless"] = True
    pil_img.save(out_path, format=pil_format, **save_kwargs)
    return out_path


def _tokenize_stem(stem: str) -> list[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", stem)
    parts = re.split(r"[_\-\.\s]+", spaced)
    return [p.lower() for p in parts if p]


def detect_map_type(path: Path) -> tuple[Optional[MapType], dict[str, Any]]:
    """Detect PBR map type and hints (e.g. Gloss invert, OpenGL/DirectX normal) from filename."""
    tokens = _tokenize_stem(path.stem)
    for idx in range(len(tokens) - 1, -1, -1):
        if idx > 0:
            pair = tokens[idx - 1] + tokens[idx]
            if pair in _TOKEN_TO_MAP:
                map_type, meta = _TOKEN_TO_MAP[pair]
                return map_type, dict(meta)
            pair_under = f"{tokens[idx - 1]}_{tokens[idx]}"
            if pair_under in _TOKEN_TO_MAP:
                map_type, meta = _TOKEN_TO_MAP[pair_under]
                return map_type, dict(meta)
        tok = tokens[idx]
        if tok in _TOKEN_TO_MAP:
            map_type, meta = _TOKEN_TO_MAP[tok]
            return map_type, dict(meta)
    return None, {}


def infer_material_name(paths: list[Path]) -> str:
    """Infer a clean base material name by stripping PBR suffixes and resolution tags."""
    for p in paths:
        map_type, _ = detect_map_type(p)
        if map_type is None:
            continue
        chunks = [t for t in re.split(r"[_\-\.\s]+", p.stem) if t]
        cleaned: list[str] = []
        i = 0
        while i < len(chunks):
            low = chunks[i].lower()
            if i + 1 < len(chunks) and (low + chunks[i + 1].lower()) in _TOKEN_TO_MAP:
                i += 2
                continue
            if low in _TOKEN_TO_MAP or low in _RESOLUTION_TOKENS:
                i += 1
                continue
            cleaned.append(chunks[i])
            i += 1
        if cleaned:
            return "_".join(cleaned)
    return "Material"


def collect_image_files(paths: list[Path]) -> list[Path]:
    """Expand directories (1-level) and keep only supported image file extensions."""
    collected: list[Path] = []
    seen: set[Path] = set()
    for p in paths:
        if p.is_dir():
            for child in sorted(p.iterdir()):
                if child.is_file() and child.suffix.lower() in SUPPORTED_EXTENSIONS and child not in seen:
                    seen.add(child)
                    collected.append(child)
        elif p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS and p not in seen:
            seen.add(p)
            collected.append(p)
    return collected
