"""Tests for sRGB/linear color math, resizing normal renormalization, 16-bit PNG, and filename detection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from gtt.core.color import apply_adjustments, linear_to_srgb, srgb_to_linear, to_luminance
from gtt.core.io import detect_map_type, infer_material_name, load_image, resize_image, save_image
from gtt.core.models import MapAdjustments, MapType, NormalFormat


def test_srgb_linear_roundtrip_and_luminance() -> None:
    vals = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    rt = linear_to_srgb(srgb_to_linear(vals))
    assert np.allclose(rt, vals, atol=1e-5)

    mid = np.full((8, 8, 3), 0.5, dtype=np.float32)
    assert np.isclose(to_luminance(mid, is_srgb=True)[0, 0], 0.214, atol=0.01)
    assert np.isclose(to_luminance(mid, is_srgb=False)[0, 0], 0.5, atol=1e-5)


def test_normal_resize_renormalizes_and_adjustments() -> None:
    nrm = np.zeros((32, 32, 3), dtype=np.float32)
    nrm[:16, :, :] = [0.85, 0.5, 0.85]
    nrm[16:, :, :] = [0.15, 0.5, 0.85]
    resized = resize_image(nrm, (16, 16), map_type=MapType.NORMAL)
    vecs = resized * 2.0 - 1.0
    assert np.allclose(np.linalg.norm(vecs, axis=2), 1.0, atol=1e-4)

    img = np.full((16, 16, 4), 0.5, dtype=np.float32)
    img[:, :, 0] = 0.05
    img[:, :, 1] = 0.99
    img[:, :, 3] = 0.6
    clamped = apply_adjustments(img, MapType.ALBEDO, MapAdjustments(pbr_albedo_clamp=True))
    assert np.isclose(clamped[0, 0, 0], 40.0 / 255.0, atol=1e-4)
    assert np.isclose(clamped[0, 0, 1], 240.0 / 255.0, atol=1e-4)
    assert np.isclose(clamped[0, 0, 3], 0.6, atol=1e-6)


def test_detect_map_type_and_16bit_io(tmp_path: Path) -> None:
    cases = [
        ("BrickWall_2K_BaseColor.png", MapType.ALBEDO, {}),
        ("Stone_nor_gl_4k.png", MapType.NORMAL, {"normal_format": NormalFormat.OPENGL}),
        ("Stone_NormalDX.png", MapType.NORMAL, {"normal_format": NormalFormat.DIRECTX}),
        ("Metal_Glossiness.png", MapType.ROUGHNESS, {"invert": True}),
        ("Armor_Metalness.png", MapType.METALLIC, {}),
        ("Cliff_AmbientOcclusion.png", MapType.AO, {}),
        ("Rock_Displacement.png", MapType.HEIGHT, {}),
        ("Lamp_Emissive.png", MapType.EMISSION, {}),
        ("Leaf_Opacity.png", MapType.OPACITY, {}),
        ("Metal_Edge.png", MapType.EDGE, {}),
        ("Rock_Curvature.png", MapType.EDGE, {}),
        ("Bark_SculptAlpha.png", MapType.SCULPT_ALPHA, {}),
        ("Brush_vdm_alpha.png", MapType.SCULPT_ALPHA, {}),
    ]
    for fn, exp_mt, exp_meta in cases:
        mt, meta = detect_map_type(Path(fn))
        assert mt == exp_mt
        for k, v in exp_meta.items():
            assert meta.get(k) == v

    assert infer_material_name([Path("BrickWall_2K_BaseColor.png"), Path("BrickWall_2K_Normal.png")]) == "BrickWall"

    arr16 = np.full((16, 16), 32768, dtype=np.uint16)
    p16_gray = tmp_path / "h16.png"
    Image.fromarray(arr16).save(p16_gray)
    loaded = load_image(p16_gray)
    assert np.isclose(loaded[0, 0, 0], 32768.0 / 65535.0, atol=1e-4)

    rgb16 = np.full((16, 16, 3), 0.5, dtype=np.float32)
    out16 = save_image(rgb16, tmp_path / "out16", "PNG", bit_depth=16)
    assert out16.read_bytes()[24] == 16


def test_contextual_map_adjustments() -> None:
    red = np.zeros((8, 8, 3), dtype=np.float32)
    red[:, :, 0] = 1.0
    rotated = apply_adjustments(red, MapType.ALBEDO, MapAdjustments(hue_shift=120.0))
    assert rotated[0, 0, 1] > 0.8 and rotated[0, 0, 0] < 0.1

    desat = apply_adjustments(red, MapType.ALBEDO, MapAdjustments(saturation=0.0))
    assert np.isclose(desat[0, 0, 0], desat[0, 0, 1], atol=1e-4)
    assert np.isclose(desat[0, 0, 1], desat[0, 0, 2], atol=1e-4)

    ramp = np.zeros((8, 8, 3), dtype=np.float32)
    ramp[:, 0, :] = 0.0
    ramp[:, -1, :] = 1.0
    r_remap = apply_adjustments(ramp, MapType.ROUGHNESS, MapAdjustments(range_min=0.2, range_max=0.8))
    assert np.isclose(r_remap[0, 0, 0], 0.2, atol=1e-5)
    assert np.isclose(r_remap[0, -1, 0], 0.8, atol=1e-5)

    ao = np.full((8, 8, 3), 0.5, dtype=np.float32)
    ao_pow = apply_adjustments(ao, MapType.AO, MapAdjustments(ao_intensity=2.0))
    assert np.isclose(ao_pow[0, 0, 0], 0.25, atol=1e-5)

    op = np.zeros((8, 8, 3), dtype=np.float32)
    op[:, :4, :] = 0.3
    op[:, 4:, :] = 0.7
    op_cut = apply_adjustments(op, MapType.OPACITY, MapAdjustments(alpha_cutoff=0.5))
    assert np.isclose(op_cut[0, 0, 0], 0.0, atol=1e-5)
    assert np.isclose(op_cut[0, 7, 0], 1.0, atol=1e-5)

    em = np.full((8, 8, 3), 0.4, dtype=np.float32)
    em_boost = apply_adjustments(em, MapType.EMISSION, MapAdjustments(emission_intensity=2.5))
    assert em_boost[0, 0, 0] > em[0, 0, 0]

    nrm = np.full((16, 16, 3), [0.8, 0.5, 0.8], dtype=np.float32)
    nrm_adj = apply_adjustments(nrm, MapType.NORMAL, MapAdjustments(blur=1.5, normal_strength=2.0))
    vecs = nrm_adj * 2.0 - 1.0
    assert np.allclose(np.linalg.norm(vecs, axis=2), 1.0, atol=1e-4)

    # Diffuse Delighting flattens uneven illumination gradient while preserving chromatic tint
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
    illum = (0.35 + 0.55 * (xx / 63.0))[:, :, None]
    tinted = np.clip(np.repeat(illum, 3, axis=2) * np.array([1.0, 0.45, 0.3], dtype=np.float32), 0.0, 1.0)
    delighted = apply_adjustments(
        tinted,
        MapType.ALBEDO,
        MapAdjustments(light_equalize=0.85, remove_shadow=0.6, remove_highlight=0.6),
    )
    spread_before = float(tinted[:, :, 0].max() - tinted[:, :, 0].min())
    spread_after = float(delighted[:, :, 0].max() - delighted[:, :, 0].min())
    assert spread_after < spread_before * 0.7
    assert delighted[32, 32, 0] > delighted[32, 32, 1] > delighted[32, 32, 2]
