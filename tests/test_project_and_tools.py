"""Tests for .gtt project save/load, INDIVIDUAL export preset, and normal-safe photo transforms."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from gtt.core.generators import crop_to_square, flip_image, generate_multiscale_normal, rotate_90_cw
from gtt.core.models import (
    EnginePreset,
    ExportSettings,
    MapAdjustments,
    MapType,
    NormalFormat,
    SlotState,
)
from gtt.core.packing import build_packed_outputs
from gtt.core.project_io import load_project, save_project


def test_project_save_load_roundtrip(tmp_path: Path) -> None:
    albedo = np.full((32, 32, 3), [0.8, 0.3, 0.2], dtype=np.float32)
    height = np.full((32, 32, 3), 0.6, dtype=np.float32)
    slots = {mt: SlotState(mt) for mt in MapType}
    slots[MapType.ALBEDO] = SlotState(
        MapType.ALBEDO,
        path=None,  # in-memory / generated -> saved into companion _maps folder
        source_image=albedo,
        preview_image=albedo,
        generated=False,
        adjustments=MapAdjustments(brightness=0.1, saturation=1.2, light_equalize=0.5),
    )
    slots[MapType.HEIGHT] = SlotState(
        MapType.HEIGHT,
        path=None,
        source_image=height,
        preview_image=height,
        generated=True,
        normal_format=NormalFormat.OPENGL,
    )

    settings = ExportSettings(
        material_name="CastleBrick",
        output_dir=tmp_path / "out",
        preset=EnginePreset.INDIVIDUAL,
        resolution="2048",
        file_format="PNG",
        bit_depth=16,
    )
    proj = save_project(tmp_path / "castle.gtt", slots, settings)
    assert proj.is_file()
    assert (tmp_path / "castle_maps" / "albedo.png").is_file()
    assert (tmp_path / "castle_maps" / "height.png").is_file()

    snaps, meta = load_project(proj)
    assert meta["material_name"] == "CastleBrick"
    assert meta["preset"] == EnginePreset.INDIVIDUAL.value
    assert meta["bit_depth"] == 16
    assert abs(snaps[MapType.ALBEDO].adjustments.light_equalize - 0.5) < 1e-5
    assert snaps[MapType.HEIGHT].generated is True
    assert snaps[MapType.HEIGHT].normal_format == NormalFormat.OPENGL
    assert np.allclose(snaps[MapType.ALBEDO].source_image, albedo, atol=0.01)


def test_transforms_and_individual_export() -> None:
    rect = np.zeros((32, 64, 3), dtype=np.float32)
    rect[:, 16:48] = 0.8
    sq = crop_to_square(rect)
    assert sq.shape == (32, 32, 3)

    # Normal rotation 90 CW + flip X/Y maintain unit length & proper slope orientation
    dim = 64
    yy, xx = np.mgrid[0:dim, 0:dim].astype(np.float32)
    asym = np.exp(-(((xx - 20.0) ** 2 + (yy - 32.0) ** 2) / (2.0 * 6.0**2)))  # bump left of center
    asym_rgb = np.repeat(asym[:, :, None], 3, axis=2)

    for fmt in (NormalFormat.DIRECTX, NormalFormat.OPENGL):
        nrm = generate_multiscale_normal(asym_rgb, strength=4.0, normal_format=fmt, seamless=True)
        # Rotate bump 90 CW: bump at (x=20, y=32) moves to (x'=31, y'=20) above center!
        rot_img = rotate_90_cw(asym_rgb)
        expected_nrm = generate_multiscale_normal(rot_img, strength=4.0, normal_format=fmt, seamless=True)
        rot_nrm = rotate_90_cw(nrm, is_normal=True, normal_format=fmt)
        assert np.allclose(np.linalg.norm(rot_nrm * 2.0 - 1.0, axis=2), 1.0, atol=1e-4)
        # Check strong slope sign agreement around rotated peak
        assert float(rot_nrm[14, 31, 1] - 0.5) * float(expected_nrm[14, 31, 1] - 0.5) > 0.0

        fh = flip_image(nrm, horizontal=True, is_normal=True)
        assert np.allclose(np.linalg.norm(fh * 2.0 - 1.0, axis=2), 1.0, atol=1e-4)
        fv = flip_image(nrm, horizontal=False, is_normal=True)
        assert np.allclose(np.linalg.norm(fv * 2.0 - 1.0, axis=2), 1.0, atol=1e-4)

    slots = {mt: SlotState(mt) for mt in MapType}
    for mt in (MapType.ALBEDO, MapType.NORMAL, MapType.ROUGHNESS, MapType.EDGE):
        arr = np.full((16, 16, 3), 0.5, dtype=np.float32)
        slots[mt] = SlotState(mt, source_image=arr, preview_image=arr)
    outputs = build_packed_outputs(
        slots,
        ExportSettings(material_name="Test", preset=EnginePreset.INDIVIDUAL),
        preview_mode=True,
    )
    assert set(outputs.keys()) == {"Test_BaseColor", "Test_Normal", "Test_Roughness", "Test_Edge"}
