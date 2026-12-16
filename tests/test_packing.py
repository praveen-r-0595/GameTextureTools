"""Tests for channel packing, unpacking, 16-bit export, and batch material packing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from gtt.core.io import load_image
from gtt.core.models import (
    ChannelBinding,
    CustomPackConfig,
    EnginePreset,
    ExportSettings,
    MapType,
    NormalFormat,
    SlotState,
)
from gtt.core.packing import (
    batch_pack_folders,
    build_packed_outputs,
    export_packed_textures,
    unpack_packed_texture,
)


def _slot(mt: MapType, arr: np.ndarray, norm_fmt: NormalFormat = NormalFormat.DIRECTX) -> SlotState:
    return SlotState(map_type=mt, source_image=arr.astype(np.float32), preview_image=arr.astype(np.float32), normal_format=norm_fmt)


def test_engine_presets_custom_pack_and_unpack(tmp_path: Path) -> None:
    slots = {mt: SlotState(mt) for mt in MapType}
    slots[MapType.ALBEDO] = _slot(MapType.ALBEDO, np.full((32, 32, 3), 0.8, dtype=np.float32))
    slots[MapType.ROUGHNESS] = _slot(MapType.ROUGHNESS, np.full((32, 32, 3), 0.25, dtype=np.float32))
    slots[MapType.METALLIC] = _slot(MapType.METALLIC, np.full((32, 32, 3), 0.9, dtype=np.float32))
    slots[MapType.HEIGHT] = _slot(MapType.HEIGHT, np.full((32, 32, 3), 0.6, dtype=np.float32))
    slots[MapType.OPACITY] = _slot(MapType.OPACITY, np.full((32, 32, 3), 0.4, dtype=np.float32))
    nrm = np.full((32, 32, 3), 0.5, dtype=np.float32)
    nrm[:, :, 1] = 0.2
    nrm[:, :, 2] = 1.0
    slots[MapType.NORMAL] = _slot(MapType.NORMAL, nrm, NormalFormat.DIRECTX)

    ue = build_packed_outputs(slots, ExportSettings(material_name="Crate", preset=EnginePreset.UNREAL_ORM))
    assert np.isclose(ue["Crate_ORM"][0, 0, 0], 1.0, atol=1e-4)
    assert np.isclose(ue["Crate_ORM"][0, 0, 1], 0.25, atol=1e-4)
    assert np.isclose(ue["Crate_ORM"][0, 0, 2], 0.9, atol=1e-4)

    hdrp = build_packed_outputs(slots, ExportSettings(material_name="Crate", preset=EnginePreset.UNITY_HDRP))
    assert np.isclose(hdrp["Crate_MaskMap"][0, 0, 3], 0.75, atol=1e-4)
    assert np.isclose(hdrp["Crate_Normal"][0, 0, 1], 0.8, atol=1e-4)

    unpacked = unpack_packed_texture(ue["Crate_ORM"], "ORM (Unreal / glTF)")
    assert np.allclose(unpacked[MapType.AO], 1.0, atol=1e-4)
    assert np.allclose(unpacked[MapType.ROUGHNESS], 0.25, atol=1e-4)
    assert np.allclose(unpacked[MapType.METALLIC], 0.9, atol=1e-4)

    custom = CustomPackConfig(
        suffix="RMA",
        r=ChannelBinding(MapType.ROUGHNESS, False, 0.5),
        g=ChannelBinding(MapType.METALLIC, False, 0.0),
        b=ChannelBinding(MapType.AO, False, 1.0),
        a=None,
    )
    out_dir = tmp_path / "exp"
    written = export_packed_textures(
        slots,
        ExportSettings(
            material_name="Crate",
            output_dir=out_dir,
            preset=EnginePreset.CUSTOM,
            resolution="64",
            file_format="PNG",
            bit_depth=16,
            custom_pack=custom,
        ),
    )
    assert len(written) == 3
    reloaded = load_image(out_dir / "Crate_RMA.png")
    assert reloaded.shape[:2] == (64, 64)
    assert (out_dir / "Crate_RMA.png").read_bytes()[24] == 16


def test_batch_pack_folders(tmp_path: Path) -> None:
    mat_root = tmp_path / "mats"
    for name in ("Brick", "Metal"):
        sub = mat_root / name
        sub.mkdir(parents=True)
        Image.fromarray(np.full((16, 16, 3), 128, dtype=np.uint8)).save(sub / f"{name}_BaseColor.png")
        Image.fromarray(np.full((16, 16, 3), 90, dtype=np.uint8)).save(sub / f"{name}_Roughness.png")

    out_root = tmp_path / "batch_out"
    res = batch_pack_folders(
        mat_root,
        out_root,
        ExportSettings(preset=EnginePreset.UNREAL_ORM),
    )
    assert len(res) == 2 and all(err is None for _, _, err in res)
    assert (out_root / "Brick" / "Brick_ORM.png").exists()
    assert (out_root / "Metal" / "Metal_BaseColor.png").exists()
