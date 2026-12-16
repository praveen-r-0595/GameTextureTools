"""Self-contained .gtt project save and load (JSON metadata + companion PNGs)."""

from __future__ import annotations

import json
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

from gtt.core.io import load_image, make_preview_proxy, save_image
from gtt.core.models import (
    ExportSettings,
    MapAdjustments,
    MapType,
    NormalFormat,
    SlotState,
)
from gtt.core.state import SlotSnapshot


def save_project(
    project_path: Path,
    slots: dict[MapType, SlotState],
    settings: ExportSettings,
) -> Path:
    """Save studio state + any in-memory/generated maps to a .gtt project file."""
    project_path = project_path.with_suffix(".gtt")
    project_path.parent.mkdir(parents=True, exist_ok=True)
    maps_dir = project_path.parent / f"{project_path.stem}_maps"

    serialized_slots: dict[str, Any] = {}
    for mt, slot in slots.items():
        if not slot.is_loaded or slot.source_image is None:
            continue

        src_path = slot.path
        if src_path is not None and src_path.is_file():
            try:
                rel = src_path.resolve().relative_to(project_path.parent.resolve())
                stored_path = rel.as_posix()
            except ValueError:
                stored_path = str(src_path.resolve())
        else:
            maps_dir.mkdir(parents=True, exist_ok=True)
            depth = 16 if mt in (MapType.HEIGHT, MapType.SCULPT_ALPHA) else 8
            saved = save_image(slot.source_image, maps_dir / mt.value, "PNG", bit_depth=depth)
            stored_path = saved.relative_to(project_path.parent).as_posix()

        serialized_slots[mt.value] = {
            "path": stored_path,
            "generated": bool(slot.generated),
            "normal_format": slot.normal_format.value,
            "adjustments": asdict(slot.adjustments),
        }

    payload = {
        "version": 1,
        "material_name": settings.material_name,
        "export_settings": {
            "preset": settings.preset.value,
            "resolution": settings.resolution,
            "file_format": settings.file_format,
            "bit_depth": int(settings.bit_depth),
            "output_dir": str(settings.output_dir),
            "pbr_clamp_albedo": bool(settings.pbr_clamp_albedo),
        },
        "slots": serialized_slots,
    }
    project_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return project_path


def load_project(project_path: Path) -> tuple[dict[MapType, SlotSnapshot], dict[str, Any]]:
    """Load a .gtt project file into (snapshots_by_map, settings_meta)."""
    raw = json.loads(project_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Invalid .gtt project file format.")

    valid_adj_fields = {f.name for f in fields(MapAdjustments)}
    base_dir = project_path.parent
    snapshots: dict[MapType, SlotSnapshot] = {}

    for mt_key, entry in (raw.get("slots") or {}).items():
        try:
            mt = MapType(mt_key)
        except ValueError:
            continue
        raw_path = Path(str(entry.get("path", "")))
        resolved = raw_path if raw_path.is_absolute() else (base_dir / raw_path)
        if not resolved.is_file():
            continue

        img = load_image(resolved)
        adj_raw = entry.get("adjustments") or {}
        adj_filtered = {k: v for k, v in adj_raw.items() if k in valid_adj_fields}
        norm_fmt = NormalFormat(entry.get("normal_format", NormalFormat.DIRECTX.value))

        snapshots[mt] = SlotSnapshot(
            path=resolved,
            source_image=img,
            preview_image=make_preview_proxy(img, map_type=mt),
            generated=bool(entry.get("generated", False)),
            normal_format=norm_fmt,
            adjustments=MapAdjustments(**adj_filtered),
        )

    exp_meta = dict(raw.get("export_settings") or {})
    exp_meta["material_name"] = str(raw.get("material_name") or "Material")
    return snapshots, exp_meta
