"""Channel packing, unpacking, export, and batch material packing."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import numpy as np

from gtt.core.color import PBR_ALBEDO_MAX, PBR_ALBEDO_MIN, apply_adjustments, to_luminance
from gtt.core.io import (
    collect_image_files,
    detect_map_type,
    infer_material_name,
    load_image,
    resize_image,
    save_image,
)
from gtt.core.models import (
    ChannelBinding,
    CustomPackConfig,
    EnginePreset,
    ExportSettings,
    MapType,
    NormalFormat,
    SlotState,
)

UNPACK_LAYOUTS: tuple[str, ...] = (
    "ORM (Unreal / glTF)",
    "MaskMap (Unity HDRP)",
    "MetallicSmoothness (Unity URP)",
    "RMA (Rough/Metal/AO)",
)


def unpack_packed_texture(img: np.ndarray, layout: str) -> dict[MapType, np.ndarray]:
    """Split a channel-packed texture into individual PBR grayscale maps."""
    c = img.shape[2]

    def _ch(idx: int, invert: bool = False) -> np.ndarray:
        arr = img[:, :, idx] if idx < c else np.ones(img.shape[:2], dtype=np.float32)
        if invert:
            arr = 1.0 - arr
        return np.ascontiguousarray(np.repeat(np.clip(arr, 0.0, 1.0)[:, :, None], 3, axis=2), dtype=np.float32)

    if layout == "ORM (Unreal / glTF)":
        return {MapType.AO: _ch(0), MapType.ROUGHNESS: _ch(1), MapType.METALLIC: _ch(2)}
    if layout == "MaskMap (Unity HDRP)":
        out = {MapType.METALLIC: _ch(0), MapType.AO: _ch(1), MapType.HEIGHT: _ch(2)}
        if c >= 4:
            out[MapType.ROUGHNESS] = _ch(3, invert=True)
        return out
    if layout == "MetallicSmoothness (Unity URP)":
        out = {MapType.METALLIC: _ch(0)}
        if c >= 4:
            out[MapType.ROUGHNESS] = _ch(3, invert=True)
        return out
    if layout == "RMA (Rough/Metal/AO)":
        return {MapType.ROUGHNESS: _ch(0), MapType.METALLIC: _ch(1), MapType.AO: _ch(2)}
    raise ValueError(f"Unknown unpack layout: {layout}")


def _resolve_target_size(
    slots: dict[MapType, SlotState],
    resolution: str,
    preview_mode: bool,
) -> tuple[int, int]:
    if resolution != "Original":
        dim = int(resolution)
        if preview_mode:
            dim = min(dim, 1024)
        return (dim, dim)

    best_w, best_h = 0, 0
    for slot in slots.values():
        img = slot.preview_image if preview_mode else slot.source_image
        if img is not None:
            h, w = img.shape[:2]
            if w * h > best_w * best_h:
                best_w, best_h = w, h

    if best_w == 0 or best_h == 0:
        return (512, 512) if preview_mode else (1024, 1024)

    if preview_mode and max(best_w, best_h) > 1024:
        scale = 1024.0 / float(max(best_w, best_h))
        return (max(1, int(round(best_w * scale))), max(1, int(round(best_h * scale))))
    return (best_w, best_h)


def _get_evaluated_map(
    slots: dict[MapType, SlotState],
    map_type: MapType,
    target_size: tuple[int, int],
    preview_mode: bool,
    extra_pbr_clamp: bool = False,
) -> Optional[np.ndarray]:
    slot = slots.get(map_type)
    if slot is None or not slot.is_loaded:
        return None
    base = slot.preview_image if (preview_mode and slot.preview_image is not None) else slot.source_image
    if base is None:
        return None
    adjusted = apply_adjustments(base, map_type, slot.adjustments)
    if map_type == MapType.ALBEDO and extra_pbr_clamp:
        adjusted = adjusted.copy()
        adjusted[:, :, :3] = np.clip(adjusted[:, :, :3], PBR_ALBEDO_MIN, PBR_ALBEDO_MAX)
    return resize_image(adjusted, target_size, map_type=map_type)


def _get_channel(
    slots: dict[MapType, SlotState],
    binding: ChannelBinding,
    target_size: tuple[int, int],
    preview_mode: bool,
) -> np.ndarray:
    h, w = target_size[1], target_size[0]
    if binding.source is None:
        return np.full((h, w), binding.default_value, dtype=np.float32)

    img = _get_evaluated_map(slots, binding.source, target_size, preview_mode)
    if img is None:
        val = 1.0 - binding.default_value if binding.invert else binding.default_value
        return np.full((h, w), val, dtype=np.float32)

    ch = to_luminance(img, is_srgb=binding.source.is_srgb)
    if binding.invert:
        ch = 1.0 - ch
    return np.clip(ch, 0.0, 1.0).astype(np.float32)


def _pack_channels(
    slots: dict[MapType, SlotState],
    r_bind: ChannelBinding,
    g_bind: ChannelBinding,
    b_bind: ChannelBinding,
    a_bind: Optional[ChannelBinding],
    target_size: tuple[int, int],
    preview_mode: bool,
) -> np.ndarray:
    channels = [
        _get_channel(slots, r_bind, target_size, preview_mode),
        _get_channel(slots, g_bind, target_size, preview_mode),
        _get_channel(slots, b_bind, target_size, preview_mode),
    ]
    if a_bind is not None:
        channels.append(_get_channel(slots, a_bind, target_size, preview_mode))
    return np.ascontiguousarray(np.stack(channels, axis=2), dtype=np.float32)


def _prepare_normal_for_target(
    slots: dict[MapType, SlotState],
    target_size: tuple[int, int],
    target_format: NormalFormat,
    preview_mode: bool,
) -> Optional[np.ndarray]:
    slot = slots.get(MapType.NORMAL)
    if slot is None or not slot.is_loaded:
        return None
    normal = _get_evaluated_map(slots, MapType.NORMAL, target_size, preview_mode)
    if normal is None:
        return None
    rgb = normal[:, :, :3].copy()
    effective_source_gl = (slot.normal_format == NormalFormat.OPENGL) ^ slot.adjustments.flip_green
    effective_source_format = NormalFormat.OPENGL if effective_source_gl else NormalFormat.DIRECTX
    if effective_source_format != target_format:
        rgb[:, :, 1] = 1.0 - rgb[:, :, 1]
    return np.ascontiguousarray(rgb, dtype=np.float32)


def _resolve_target_normal_format(settings: ExportSettings) -> NormalFormat:
    if settings.normal_override == NormalFormat.DIRECTX.value:
        return NormalFormat.DIRECTX
    if settings.normal_override == NormalFormat.OPENGL.value:
        return NormalFormat.OPENGL
    return settings.preset.target_normal_format


def _combine_albedo_opacity(
    slots: dict[MapType, SlotState],
    target_size: tuple[int, int],
    preview_mode: bool,
    extra_pbr_clamp: bool,
) -> Optional[np.ndarray]:
    albedo = _get_evaluated_map(
        slots, MapType.ALBEDO, target_size, preview_mode, extra_pbr_clamp=extra_pbr_clamp
    )
    if albedo is None:
        return None
    rgb = albedo[:, :, :3]
    opacity_slot = slots.get(MapType.OPACITY)
    if opacity_slot is not None and opacity_slot.is_loaded:
        opa = _get_channel(
            slots, ChannelBinding(MapType.OPACITY, False, 1.0), target_size, preview_mode
        )
        return np.ascontiguousarray(np.concatenate([rgb, opa[:, :, None]], axis=2), dtype=np.float32)
    if albedo.shape[2] == 4:
        return albedo
    return np.ascontiguousarray(rgb, dtype=np.float32)


def build_packed_outputs(
    slots: dict[MapType, SlotState],
    settings: ExportSettings,
    preview_mode: bool = False,
) -> dict[str, np.ndarray]:
    """Build all packed output textures as an ordered {filename_stem: float32_array} dict."""
    base_name = settings.material_name.strip() or "Material"
    target_size = _resolve_target_size(slots, settings.resolution, preview_mode)
    target_normal = _resolve_target_normal_format(settings)
    outputs: dict[str, np.ndarray] = {}

    preset = settings.preset
    has_orm_sources = any(
        slots[m].is_loaded for m in (MapType.AO, MapType.ROUGHNESS, MapType.METALLIC) if m in slots
    )

    if preset == EnginePreset.UNREAL_ORM:
        albedo = _get_evaluated_map(
            slots, MapType.ALBEDO, target_size, preview_mode, extra_pbr_clamp=settings.pbr_clamp_albedo
        )
        if albedo is not None:
            outputs[f"{base_name}_BaseColor"] = albedo[:, :, :3]
        normal = _prepare_normal_for_target(slots, target_size, target_normal, preview_mode)
        if normal is not None:
            outputs[f"{base_name}_Normal"] = normal
        if has_orm_sources:
            outputs[f"{base_name}_ORM"] = _pack_channels(
                slots,
                ChannelBinding(MapType.AO, False, 1.0),
                ChannelBinding(MapType.ROUGHNESS, False, 0.5),
                ChannelBinding(MapType.METALLIC, False, 0.0),
                None,
                target_size,
                preview_mode,
            )
        for map_type, suffix in (
            (MapType.EMISSION, "Emissive"),
            (MapType.HEIGHT, "Height"),
            (MapType.SCULPT_ALPHA, "SculptAlpha"),
            (MapType.EDGE, "Edge"),
            (MapType.OPACITY, "Opacity"),
        ):
            extra = _get_evaluated_map(slots, map_type, target_size, preview_mode)
            if extra is not None:
                outputs[f"{base_name}_{suffix}"] = extra[:, :, :3]

    elif preset == EnginePreset.UNITY_URP:
        albedo = _combine_albedo_opacity(
            slots, target_size, preview_mode, settings.pbr_clamp_albedo
        )
        if albedo is not None:
            outputs[f"{base_name}_Albedo"] = albedo
        normal = _prepare_normal_for_target(slots, target_size, target_normal, preview_mode)
        if normal is not None:
            outputs[f"{base_name}_Normal"] = normal
        if slots.get(MapType.METALLIC, SlotState(MapType.METALLIC)).is_loaded or slots.get(
            MapType.ROUGHNESS, SlotState(MapType.ROUGHNESS)
        ).is_loaded:
            outputs[f"{base_name}_MetallicSmoothness"] = _pack_channels(
                slots,
                ChannelBinding(MapType.METALLIC, False, 0.0),
                ChannelBinding(None, False, 0.0),
                ChannelBinding(None, False, 0.0),
                ChannelBinding(MapType.ROUGHNESS, True, 0.5),
                target_size,
                preview_mode,
            )
        for map_type, suffix in (
            (MapType.AO, "AO"),
            (MapType.HEIGHT, "Height"),
            (MapType.SCULPT_ALPHA, "SculptAlpha"),
            (MapType.EDGE, "Edge"),
            (MapType.EMISSION, "Emission"),
        ):
            extra = _get_evaluated_map(slots, map_type, target_size, preview_mode)
            if extra is not None:
                outputs[f"{base_name}_{suffix}"] = extra[:, :, :3]

    elif preset == EnginePreset.UNITY_HDRP:
        albedo = _combine_albedo_opacity(
            slots, target_size, preview_mode, settings.pbr_clamp_albedo
        )
        if albedo is not None:
            outputs[f"{base_name}_BaseMap"] = albedo
        normal = _prepare_normal_for_target(slots, target_size, target_normal, preview_mode)
        if normal is not None:
            outputs[f"{base_name}_Normal"] = normal
        has_mask = any(
            slots[m].is_loaded
            for m in (MapType.METALLIC, MapType.AO, MapType.HEIGHT, MapType.ROUGHNESS)
            if m in slots
        )
        if has_mask:
            outputs[f"{base_name}_MaskMap"] = _pack_channels(
                slots,
                ChannelBinding(MapType.METALLIC, False, 0.0),
                ChannelBinding(MapType.AO, False, 1.0),
                ChannelBinding(MapType.HEIGHT, False, 0.5),
                ChannelBinding(MapType.ROUGHNESS, True, 0.5),
                target_size,
                preview_mode,
            )
        for map_type, suffix in (
            (MapType.EMISSION, "Emissive"),
            (MapType.SCULPT_ALPHA, "SculptAlpha"),
            (MapType.EDGE, "Edge"),
        ):
            extra = _get_evaluated_map(slots, map_type, target_size, preview_mode)
            if extra is not None:
                outputs[f"{base_name}_{suffix}"] = extra[:, :, :3]

    elif preset == EnginePreset.GODOT_GLTF:
        albedo = _combine_albedo_opacity(
            slots, target_size, preview_mode, settings.pbr_clamp_albedo
        )
        if albedo is not None:
            outputs[f"{base_name}_Albedo"] = albedo
        normal = _prepare_normal_for_target(slots, target_size, target_normal, preview_mode)
        if normal is not None:
            outputs[f"{base_name}_Normal"] = normal
        if has_orm_sources:
            outputs[f"{base_name}_ORM"] = _pack_channels(
                slots,
                ChannelBinding(MapType.AO, False, 1.0),
                ChannelBinding(MapType.ROUGHNESS, False, 0.5),
                ChannelBinding(MapType.METALLIC, False, 0.0),
                None,
                target_size,
                preview_mode,
            )
        for map_type, suffix in (
            (MapType.EMISSION, "Emission"),
            (MapType.HEIGHT, "Height"),
            (MapType.SCULPT_ALPHA, "SculptAlpha"),
            (MapType.EDGE, "Edge"),
        ):
            extra = _get_evaluated_map(slots, map_type, target_size, preview_mode)
            if extra is not None:
                outputs[f"{base_name}_{suffix}"] = extra[:, :, :3]

    elif preset == EnginePreset.INDIVIDUAL:
        albedo = _get_evaluated_map(
            slots, MapType.ALBEDO, target_size, preview_mode, extra_pbr_clamp=settings.pbr_clamp_albedo
        )
        if albedo is not None:
            outputs[f"{base_name}_BaseColor"] = albedo
        normal = _prepare_normal_for_target(slots, target_size, target_normal, preview_mode)
        if normal is not None:
            outputs[f"{base_name}_Normal"] = normal
        for map_type, suffix in (
            (MapType.ROUGHNESS, "Roughness"),
            (MapType.METALLIC, "Metallic"),
            (MapType.AO, "AO"),
            (MapType.HEIGHT, "Height"),
            (MapType.SCULPT_ALPHA, "SculptAlpha"),
            (MapType.EDGE, "Edge"),
            (MapType.EMISSION, "Emissive"),
            (MapType.OPACITY, "Opacity"),
        ):
            extra = _get_evaluated_map(slots, map_type, target_size, preview_mode)
            if extra is not None:
                outputs[f"{base_name}_{suffix}"] = extra[:, :, :3]

    elif preset == EnginePreset.CUSTOM:
        cfg: CustomPackConfig = settings.custom_pack
        suffix = cfg.suffix.strip() or "Packed"
        albedo = _get_evaluated_map(
            slots, MapType.ALBEDO, target_size, preview_mode, extra_pbr_clamp=settings.pbr_clamp_albedo
        )
        if albedo is not None:
            outputs[f"{base_name}_BaseColor"] = albedo[:, :, :3]
        normal = _prepare_normal_for_target(slots, target_size, target_normal, preview_mode)
        if normal is not None:
            outputs[f"{base_name}_Normal"] = normal
        outputs[f"{base_name}_{suffix}"] = _pack_channels(
            slots,
            cfg.r,
            cfg.g,
            cfg.b,
            cfg.a,
            target_size,
            preview_mode,
        )

    return outputs


def export_packed_textures(
    slots: dict[MapType, SlotState],
    settings: ExportSettings,
) -> list[Path]:
    """Pack and write all output textures to disk, returning the created paths."""
    outputs = build_packed_outputs(slots, settings, preview_mode=False)
    if not outputs:
        raise ValueError("No loaded texture maps to pack or export.")

    return [
        save_image(arr, settings.output_dir / stem, settings.file_format, settings.bit_depth)
        for stem, arr in outputs.items()
    ]


def discover_material_folders(root_dir: Path) -> list[Path]:
    """Find subfolders (or root_dir itself) that contain at least one recognized PBR texture."""
    if not root_dir.is_dir():
        return []
    matched_subdirs: list[Path] = []
    for child in sorted(root_dir.iterdir()):
        if not child.is_dir():
            continue
        files = collect_image_files([child])
        if any(detect_map_type(f)[0] is not None for f in files):
            matched_subdirs.append(child)
    if matched_subdirs:
        return matched_subdirs
    root_files = collect_image_files([root_dir])
    if any(detect_map_type(f)[0] is not None for f in root_files):
        return [root_dir]
    return []


def batch_pack_folders(
    root_dir: Path,
    output_root: Path,
    template_settings: ExportSettings,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> list[tuple[str, list[Path], Optional[str]]]:
    """Batch-load and pack all discovered material folders under root_dir."""
    folders = discover_material_folders(root_dir)
    results: list[tuple[str, list[Path], Optional[str]]] = []
    total = len(folders)

    for idx, folder in enumerate(folders, start=1):
        if progress_cb is not None:
            progress_cb(idx - 1, total, folder.name)
        try:
            files = collect_image_files([folder])
            slots: dict[MapType, SlotState] = {mt: SlotState(mt) for mt in MapType}
            matched_paths: list[Path] = []
            for file_path in files:
                mt, meta = detect_map_type(file_path)
                if mt is None:
                    continue
                img = load_image(file_path)
                slot = slots[mt]
                slot.path = file_path
                slot.source_image = img
                slot.preview_image = img
                if mt == MapType.NORMAL:
                    slot.normal_format = meta.get("normal_format", NormalFormat.DIRECTX)
                if meta.get("invert"):
                    slot.adjustments.invert = True
                matched_paths.append(file_path)

            inferred = infer_material_name(matched_paths)
            mat_name = folder.name if inferred == "Material" else inferred
            run_settings = ExportSettings(
                material_name=mat_name,
                output_dir=output_root / mat_name,
                preset=template_settings.preset,
                resolution=template_settings.resolution,
                file_format=template_settings.file_format,
                bit_depth=template_settings.bit_depth,
                normal_override=template_settings.normal_override,
                pbr_clamp_albedo=template_settings.pbr_clamp_albedo,
                custom_pack=template_settings.custom_pack,
            )
            written = export_packed_textures(slots, run_settings)
            results.append((folder.name, written, None))
        except Exception as exc:
            results.append((folder.name, [], str(exc)))

    if progress_cb is not None:
        progress_cb(total, total, "Complete")
    return results
