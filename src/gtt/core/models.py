"""Streamlined data models for Game Texture Tools."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

import numpy as np


class MapType(str, Enum):
    """Supported PBR texture map slots."""

    ALBEDO = "albedo"
    NORMAL = "normal"
    ROUGHNESS = "roughness"
    METALLIC = "metallic"
    AO = "ao"
    HEIGHT = "height"
    SCULPT_ALPHA = "sculpt_alpha"
    EMISSION = "emission"
    OPACITY = "opacity"
    EDGE = "edge"

    @property
    def label(self) -> str:
        return _MAP_LABELS[self]

    @property
    def default_scalar(self) -> float:
        return _MAP_DEFAULT_SCALARS[self]

    @property
    def is_srgb(self) -> bool:
        return self in {MapType.ALBEDO, MapType.EMISSION}


_MAP_LABELS: dict[MapType, str] = {
    MapType.ALBEDO: "Albedo",
    MapType.NORMAL: "Normal",
    MapType.ROUGHNESS: "Roughness",
    MapType.METALLIC: "Metallic",
    MapType.AO: "AO",
    MapType.HEIGHT: "Height",
    MapType.SCULPT_ALPHA: "Sculpt Alpha",
    MapType.EMISSION: "Emission",
    MapType.OPACITY: "Opacity",
    MapType.EDGE: "Edge",
}

_MAP_DEFAULT_SCALARS: dict[MapType, float] = {
    MapType.ALBEDO: 0.5,
    MapType.NORMAL: 0.5,
    MapType.ROUGHNESS: 0.5,
    MapType.METALLIC: 0.0,
    MapType.AO: 1.0,
    MapType.HEIGHT: 0.5,
    MapType.SCULPT_ALPHA: 0.0,
    MapType.EMISSION: 0.0,
    MapType.OPACITY: 1.0,
    MapType.EDGE: 0.5,
}


class NormalFormat(str, Enum):
    """Tangent-space normal map green-channel convention."""

    DIRECTX = "DirectX"
    OPENGL = "OpenGL"


class LightingPreset(str, Enum):
    """3D PBR preview studio lighting presets."""

    STUDIO_SOFTBOX = "Studio Softbox"
    OUTDOOR_SUN = "Outdoor Sun"
    DARK_RIM = "Dark Rim"

    @property
    def shader_index(self) -> int:
        return {
            LightingPreset.STUDIO_SOFTBOX: 0,
            LightingPreset.OUTDOOR_SUN: 1,
            LightingPreset.DARK_RIM: 2,
        }[self]


@dataclass
class MapAdjustments:
    """Non-destructive per-map adjustments and contextual properties."""

    brightness: float = 0.0
    contrast: float = 1.0
    invert: bool = False
    pbr_albedo_clamp: bool = False
    normal_strength: float = 1.0
    flip_green: bool = False
    saturation: float = 1.0
    hue_shift: float = 0.0
    blur: float = 0.0
    range_min: float = 0.0
    range_max: float = 1.0
    ao_intensity: float = 1.0
    alpha_cutoff: float = 0.0
    emission_intensity: float = 1.0
    remove_shadow: float = 0.0
    remove_highlight: float = 0.0
    light_equalize: float = 0.0

    def is_default(self) -> bool:
        return (
            abs(self.brightness) < 1e-6
            and abs(self.contrast - 1.0) < 1e-6
            and not self.invert
            and not self.pbr_albedo_clamp
            and abs(self.normal_strength - 1.0) < 1e-6
            and not self.flip_green
            and abs(self.saturation - 1.0) < 1e-6
            and abs(self.hue_shift) < 1e-6
            and abs(self.blur) < 1e-6
            and abs(self.range_min) < 1e-6
            and abs(self.range_max - 1.0) < 1e-6
            and abs(self.ao_intensity - 1.0) < 1e-6
            and abs(self.alpha_cutoff) < 1e-6
            and abs(self.emission_intensity - 1.0) < 1e-6
            and abs(self.remove_shadow) < 1e-6
            and abs(self.remove_highlight) < 1e-6
            and abs(self.light_equalize) < 1e-6
        )

    def reset(self) -> None:
        self.brightness = 0.0
        self.contrast = 1.0
        self.invert = False
        self.pbr_albedo_clamp = False
        self.normal_strength = 1.0
        self.flip_green = False
        self.saturation = 1.0
        self.hue_shift = 0.0
        self.blur = 0.0
        self.range_min = 0.0
        self.range_max = 1.0
        self.ao_intensity = 1.0
        self.alpha_cutoff = 0.0
        self.emission_intensity = 1.0
        self.remove_shadow = 0.0
        self.remove_highlight = 0.0
        self.light_equalize = 0.0

    def clone(self) -> "MapAdjustments":
        return MapAdjustments(
            brightness=self.brightness,
            contrast=self.contrast,
            invert=self.invert,
            pbr_albedo_clamp=self.pbr_albedo_clamp,
            normal_strength=self.normal_strength,
            flip_green=self.flip_green,
            saturation=self.saturation,
            hue_shift=self.hue_shift,
            blur=self.blur,
            range_min=self.range_min,
            range_max=self.range_max,
            ao_intensity=self.ao_intensity,
            alpha_cutoff=self.alpha_cutoff,
            emission_intensity=self.emission_intensity,
            remove_shadow=self.remove_shadow,
            remove_highlight=self.remove_highlight,
            light_equalize=self.light_equalize,
        )


@dataclass
class SlotState:
    """State for a single PBR texture slot."""

    map_type: MapType
    path: Optional[Path] = None
    source_image: Optional[np.ndarray] = None
    preview_image: Optional[np.ndarray] = None
    generated: bool = False
    normal_format: NormalFormat = NormalFormat.DIRECTX
    adjustments: MapAdjustments = field(default_factory=MapAdjustments)

    @property
    def is_loaded(self) -> bool:
        return self.source_image is not None

    @property
    def resolution(self) -> Optional[tuple[int, int]]:
        if self.source_image is None:
            return None
        h, w = self.source_image.shape[:2]
        return (w, h)

    def clear(self) -> None:
        self.path = None
        self.source_image = None
        self.preview_image = None
        self.generated = False
        self.normal_format = NormalFormat.DIRECTX
        self.adjustments.reset()


@dataclass
class ChannelBinding:
    """Mapping for one packed output channel (R, G, B, or A)."""

    source: Optional[MapType] = None
    invert: bool = False
    default_value: float = 0.0


@dataclass
class CustomPackConfig:
    """User-defined 3- or 4-channel texture pack layout."""

    suffix: str = "Packed"
    r: ChannelBinding = field(default_factory=lambda: ChannelBinding(MapType.AO, False, 1.0))
    g: ChannelBinding = field(default_factory=lambda: ChannelBinding(MapType.ROUGHNESS, False, 0.5))
    b: ChannelBinding = field(default_factory=lambda: ChannelBinding(MapType.METALLIC, False, 0.0))
    a: Optional[ChannelBinding] = field(default_factory=lambda: ChannelBinding(None, False, 1.0))


class EnginePreset(str, Enum):
    """Supported engine packing presets."""

    UNREAL_ORM = "Unreal Engine (ORM)"
    UNITY_URP = "Unity URP / Standard"
    UNITY_HDRP = "Unity HDRP"
    GODOT_GLTF = "Godot / glTF 2.0"
    INDIVIDUAL = "Individual Maps (Unpacked)"
    CUSTOM = "Custom Channel Pack"

    @property
    def target_normal_format(self) -> NormalFormat:
        if self in (EnginePreset.UNREAL_ORM, EnginePreset.INDIVIDUAL):
            return NormalFormat.DIRECTX
        return NormalFormat.OPENGL

    @property
    def summary(self) -> str:
        return _PRESET_SUMMARIES[self]


_PRESET_SUMMARIES: dict[EnginePreset, str] = {
    EnginePreset.UNREAL_ORM: "BaseColor • Normal (DX) • ORM (AO/Rough/Metal)",
    EnginePreset.UNITY_URP: "Albedo (RGBA) • MetallicSmoothness • Normal (GL)",
    EnginePreset.UNITY_HDRP: "BaseMap (RGBA) • MaskMap (M/AO/H/Smooth) • Normal (GL)",
    EnginePreset.GODOT_GLTF: "Albedo (RGBA) • ORM (AO/Rough/Metal) • Normal (GL)",
    EnginePreset.INDIVIDUAL: "Separate Albedo • Normal • Rough • Metal • AO • Height • Sculpt Alpha • Edge",
    EnginePreset.CUSTOM: "BaseColor • Normal • Custom R/G/B/(A) texture",
}


@dataclass
class ExportSettings:
    """Configuration for packing and exporting textures."""

    material_name: str = "Material"
    output_dir: Path = field(default_factory=lambda: Path("output"))
    preset: EnginePreset = EnginePreset.UNREAL_ORM
    resolution: str = "Original"
    file_format: str = "PNG"
    bit_depth: int = 8
    normal_override: str = "Auto"
    pbr_clamp_albedo: bool = False
    custom_pack: CustomPackConfig = field(default_factory=CustomPackConfig)
