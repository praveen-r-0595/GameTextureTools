"""Single clean 304px right sidebar: Contextual Map Properties + Pack & Export."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from gtt.core.models import (
    ChannelBinding,
    CustomPackConfig,
    EnginePreset,
    ExportSettings,
    MapAdjustments,
    MapType,
    NormalFormat,
)
from gtt.core.state import ProjectController


class _ResetSlider(QSlider):
    def __init__(self, default_tick: int, on_reset: Callable[[], None], parent: Optional[QWidget] = None) -> None:
        super().__init__(Qt.Orientation.Horizontal, parent)
        self._default_tick = default_tick
        self._on_reset = on_reset

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        self.setValue(self._default_tick)
        self._on_reset()
        super().mouseDoubleClickEvent(event)


class CompactSlider(QWidget):
    """Slim labeled float slider with double-click reset."""

    valueChanged = Signal(float)

    def __init__(
        self,
        label: str,
        minimum: float,
        maximum: float,
        default: float,
        step: float = 0.01,
        decimals: int = 2,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._min = minimum
        self._step = step
        self._decimals = decimals

        max_tick = int(round((maximum - minimum) / step))
        default_tick = self._to_tick(default)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 1, 0, 1)
        layout.setSpacing(2)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        lbl = QLabel(label)
        self._val = QLabel(f"{default:.{decimals}f}")
        self._val.setObjectName("MutedText")
        top.addWidget(lbl)
        top.addStretch(1)
        top.addWidget(self._val)

        self._slider = _ResetSlider(default_tick, lambda: self.valueChanged.emit(self.value()), self)
        self._slider.setRange(0, max_tick)
        self._slider.setValue(default_tick)
        self._slider.valueChanged.connect(self._on_tick)

        layout.addLayout(top)
        layout.addWidget(self._slider)

    def _to_tick(self, value: float) -> int:
        return int(round((value - self._min) / self._step))

    def _from_tick(self, tick: int) -> float:
        return self._min + tick * self._step

    def _on_tick(self, tick: int) -> None:
        v = self._from_tick(tick)
        self._val.setText(f"{v:.{self._decimals}f}")
        self.valueChanged.emit(v)

    def value(self) -> float:
        return self._from_tick(self._slider.value())

    def setValue(self, value: float) -> None:
        self._slider.blockSignals(True)
        self._slider.setValue(self._to_tick(value))
        self._val.setText(f"{value:.{self._decimals}f}")
        self._slider.blockSignals(False)


class _CustomChannelRow(QWidget):
    changed = Signal()

    def __init__(self, channel_name: str, default_map: Optional[MapType], default_val: float, optional: bool = False) -> None:
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 1, 0, 1)
        row.setSpacing(4)

        lbl = QLabel(channel_name)
        lbl.setFixedWidth(14)
        row.addWidget(lbl)

        self._source_combo = QComboBox()
        self._source_combo.addItem("Fill", None)
        for mt in MapType:
            if mt != MapType.NORMAL:
                self._source_combo.addItem(mt.label, mt)
        if default_map is not None:
            idx = self._source_combo.findData(default_map)
            if idx >= 0:
                self._source_combo.setCurrentIndex(idx)
        self._source_combo.currentIndexChanged.connect(lambda *_: self.changed.emit())
        row.addWidget(self._source_combo, stretch=1)

        self._invert_cb = QCheckBox("Inv")
        self._invert_cb.toggled.connect(lambda *_: self.changed.emit())
        row.addWidget(self._invert_cb)

        self._fill_spin = QDoubleSpinBox()
        self._fill_spin.setRange(0.0, 1.0)
        self._fill_spin.setSingleStep(0.05)
        self._fill_spin.setValue(default_val)
        self._fill_spin.setFixedWidth(56)
        self._fill_spin.valueChanged.connect(lambda *_: self.changed.emit())
        row.addWidget(self._fill_spin)

        if optional:
            self._enabled_cb = QCheckBox("A")
            self._enabled_cb.setChecked(True)
            self._enabled_cb.toggled.connect(self._toggle_enabled)
            self._enabled_cb.toggled.connect(lambda *_: self.changed.emit())
            row.addWidget(self._enabled_cb)
        else:
            self._enabled_cb = None

    def _toggle_enabled(self, on: bool) -> None:
        self._source_combo.setEnabled(on)
        self._invert_cb.setEnabled(on)
        self._fill_spin.setEnabled(on)

    def to_binding(self) -> Optional[ChannelBinding]:
        if self._enabled_cb is not None and not self._enabled_cb.isChecked():
            return None
        raw = self._source_combo.currentData()
        return ChannelBinding(
            source=MapType(raw) if raw is not None else None,
            invert=self._invert_cb.isChecked(),
            default_value=self._fill_spin.value(),
        )


def _divider() -> QFrame:
    line = QFrame()
    line.setObjectName("Divider")
    line.setFrameShape(QFrame.Shape.HLine)
    return line


def _new_prop_page() -> tuple[QWidget, QVBoxLayout]:
    page = QWidget()
    vbox = QVBoxLayout(page)
    vbox.setContentsMargins(0, 0, 0, 0)
    vbox.setSpacing(6)
    return page, vbox


class _AutoSizeStackedWidget(QStackedWidget):
    """Sizes to the active page so tall hidden pages do not create empty voids."""

    def sizeHint(self) -> QSize:
        cur = self.currentWidget()
        return cur.sizeHint() if cur is not None else super().sizeHint()

    def minimumSizeHint(self) -> QSize:
        cur = self.currentWidget()
        return cur.minimumSizeHint() if cur is not None else super().minimumSizeHint()


class StudioSidebar(QFrame):
    """Single right sidebar: scrollable per-map Properties + pinned Pack & Export."""

    displacementChanged = Signal(float)
    displacementEnabledChanged = Signal(bool)
    regenerateMapRequested = Signal(object, dict)
    colorPickModeRequested = Signal(object, bool)
    saveMapRequested = Signal(object)
    settingsChanged = Signal()
    exportRequested = Signal()

    def __init__(self, controller: ProjectController, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._ctrl = controller
        self._syncing = False
        self._active_map: MapType = controller.selected_map
        self._sampled_colors: dict[MapType, Optional[tuple[float, float, float]]] = {
            MapType.METALLIC: None,
            MapType.ROUGHNESS: None,
        }
        self._preset_buttons: dict[MapType, list[QPushButton]] = {}
        self.setObjectName("SidePanel")
        self.setFixedWidth(304)

        self._tweak_timer = QTimer(self)
        self._tweak_timer.setSingleShot(True)
        self._tweak_timer.setInterval(35)
        self._tweak_timer.timeout.connect(self._apply_live_tweaks)

        self._regen_timer = QTimer(self)
        self._regen_timer.setSingleShot(True)
        self._regen_timer.setInterval(140)
        self._regen_timer.timeout.connect(self._flush_pending_regen)
        self._pending_regen_map: Optional[MapType] = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # --- Section 1: Contextual Map Properties (Pinned Header + Scrollable Page) ---
        top_hdr = QWidget()
        hdr_row = QHBoxLayout(top_hdr)
        hdr_row.setContentsMargins(12, 10, 12, 4)
        self.prop_header = QLabel(f"{self._active_map.label.upper()} PROPERTIES")
        self.prop_header.setObjectName("SectionTitle")
        self.reset_prop_btn = QPushButton("Reset")
        self.reset_prop_btn.setObjectName("ChipButton")
        self.reset_prop_btn.setToolTip("Reset current map properties to defaults")
        self.reset_prop_btn.clicked.connect(self.reset_active_slot)
        hdr_row.addWidget(self.prop_header)
        hdr_row.addStretch(1)
        hdr_row.addWidget(self.reset_prop_btn)
        outer.addWidget(top_hdr)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        prop_host = QWidget()
        prop_wrap = QVBoxLayout(prop_host)
        prop_wrap.setContentsMargins(12, 2, 12, 8)
        prop_wrap.setSpacing(0)

        self.prop_stack = _AutoSizeStackedWidget()
        self._page_index: dict[MapType, int] = {}
        self._build_property_pages()
        prop_wrap.addWidget(self.prop_stack)
        prop_wrap.addStretch(1)
        scroll.setWidget(prop_host)
        outer.addWidget(scroll, stretch=1)

        outer.addWidget(_divider())

        # --- Section 2: Pinned Pack & Export ---
        exp_panel = QWidget()
        layout = QVBoxLayout(exp_panel)
        layout.setContentsMargins(12, 8, 12, 12)
        layout.setSpacing(7)

        exp_hdr = QLabel("PACK & EXPORT")
        exp_hdr.setObjectName("SectionTitle")
        layout.addWidget(exp_hdr)

        self.mat_name_edit = QLineEdit("Material")
        self.mat_name_edit.setPlaceholderText("Material Name")
        self.mat_name_edit.textChanged.connect(lambda *_: self.settingsChanged.emit())
        layout.addWidget(self.mat_name_edit)

        self.preset_combo = QComboBox()
        for preset in EnginePreset:
            self.preset_combo.addItem(preset.value, preset)
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        layout.addWidget(self.preset_combo)

        self._preset_summary = QLabel(EnginePreset.UNREAL_ORM.summary)
        self._preset_summary.setObjectName("MutedText")
        self._preset_summary.setWordWrap(True)
        layout.addWidget(self._preset_summary)

        # Collapsible Custom Channel Packer
        self._custom_panel = QWidget()
        cp_layout = QVBoxLayout(self._custom_panel)
        cp_layout.setContentsMargins(0, 4, 0, 4)
        cp_layout.setSpacing(3)

        suf_row = QHBoxLayout()
        suf_row.addWidget(QLabel("Suffix:"))
        self.custom_suffix = QLineEdit("Packed")
        self.custom_suffix.textChanged.connect(lambda *_: self.settingsChanged.emit())
        suf_row.addWidget(self.custom_suffix)
        cp_layout.addLayout(suf_row)

        self._row_r = _CustomChannelRow("R", MapType.AO, 1.0)
        self._row_g = _CustomChannelRow("G", MapType.ROUGHNESS, 0.5)
        self._row_b = _CustomChannelRow("B", MapType.METALLIC, 0.0)
        self._row_a = _CustomChannelRow("A", None, 1.0, optional=True)
        for r in (self._row_r, self._row_g, self._row_b, self._row_a):
            r.changed.connect(lambda *_: self.settingsChanged.emit())
            cp_layout.addWidget(r)
        self._custom_panel.setVisible(False)
        layout.addWidget(self._custom_panel)

        opts = QGridLayout()
        opts.setSpacing(4)
        opts.setColumnStretch(0, 4)
        opts.setColumnStretch(1, 3)
        opts.setColumnStretch(2, 3)
        self.res_combo = QComboBox()
        self.res_combo.addItems(["Original", "512", "1024", "2048", "4096"])
        self.res_combo.currentIndexChanged.connect(lambda *_: self.settingsChanged.emit())

        self.fmt_combo = QComboBox()
        self.fmt_combo.addItems(["PNG", "TGA", "WEBP", "TIFF", "JPG"])
        self.fmt_combo.currentIndexChanged.connect(lambda *_: self.settingsChanged.emit())

        self.depth_combo = QComboBox()
        self.depth_combo.addItem("8-bit", 8)
        self.depth_combo.addItem("16-bit", 16)
        self.depth_combo.currentIndexChanged.connect(lambda *_: self.settingsChanged.emit())

        opts.addWidget(self.res_combo, 0, 0)
        opts.addWidget(self.fmt_combo, 0, 1)
        opts.addWidget(self.depth_combo, 0, 2)
        layout.addLayout(opts)

        dir_row = QHBoxLayout()
        dir_row.setSpacing(4)
        self.output_dir_edit = QLineEdit(str((Path.cwd() / "output").resolve()))
        browse_dir = QPushButton("...")
        browse_dir.setFixedWidth(32)
        browse_dir.setToolTip("Choose Output Folder")
        browse_dir.clicked.connect(self._browse_output_dir)
        dir_row.addWidget(self.output_dir_edit, stretch=1)
        dir_row.addWidget(browse_dir)
        layout.addLayout(dir_row)

        self.export_btn = QPushButton("Pack && Export")
        self.export_btn.setObjectName("PrimaryButton")
        self.export_btn.clicked.connect(self.exportRequested.emit)
        layout.addWidget(self.export_btn)

        outer.addWidget(exp_panel)
        self.set_active_map(self._active_map)

    def _wire_sliders(self, *sliders: CompactSlider) -> None:
        for slider in sliders:
            slider.valueChanged.connect(self._schedule_tweaks)

    def _wire_regen_sliders(self, map_type: MapType, *sliders: CompactSlider) -> None:
        for slider in sliders:
            slider.valueChanged.connect(lambda _v=0.0, mt=map_type: self._schedule_regen(mt))

    def _schedule_regen(self, map_type: MapType) -> None:
        if self._syncing:
            return
        if map_type in (MapType.ROUGHNESS, MapType.METALLIC) and self._sampled_colors.get(map_type) is None:
            return
        self._pending_regen_map = map_type
        self._regen_timer.start()

    def _flush_pending_regen(self) -> None:
        mt = self._pending_regen_map
        self._pending_regen_map = None
        if mt is None:
            return
        params = self.regen_params_for(mt)
        params["_live"] = True
        self._emit_regen(mt, params)

    def _build_preset_section(
        self,
        map_type: MapType,
        title: str,
        specs: list[tuple[str, str, Callable[[], None]]],
        cols: int = 3,
    ) -> tuple[QLabel, QGridLayout]:
        lbl = QLabel(title)
        lbl.setObjectName("MutedText")
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 2)
        grid.setSpacing(4)
        buttons: list[QPushButton] = []
        for idx, (name, tip, fn) in enumerate(specs):
            btn = QPushButton(name)
            btn.setObjectName("ChipButton")
            btn.setToolTip(tip)
            btn.clicked.connect(lambda _=False, cb=fn: cb())
            grid.addWidget(btn, idx // cols, idx % cols)
            buttons.append(btn)
        self._preset_buttons[map_type] = buttons
        return lbl, grid

    def _build_color_mask_row(
        self,
        target_map: MapType,
    ) -> tuple[QHBoxLayout, QLabel, QPushButton, QPushButton]:
        row = QHBoxLayout()
        row.setSpacing(5)
        swatch = QLabel()
        swatch.setFixedSize(20, 20)
        swatch.setStyleSheet("background-color: #242424; border: 1px dashed #525252; border-radius: 4px;")
        pick_btn = QPushButton("Pick Color")
        pick_btn.setObjectName("ChipButton")
        pick_btn.setCheckable(True)
        pick_btn.setToolTip("Click Diffuse/Albedo in 2D view to isolate matching color")
        pick_btn.toggled.connect(lambda on, mt=target_map: self._on_pick_toggled(mt, on))
        clear_btn = QPushButton("✕")
        clear_btn.setObjectName("IconButton")
        clear_btn.setFixedSize(22, 22)
        clear_btn.setToolTip("Clear sampled color mask")
        clear_btn.clicked.connect(lambda _=False, mt=target_map: self.set_sampled_color(mt, None, trigger_regen=True))
        row.addWidget(QLabel("Mask Color"))
        row.addStretch(1)
        row.addWidget(swatch)
        row.addWidget(pick_btn)
        row.addWidget(clear_btn)
        return row, swatch, pick_btn, clear_btn

    def _on_pick_toggled(self, map_type: MapType, checked: bool) -> None:
        if self._syncing:
            return
        if checked:
            other = MapType.ROUGHNESS if map_type == MapType.METALLIC else MapType.METALLIC
            other_btn = self.rough_pick_btn if other == MapType.ROUGHNESS else self.metal_pick_btn
            other_btn.blockSignals(True)
            other_btn.setChecked(False)
            other_btn.blockSignals(False)
        self.colorPickModeRequested.emit(map_type, checked)

    def _build_property_pages(self) -> None:
        # 1. Albedo
        p_albedo, l_albedo = _new_prop_page()
        a_pre_lbl, a_pre_grid = self._build_preset_section(
            MapType.ALBEDO,
            "PRESETS",
            [
                ("Default", "Reset all Albedo delight and color adjustments", lambda: self._apply_albedo_preset()),
                ("Soft Delight", "Gently flatten lighting and lift deep shadows", lambda: self._apply_albedo_preset(eq=0.35, sh=0.30, hi=0.20, clamp=True)),
                ("Flat Albedo", "Strong FFT lighting equalization + shadow/highlight removal", lambda: self._apply_albedo_preset(eq=0.80, sh=0.55, hi=0.45, clamp=True)),
                ("PBR Safe", "Enforce calibrated PBR [40-240] sRGB bounds", lambda: self._apply_albedo_preset(clamp=True)),
                ("Desat Stone", "Muted neutral mineral look with slightly boosted contrast", lambda: self._apply_albedo_preset(sat=0.65, con=1.10, eq=0.25, clamp=True)),
                ("Rich Wood", "Warm saturated grain contrast", lambda: self._apply_albedo_preset(sat=1.20, con=1.15, sh=0.25, clamp=True)),
                ("Vivid Paint", "Punchy color saturation and crisp contrast", lambda: self._apply_albedo_preset(sat=1.35, con=1.18, eq=0.20)),
                ("Dark Grime", "Deepened weathered surface tones", lambda: self._apply_albedo_preset(br=-0.10, con=1.20, sat=0.80, hi=0.30)),
                ("Sun Bleach", "Sun-washed bright desaturated look", lambda: self._apply_albedo_preset(br=0.10, con=0.85, sat=0.55, sh=0.40)),
            ],
        )
        delight_lbl = QLabel("DIFFUSE DELIGHTING")
        delight_lbl.setObjectName("MutedText")
        self.albedo_equalize = CompactSlider("Light Equalize", 0.0, 1.0, 0.0, step=0.05)
        self.albedo_remove_shadow = CompactSlider("Remove Shadow", 0.0, 1.0, 0.0, step=0.05)
        self.albedo_remove_highlight = CompactSlider("Remove Highlight", 0.0, 1.0, 0.0, step=0.05)
        self.albedo_brightness = CompactSlider("Brightness", -0.5, 0.5, 0.0, step=0.02)
        self.albedo_contrast = CompactSlider("Contrast", 0.2, 2.5, 1.0, step=0.05)
        self.albedo_saturation = CompactSlider("Saturation", 0.0, 2.0, 1.0, step=0.05)
        self.albedo_hue = CompactSlider("Hue Shift", -180.0, 180.0, 0.0, step=2.0, decimals=0)
        self._wire_sliders(
            self.albedo_equalize,
            self.albedo_remove_shadow,
            self.albedo_remove_highlight,
            self.albedo_brightness,
            self.albedo_contrast,
            self.albedo_saturation,
            self.albedo_hue,
        )
        t_row = QHBoxLayout()
        self.pbr_clamp_cb = QCheckBox("PBR Clamp [40-240]")
        self.pbr_clamp_cb.setToolTip("Clamp Albedo into physically safe [40, 240] sRGB bounds")
        self.pbr_clamp_cb.toggled.connect(self._apply_live_tweaks)
        self.albedo_invert_cb = QCheckBox("Invert")
        self.albedo_invert_cb.toggled.connect(self._apply_live_tweaks)
        t_row.addWidget(self.pbr_clamp_cb)
        t_row.addWidget(self.albedo_invert_cb)
        l_albedo.addWidget(a_pre_lbl)
        l_albedo.addLayout(a_pre_grid)
        l_albedo.addWidget(delight_lbl)
        for w in (
            self.albedo_equalize,
            self.albedo_remove_shadow,
            self.albedo_remove_highlight,
            self.albedo_brightness,
            self.albedo_contrast,
            self.albedo_saturation,
            self.albedo_hue,
        ):
            l_albedo.addWidget(w)
        l_albedo.addLayout(t_row)
        l_albedo.addStretch(1)
        self._page_index[MapType.ALBEDO] = self.prop_stack.addWidget(p_albedo)

        # 2. Normal
        p_normal, l_normal = _new_prop_page()
        n_pre_lbl, n_pre_grid = self._build_preset_section(
            MapType.NORMAL,
            "PRESETS",
            [
                ("Balanced", "Balanced multi-scale surface normal", lambda: self._apply_normal_preset(0.70, 0.22, 0.08, strength=1.0)),
                ("Crisp Micro", "Sharp fine pores and grain detail", lambda: self._apply_normal_preset(0.85, 0.12, 0.03, strength=1.35)),
                ("Medium Form", "Focus on medium structural bevels", lambda: self._apply_normal_preset(0.35, 0.50, 0.15, strength=1.15)),
                ("Broad Relief", "Smooth broad slopes without noisy grain", lambda: self._apply_normal_preset(0.15, 0.40, 0.45, strength=1.25)),
                ("Soft Subtle", "Low-intensity softened micro-surface", lambda: self._apply_normal_preset(0.45, 0.35, 0.20, strength=0.65, blur=0.5)),
                ("Heavy Stone", "High-relief rocky normal strength", lambda: self._apply_normal_preset(0.50, 0.30, 0.20, strength=1.80)),
                ("Wood Grain", "Crisp directional fiber and medium cracks", lambda: self._apply_normal_preset(0.75, 0.20, 0.05, strength=1.40)),
                ("Fabric Weave", "Tight thread-scale detail with soft cloth drape", lambda: self._apply_normal_preset(0.80, 0.15, 0.05, strength=1.10)),
                ("Stylized", "Cleaned smoothed chunky painterly shapes", lambda: self._apply_normal_preset(0.15, 0.50, 0.35, strength=1.20, blur=1.25)),
            ],
        )
        self.normal_strength = CompactSlider("Normal Strength", 0.1, 4.0, 1.0, step=0.05)
        self.normal_blur = CompactSlider("Pre-Blur Radius", 0.0, 4.0, 0.0, step=0.25)
        self._wire_sliders(self.normal_strength, self.normal_blur)

        norm_row = QHBoxLayout()
        norm_row.setSpacing(6)
        norm_row.addWidget(QLabel("Normal Format"))
        self.normal_fmt_btn = QPushButton("DirectX (-Y)")
        self.normal_fmt_btn.setObjectName("ChipButton")
        self.normal_fmt_btn.clicked.connect(self._toggle_normal_format)
        norm_row.addStretch(1)
        norm_row.addWidget(self.normal_fmt_btn)

        det_lbl = QLabel("FREQUENCY WEIGHTS")
        det_lbl.setObjectName("MutedText")

        self.normal_fine = CompactSlider("Fine Detail", 0.0, 1.0, 0.70, step=0.05)
        self.normal_medium = CompactSlider("Medium Detail", 0.0, 1.0, 0.22, step=0.05)
        self.normal_large = CompactSlider("Large Relief", 0.0, 1.0, 0.08, step=0.05)
        self._wire_regen_sliders(MapType.NORMAL, self.normal_fine, self.normal_medium, self.normal_large)
        self.regen_normal_btn = QPushButton("Re-generate Normal")
        self.regen_normal_btn.clicked.connect(lambda: self._emit_normal_regen())
        l_normal.addWidget(n_pre_lbl)
        l_normal.addLayout(n_pre_grid)
        l_normal.addWidget(self.normal_strength)
        l_normal.addLayout(norm_row)
        l_normal.addWidget(self.normal_blur)
        l_normal.addWidget(det_lbl)
        l_normal.addWidget(self.normal_fine)
        l_normal.addWidget(self.normal_medium)
        l_normal.addWidget(self.normal_large)
        l_normal.addWidget(self.regen_normal_btn)
        l_normal.addStretch(1)
        self._page_index[MapType.NORMAL] = self.prop_stack.addWidget(p_normal)

        # 3. Roughness
        p_rough, l_rough = _new_prop_page()
        r_pre_lbl, r_pre_grid = self._build_preset_section(
            MapType.ROUGHNESS,
            "PRESETS",
            [
                ("Default", "Reset Roughness adjustments", lambda: self._apply_roughness_preset()),
                ("Matte Stone", "Dry chalky stone range [0.68 - 0.96]", lambda: self._apply_roughness_preset(con=1.20, rmin=0.68, rmax=0.96)),
                ("Satin Wood", "Oiled semi-matte wood [0.40 - 0.78]", lambda: self._apply_roughness_preset(con=1.15, rmin=0.40, rmax=0.78)),
                ("Wet Surface", "Slick wet puddles & gloss variation [0.06 - 0.48]", lambda: self._apply_roughness_preset(br=-0.12, con=1.55, rmin=0.06, rmax=0.48)),
                ("Polished", "Low-roughness lacquered shine [0.04 - 0.28]", lambda: self._apply_roughness_preset(con=1.10, rmin=0.04, rmax=0.28, blur=0.5)),
                ("Raw Metal", "Brushed anisotropic-style metal [0.18 - 0.48]", lambda: self._apply_roughness_preset(con=1.30, rmin=0.18, rmax=0.48)),
                ("Rusty / Dirt", "High-contrast matte dirt & oxidation [0.55 - 0.95]", lambda: self._apply_roughness_preset(con=1.45, rmin=0.55, rmax=0.95)),
                ("Plastic", "Tight satin synthetic sheen [0.24 - 0.50]", lambda: self._apply_roughness_preset(con=1.10, rmin=0.24, rmax=0.50, blur=0.5)),
                ("Gloss Flip", "Invert Roughness into Smoothness/Gloss", lambda: self._apply_roughness_preset(inv=True)),
            ],
        )
        l_rough.addWidget(r_pre_lbl)
        l_rough.addLayout(r_pre_grid)
        self.rough_brightness = CompactSlider("Roughness Offset", -0.5, 0.5, 0.0, step=0.02)
        self.rough_contrast = CompactSlider("Contrast", 0.2, 2.5, 1.0, step=0.05)
        self.rough_min = CompactSlider("Min Output", 0.0, 1.0, 0.0, step=0.02)
        self.rough_max = CompactSlider("Max Output", 0.0, 1.0, 1.0, step=0.02)
        self.rough_blur = CompactSlider("Smoothing Blur", 0.0, 6.0, 0.0, step=0.25)
        self._wire_sliders(self.rough_brightness, self.rough_contrast, self.rough_min, self.rough_max, self.rough_blur)
        self.rough_invert_cb = QCheckBox("Invert Roughness (Gloss)")
        self.rough_invert_cb.toggled.connect(self._apply_live_tweaks)

        r_mask_row, self.rough_color_swatch, self.rough_pick_btn, self.rough_clear_color_btn = (
            self._build_color_mask_row(MapType.ROUGHNESS)
        )
        self.rough_color_tol = CompactSlider("Color Tolerance", 0.05, 0.80, 0.25, step=0.02)
        self.rough_sample_val = CompactSlider("Sampled Roughness", 0.05, 0.95, 0.25, step=0.02)
        self._wire_regen_sliders(MapType.ROUGHNESS, self.rough_color_tol, self.rough_sample_val)

        self.regen_rough_btn = QPushButton("Re-generate Roughness")
        self.regen_rough_btn.clicked.connect(lambda: self._emit_rough_regen())
        for w in (
            self.rough_brightness,
            self.rough_contrast,
            self.rough_min,
            self.rough_max,
            self.rough_blur,
            self.rough_invert_cb,
        ):
            l_rough.addWidget(w)
        l_rough.addLayout(r_mask_row)
        l_rough.addWidget(self.rough_color_tol)
        l_rough.addWidget(self.rough_sample_val)
        l_rough.addWidget(self.regen_rough_btn)
        l_rough.addStretch(1)
        self._page_index[MapType.ROUGHNESS] = self.prop_stack.addWidget(p_rough)

        # 4. Metallic
        p_metal, l_metal = _new_prop_page()
        m_pre_lbl, m_pre_grid = self._build_preset_section(
            MapType.METALLIC,
            "PRESETS",
            [
                ("Dielectric", "Force non-metallic insulator (0.0)", lambda: self._apply_metallic_preset(rmax=0.0)),
                ("Default", "Reset Metallic adjustments", lambda: self._apply_metallic_preset()),
                ("Pure Metal", "Full conductive bare metal [0.88 - 1.0]", lambda: self._apply_metallic_preset(br=0.50, con=2.0, rmin=0.88, rmax=1.0)),
                ("Brushed", "Bare metal with subtle worn variation [0.75 - 1.0]", lambda: self._apply_metallic_preset(br=0.35, con=1.60, rmin=0.75, rmax=1.0)),
                ("Chipped", "High-contrast metal/paint transition mask", lambda: self._apply_metallic_preset(br=0.10, con=2.40)),
                ("Aged Rust", "Reduced corroded conductivity [0.25 - 0.85]", lambda: self._apply_metallic_preset(br=0.15, con=1.40, rmin=0.25, rmax=0.85)),
            ],
        )
        l_metal.addWidget(m_pre_lbl)
        l_metal.addLayout(m_pre_grid)
        self.metal_brightness = CompactSlider("Metallic Offset", -0.5, 1.0, 0.0, step=0.02)
        self.metal_contrast = CompactSlider("Contrast", 0.2, 3.0, 1.0, step=0.05)
        self.metal_min = CompactSlider("Min Output", 0.0, 1.0, 0.0, step=0.02)
        self.metal_max = CompactSlider("Max Output", 0.0, 1.0, 1.0, step=0.02)
        self._wire_sliders(self.metal_brightness, self.metal_contrast, self.metal_min, self.metal_max)
        self.metal_invert_cb = QCheckBox("Invert Metallic")
        self.metal_invert_cb.toggled.connect(self._apply_live_tweaks)

        m_mask_row, self.metal_color_swatch, self.metal_pick_btn, self.metal_clear_color_btn = (
            self._build_color_mask_row(MapType.METALLIC)
        )
        self.metal_color_tol = CompactSlider("Color Tolerance", 0.05, 0.80, 0.25, step=0.02)
        self._wire_regen_sliders(MapType.METALLIC, self.metal_color_tol)

        self.regen_metal_btn = QPushButton("Re-generate Metallic")
        self.regen_metal_btn.clicked.connect(lambda: self._emit_metal_regen())
        for w in (
            self.metal_brightness,
            self.metal_contrast,
            self.metal_min,
            self.metal_max,
            self.metal_invert_cb,
        ):
            l_metal.addWidget(w)
        l_metal.addLayout(m_mask_row)
        l_metal.addWidget(self.metal_color_tol)
        l_metal.addWidget(self.regen_metal_btn)
        l_metal.addStretch(1)
        self._page_index[MapType.METALLIC] = self.prop_stack.addWidget(p_metal)

        # 5. Ambient Occlusion
        p_ao, l_ao = _new_prop_page()
        ao_pre_lbl, ao_pre_grid = self._build_preset_section(
            MapType.AO,
            "PRESETS",
            [
                ("Balanced", "Balanced HBAO crevices", lambda: self._apply_ao_preset(1.0, 1.0, 0.0, 0.0, 1.0)),
                ("Subtle Soft", "Gentle contact shadows without dark crush", lambda: self._apply_ao_preset(0.60, 0.85, 0.08, 1.25, 1.1)),
                ("Deep Cavity", "Strong dark crevice shadowing", lambda: self._apply_ao_preset(1.85, 1.35, -0.04, 0.0, 0.9)),
                ("Wide Ambient", "Large-radius global surface occlusion", lambda: self._apply_ao_preset(1.25, 1.10, 0.0, 1.0, 2.2)),
                ("Crisp Micro", "Tight sharp small-cavity AO", lambda: self._apply_ao_preset(1.40, 1.45, 0.0, 0.0, 0.4)),
                ("Stylized", "Clean high-contrast painted crevices", lambda: self._apply_ao_preset(1.50, 1.65, 0.02, 0.75, 1.3)),
            ],
        )
        l_ao.addWidget(ao_pre_lbl)
        l_ao.addLayout(ao_pre_grid)
        self.ao_intensity = CompactSlider("Occlusion Power", 0.2, 3.0, 1.0, step=0.05)
        self.ao_contrast = CompactSlider("AO Contrast", 0.2, 2.5, 1.0, step=0.05)
        self.ao_brightness = CompactSlider("Brightness", -0.5, 0.5, 0.0, step=0.02)
        self.ao_blur = CompactSlider("Soften Radius", 0.0, 8.0, 0.0, step=0.25)
        self._wire_sliders(self.ao_intensity, self.ao_contrast, self.ao_brightness, self.ao_blur)
        self.ao_radius_scale = CompactSlider("HBAO Radius Scale", 0.4, 2.5, 1.0, step=0.1)
        self._wire_regen_sliders(MapType.AO, self.ao_radius_scale)
        self.regen_ao_btn = QPushButton("Re-generate AO")
        self.regen_ao_btn.clicked.connect(
            lambda: self._emit_regen(MapType.AO, {"radius_scale": self.ao_radius_scale.value()})
        )
        for w in (
            self.ao_intensity,
            self.ao_contrast,
            self.ao_brightness,
            self.ao_blur,
            self.ao_radius_scale,
            self.regen_ao_btn,
        ):
            l_ao.addWidget(w)
        l_ao.addStretch(1)
        self._page_index[MapType.AO] = self.prop_stack.addWidget(p_ao)

        # 6. Height / Displacement
        p_height, l_height = _new_prop_page()
        h_pre_lbl, h_pre_grid = self._build_preset_section(
            MapType.HEIGHT,
            "PRESETS",
            [
                ("Default", "Balanced mid & broad relief", lambda: self._apply_height_preset(0.20, 0.45, 0.35, 0.35, 0.50)),
                ("Fine Grain", "Crisp surface micro-detail", lambda: self._apply_height_preset(0.65, 0.25, 0.10, 0.65, 0.25)),
                ("Deep Relief", "Strong broad 3D vertex displacement", lambda: self._apply_height_preset(0.05, 0.30, 0.65, 0.25, 0.55, disp=0.09, con=1.20)),
                ("Brick / Tile", "Flat block relief with clean mortar channels", lambda: self._apply_height_preset(0.15, 0.45, 0.40, 0.55, 0.70, disp=0.07, con=1.15)),
                ("Rocky Cliff", "Multi-scale craggy displacement", lambda: self._apply_height_preset(0.25, 0.35, 0.40, 0.30, 0.25, disp=0.10, con=1.30)),
                ("Wood Bark", "Fine vertical ridge grain + deep grooves", lambda: self._apply_height_preset(0.45, 0.35, 0.20, 0.45, 0.35, disp=0.06, con=1.20)),
                ("Fabric", "Soft woven threads without hard cliffs", lambda: self._apply_height_preset(0.60, 0.30, 0.10, 0.60, 0.60, disp=0.03, blur=0.5)),
                ("Soft Dunes", "Smooth undulating dunes and slopes", lambda: self._apply_height_preset(0.05, 0.25, 0.70, 0.20, 0.80, disp=0.08, blur=1.0)),
                ("Carve Cracks", "Inverted height focused on recessed crevices", lambda: self._apply_height_preset(0.35, 0.40, 0.25, 0.50, 0.35, inv=True)),
            ],
        )
        l_height.addWidget(h_pre_lbl)
        l_height.addLayout(h_pre_grid)
        self.disp_enabled_cb = QCheckBox("Enable 3D Height Displacement")
        self.disp_enabled_cb.setChecked(True)
        self.disp_enabled_cb.toggled.connect(self._on_disp_enabled_toggled)
        self.disp_scale = CompactSlider("3D Displacement", 0.0, 0.30, 0.08, step=0.01)
        self.disp_scale.valueChanged.connect(self.displacementChanged.emit)
        self.height_contrast = CompactSlider("Contrast", 0.2, 2.5, 1.0, step=0.05)
        self.height_brightness = CompactSlider("Brightness", -0.5, 0.5, 0.0, step=0.02)
        self.height_min = CompactSlider("Min Range", 0.0, 1.0, 0.0, step=0.02)
        self.height_max = CompactSlider("Max Range", 0.0, 1.0, 1.0, step=0.02)
        self.height_blur = CompactSlider("Smoothing Blur", 0.0, 6.0, 0.0, step=0.25)
        self._wire_sliders(
            self.height_contrast,
            self.height_brightness,
            self.height_min,
            self.height_max,
            self.height_blur,
        )
        self.height_invert_cb = QCheckBox("Invert Height")
        self.height_invert_cb.toggled.connect(self._apply_live_tweaks)

        h_eq_lbl = QLabel("FREQUENCY EQUALIZER & SOURCE")
        h_eq_lbl.setObjectName("MutedText")

        self.height_fine = CompactSlider("Fine Detail", 0.0, 1.0, 0.20, step=0.05)
        self.height_mid = CompactSlider("Mid Detail", 0.0, 1.0, 0.45, step=0.05)
        self.height_broad = CompactSlider("Broad Relief", 0.0, 1.0, 0.35, step=0.05)
        self.height_delight = CompactSlider("Diffuse Delight", 0.0, 1.0, 0.35, step=0.05)
        self.height_smooth = CompactSlider("Edge Smooth", 0.0, 1.0, 0.50, step=0.05)
        self._wire_regen_sliders(
            MapType.HEIGHT,
            self.height_fine,
            self.height_mid,
            self.height_broad,
            self.height_delight,
            self.height_smooth,
        )

        h_src_row = QHBoxLayout()
        h_src_row.setSpacing(4)
        self.regen_height_btn = QPushButton("From Albedo")
        self.regen_height_btn.clicked.connect(lambda: self._emit_height_regen("albedo"))
        self.regen_height_norm_btn = QPushButton("From Normal")
        self.regen_height_norm_btn.clicked.connect(lambda: self._emit_height_regen("normal"))
        h_src_row.addWidget(self.regen_height_btn)
        h_src_row.addWidget(self.regen_height_norm_btn)

        l_height.addWidget(h_eq_lbl)
        for w in (self.height_fine, self.height_mid, self.height_broad, self.height_delight, self.height_smooth):
            l_height.addWidget(w)
        l_height.addLayout(h_src_row)
        l_height.addStretch(1)
        self._page_index[MapType.HEIGHT] = self.prop_stack.addWidget(p_height)

        # 6b. Sculpt Alpha (ZBrush / Blender Brush Alpha)
        p_sculpt, l_sculpt = _new_prop_page()
        s_pre_lbl, s_pre_grid = self._build_preset_section(
            MapType.SCULPT_ALPHA,
            "SCULPT BRUSH PRESETS",
            [
                ("ZBrush Stamp", "Standard circular brush with soft zeroed edges", lambda: self._apply_sculpt_preset("circle", 0.72, 0.45, 0.55, 0.0)),
                ("Mid-Grey +/-", "0.5 mid-level bidirectional push/pull alpha", lambda: self._apply_sculpt_preset("circle", 0.72, 0.45, 0.60, 0.5)),
                ("Tile Stencil", "Edge-to-edge full frame stencil for Blender/ZBrush wrap", lambda: self._apply_sculpt_preset("none", 1.00, 0.05, 0.65, 0.0)),
                ("Soft Skin", "Gentle pore stamp with wide feather & low contrast", lambda: self._apply_sculpt_preset("circle", 0.66, 0.80, 0.75, 0.0, detail=0.85, blur=0.5)),
                ("Sharp Rock", "Crisp high-detail stone chisel brush", lambda: self._apply_sculpt_preset("circle", 0.76, 0.35, 0.60, 0.0, detail=1.80, con=1.20)),
                ("Carve Crack", "Inverted stamp for sculpting fractures & crevices", lambda: self._apply_sculpt_preset("circle", 0.74, 0.45, 0.70, 0.0, detail=1.50, inv=True)),
                ("Hard Panel", "Rounded square stamp for armor/hard-surface trim", lambda: self._apply_sculpt_preset("rounded_square", 0.86, 0.25, 0.40, 0.0, detail=1.40)),
                ("DragRect", "Wide flat ZBrush DragRect brush with crisp falloff", lambda: self._apply_sculpt_preset("circle", 0.84, 0.35, 0.70, 0.0, detail=1.35)),
                ("Fine Noise", "Flattened micro-grain surface noise brush", lambda: self._apply_sculpt_preset("circle", 0.70, 0.55, 0.90, 0.0, detail=1.60)),
            ],
        )

        mask_row = QHBoxLayout()
        mask_row.setSpacing(6)
        mask_row.addWidget(QLabel("Brush Mask"))
        self.sculpt_mask_combo = QComboBox()
        self.sculpt_mask_combo.addItem("Circle (Brush)", "circle")
        self.sculpt_mask_combo.addItem("Rounded Square", "rounded_square")
        self.sculpt_mask_combo.addItem("None (Tileable)", "none")
        self.sculpt_mask_combo.currentIndexChanged.connect(lambda *_: self._schedule_regen(MapType.SCULPT_ALPHA))
        mask_row.addWidget(self.sculpt_mask_combo, stretch=1)

        base_row = QHBoxLayout()
        base_row.setSpacing(6)
        base_row.addWidget(QLabel("Edge Baseline"))
        self.sculpt_baseline_combo = QComboBox()
        self.sculpt_baseline_combo.addItem("Black 0.0 (Push)", 0.0)
        self.sculpt_baseline_combo.addItem("Mid-Grey 0.5 (+/-)", 0.5)
        self.sculpt_baseline_combo.currentIndexChanged.connect(lambda *_: self._schedule_regen(MapType.SCULPT_ALPHA))
        base_row.addWidget(self.sculpt_baseline_combo, stretch=1)

        self.sculpt_radius = CompactSlider("Falloff Radius", 0.10, 1.00, 0.72, step=0.02)
        self.sculpt_softness = CompactSlider("Edge Softness", 0.05, 1.00, 0.45, step=0.02)
        self.sculpt_flatness = CompactSlider("Flatness (High-Pass)", 0.00, 1.00, 0.55, step=0.05)
        self.sculpt_detail = CompactSlider("Detail Boost", 0.30, 3.00, 1.25, step=0.05)
        self._wire_regen_sliders(
            MapType.SCULPT_ALPHA,
            self.sculpt_radius,
            self.sculpt_softness,
            self.sculpt_flatness,
            self.sculpt_detail,
        )

        self.sculpt_contrast = CompactSlider("Contrast", 0.2, 3.0, 1.0, step=0.05)
        self.sculpt_brightness = CompactSlider("Brightness", -0.5, 0.5, 0.0, step=0.02)
        self.sculpt_min = CompactSlider("Min Output", 0.0, 1.0, 0.0, step=0.02)
        self.sculpt_max = CompactSlider("Max Output", 0.0, 1.0, 1.0, step=0.02)
        self.sculpt_blur = CompactSlider("Soften Blur", 0.0, 6.0, 0.0, step=0.25)
        self._wire_sliders(
            self.sculpt_contrast,
            self.sculpt_brightness,
            self.sculpt_min,
            self.sculpt_max,
            self.sculpt_blur,
        )
        self.sculpt_invert_cb = QCheckBox("Invert Alpha (Carve / Recess)")
        self.sculpt_invert_cb.toggled.connect(self._apply_live_tweaks)

        s_btn_row = QHBoxLayout()
        s_btn_row.setSpacing(4)
        self.regen_sculpt_btn = QPushButton("Re-generate Alpha")
        self.regen_sculpt_btn.clicked.connect(
            lambda: self._emit_regen(MapType.SCULPT_ALPHA, self.regen_params_for(MapType.SCULPT_ALPHA))
        )
        self.save_sculpt_btn = QPushButton("Save 16-bit...")
        self.save_sculpt_btn.setToolTip("Export 16-bit Sculpt Alpha PNG/TIFF for ZBrush or Blender")
        self.save_sculpt_btn.clicked.connect(lambda: self.saveMapRequested.emit(MapType.SCULPT_ALPHA))
        s_btn_row.addWidget(self.regen_sculpt_btn)
        s_btn_row.addWidget(self.save_sculpt_btn)

        l_sculpt.addWidget(s_pre_lbl)
        l_sculpt.addLayout(s_pre_grid)
        l_sculpt.addLayout(mask_row)
        l_sculpt.addLayout(base_row)
        for w in (
            self.sculpt_radius,
            self.sculpt_softness,
            self.sculpt_flatness,
            self.sculpt_detail,
            self.sculpt_contrast,
            self.sculpt_brightness,
            self.sculpt_min,
            self.sculpt_max,
            self.sculpt_blur,
            self.sculpt_invert_cb,
        ):
            l_sculpt.addWidget(w)
        l_sculpt.addLayout(s_btn_row)
        l_sculpt.addStretch(1)
        self._page_index[MapType.SCULPT_ALPHA] = self.prop_stack.addWidget(p_sculpt)

        # 7. Edge / Curvature
        p_edge, l_edge = _new_prop_page()
        ed_pre_lbl, ed_pre_grid = self._build_preset_section(
            MapType.EDGE,
            "PRESETS",
            [
                ("Balanced", "Standard curvature & edge highlight", lambda: self._apply_edge_preset(1.0, 0.0, 0.0, False, 2.0)),
                ("Fine Wear", "Sharp razor-thin edge wear mask", lambda: self._apply_edge_preset(1.85, 0.02, 0.0, False, 1.0)),
                ("Chipped Edge", "High-contrast stylized edge damage mask", lambda: self._apply_edge_preset(2.40, -0.05, 0.0, False, 1.75)),
                ("Wide Bevel", "Broad chamfer curvature response", lambda: self._apply_edge_preset(1.45, 0.0, 0.75, False, 5.0)),
                ("Cavity Dirt", "Inverted curvature highlighting deep grooves", lambda: self._apply_edge_preset(1.65, 0.0, 0.25, True, 2.5)),
                ("Soft Mask", "Blended organic grunge wear transition", lambda: self._apply_edge_preset(1.30, 0.0, 2.25, False, 3.5)),
            ],
        )
        l_edge.addWidget(ed_pre_lbl)
        l_edge.addLayout(ed_pre_grid)
        self.edge_contrast = CompactSlider("Contrast", 0.2, 3.0, 1.0, step=0.05)
        self.edge_brightness = CompactSlider("Bias / Offset", -0.5, 0.5, 0.0, step=0.02)
        self.edge_blur = CompactSlider("Soften Radius", 0.0, 6.0, 0.0, step=0.25)
        self._wire_sliders(self.edge_contrast, self.edge_brightness, self.edge_blur)
        self.edge_invert_cb = QCheckBox("Invert Edge")
        self.edge_invert_cb.toggled.connect(self._apply_live_tweaks)
        self.edge_width = CompactSlider("Edge Width", 0.5, 8.0, 2.0, step=0.25)
        self._wire_regen_sliders(MapType.EDGE, self.edge_width)
        self.regen_edge_btn = QPushButton("Re-generate Edge")
        self.regen_edge_btn.clicked.connect(
            lambda: self._emit_regen(MapType.EDGE, {"radius": self.edge_width.value(), "contrast": 1.5})
        )
        for w in (
            self.edge_contrast,
            self.edge_brightness,
            self.edge_blur,
            self.edge_invert_cb,
            self.edge_width,
            self.regen_edge_btn,
        ):
            l_edge.addWidget(w)
        l_edge.addStretch(1)
        self._page_index[MapType.EDGE] = self.prop_stack.addWidget(p_edge)

        # 8. Emission
        p_emit, l_emit = _new_prop_page()
        em_pre_lbl, em_pre_grid = self._build_preset_section(
            MapType.EMISSION,
            "PRESETS",
            [
                ("Default", "Reset Emission adjustments", lambda: self._apply_emission_preset()),
                ("Soft Glow", "Gentle HDR self-illumination + bloom halo", lambda: self._apply_emission_preset(intensity=1.60, sat=1.10, blur=2.50)),
                ("Neon Bloom", "Bright oversaturated neon sign bloom", lambda: self._apply_emission_preset(intensity=3.00, sat=1.45, blur=3.25)),
                ("Hot Embers", "Warm glowing lava/ember heat tint", lambda: self._apply_emission_preset(intensity=2.40, sat=1.35, hue=-18.0, blur=1.50)),
                ("Cyber Cyan", "Cool sci-fi energy shift with crisp edge", lambda: self._apply_emission_preset(intensity=2.20, sat=1.30, hue=160.0, blur=1.25)),
                ("Subtle LED", "Clean crisp indicator glow without halo", lambda: self._apply_emission_preset(intensity=1.35, sat=1.15, blur=0.25)),
            ],
        )
        l_emit.addWidget(em_pre_lbl)
        l_emit.addLayout(em_pre_grid)
        self.emission_intensity = CompactSlider("Intensity", 0.0, 4.0, 1.0, step=0.05)
        self.emission_saturation = CompactSlider("Saturation", 0.0, 2.0, 1.0, step=0.05)
        self.emission_hue = CompactSlider("Hue Shift", -180.0, 180.0, 0.0, step=2.0, decimals=0)
        self.emission_blur = CompactSlider("Glow Blur", 0.0, 8.0, 0.0, step=0.25)
        self._wire_sliders(
            self.emission_intensity,
            self.emission_saturation,
            self.emission_hue,
            self.emission_blur,
        )
        self.regen_emission_btn = QPushButton("Re-generate Emission")
        self.regen_emission_btn.clicked.connect(lambda: self._emit_regen(MapType.EMISSION, {}))
        for w in (
            self.emission_intensity,
            self.emission_saturation,
            self.emission_hue,
            self.emission_blur,
            self.regen_emission_btn,
        ):
            l_emit.addWidget(w)
        l_emit.addStretch(1)
        self._page_index[MapType.EMISSION] = self.prop_stack.addWidget(p_emit)

        # 9. Opacity
        p_opac, l_opac = _new_prop_page()
        op_pre_lbl, op_pre_grid = self._build_preset_section(
            MapType.OPACITY,
            "PRESETS",
            [
                ("Soft Alpha", "Smooth continuous alpha gradient", lambda: self._apply_opacity_preset()),
                ("Foliage Cut", "Crisp alpha test cutout at 0.45", lambda: self._apply_opacity_preset(cutoff=0.45, con=1.50)),
                ("Hard Mask", "Binary 50% cutout silhouette mask", lambda: self._apply_opacity_preset(cutoff=0.50, con=2.20)),
                ("Soft Veil", "Translucent lace / sheer fabric opacity", lambda: self._apply_opacity_preset(con=0.75, br=-0.20, blur=0.75)),
                ("Feather Edge", "Softened anti-aliased cutout borders", lambda: self._apply_opacity_preset(cutoff=0.35, con=1.35, blur=1.50)),
                ("Invert Mask", "Swap opaque and transparent regions", lambda: self._apply_opacity_preset(inv=True)),
            ],
        )
        l_opac.addWidget(op_pre_lbl)
        l_opac.addLayout(op_pre_grid)
        self.opacity_cutoff = CompactSlider("Alpha Cutoff (0 = Soft)", 0.0, 0.98, 0.0, step=0.02)
        self.opacity_contrast = CompactSlider("Contrast", 0.2, 3.0, 1.0, step=0.05)
        self.opacity_brightness = CompactSlider("Offset", -0.5, 0.5, 0.0, step=0.02)
        self.opacity_blur = CompactSlider("Edge Feather", 0.0, 6.0, 0.0, step=0.25)
        self._wire_sliders(
            self.opacity_cutoff,
            self.opacity_contrast,
            self.opacity_brightness,
            self.opacity_blur,
        )
        self.opacity_invert_cb = QCheckBox("Invert Opacity")
        self.opacity_invert_cb.toggled.connect(self._apply_live_tweaks)
        self.regen_opacity_btn = QPushButton("Re-generate Opacity")
        self.regen_opacity_btn.clicked.connect(lambda: self._emit_regen(MapType.OPACITY, {}))
        for w in (
            self.opacity_cutoff,
            self.opacity_contrast,
            self.opacity_brightness,
            self.opacity_blur,
            self.opacity_invert_cb,
            self.regen_opacity_btn,
        ):
            l_opac.addWidget(w)
        l_opac.addStretch(1)
        self._page_index[MapType.OPACITY] = self.prop_stack.addWidget(p_opac)

    def _apply_albedo_preset(
        self,
        *,
        eq: float = 0.0,
        sh: float = 0.0,
        hi: float = 0.0,
        br: float = 0.0,
        con: float = 1.0,
        sat: float = 1.0,
        hue: float = 0.0,
        clamp: bool = False,
        inv: bool = False,
    ) -> None:
        self._syncing = True
        self.albedo_equalize.setValue(eq)
        self.albedo_remove_shadow.setValue(sh)
        self.albedo_remove_highlight.setValue(hi)
        self.albedo_brightness.setValue(br)
        self.albedo_contrast.setValue(con)
        self.albedo_saturation.setValue(sat)
        self.albedo_hue.setValue(hue)
        self.pbr_clamp_cb.setChecked(clamp)
        self.albedo_invert_cb.setChecked(inv)
        self._syncing = False
        self._apply_live_tweaks(target_map=MapType.ALBEDO)

    def _emit_normal_regen(self, live: bool = False) -> None:
        params = self.regen_params_for(MapType.NORMAL)
        if live:
            params["_live"] = True
        self._emit_regen(MapType.NORMAL, params)

    def _apply_normal_preset(
        self,
        fw: float,
        mw: float,
        lw: float,
        *,
        strength: float = 1.0,
        blur: float = 0.0,
    ) -> None:
        self._syncing = True
        self.normal_strength.setValue(strength)
        self.normal_blur.setValue(blur)
        self.normal_fine.setValue(fw)
        self.normal_medium.setValue(mw)
        self.normal_large.setValue(lw)
        self._syncing = False
        self._apply_live_tweaks(target_map=MapType.NORMAL)
        self._emit_normal_regen(live=True)

    def _apply_roughness_preset(
        self,
        *,
        br: float = 0.0,
        con: float = 1.0,
        rmin: float = 0.0,
        rmax: float = 1.0,
        blur: float = 0.0,
        inv: bool = False,
    ) -> None:
        self._syncing = True
        self.rough_brightness.setValue(br)
        self.rough_contrast.setValue(con)
        self.rough_min.setValue(rmin)
        self.rough_max.setValue(rmax)
        self.rough_blur.setValue(blur)
        self.rough_invert_cb.setChecked(inv)
        self._syncing = False
        self._apply_live_tweaks(target_map=MapType.ROUGHNESS)

    def _apply_metallic_preset(
        self,
        *,
        br: float = 0.0,
        con: float = 1.0,
        rmin: float = 0.0,
        rmax: float = 1.0,
        inv: bool = False,
    ) -> None:
        self._syncing = True
        self.metal_brightness.setValue(br)
        self.metal_contrast.setValue(con)
        self.metal_min.setValue(rmin)
        self.metal_max.setValue(rmax)
        self.metal_invert_cb.setChecked(inv)
        self._syncing = False
        self._apply_live_tweaks(target_map=MapType.METALLIC)

    def _apply_ao_preset(
        self,
        power: float,
        con: float,
        br: float,
        blur: float,
        radius_scale: float,
    ) -> None:
        self._syncing = True
        self.ao_intensity.setValue(power)
        self.ao_contrast.setValue(con)
        self.ao_brightness.setValue(br)
        self.ao_blur.setValue(blur)
        self.ao_radius_scale.setValue(radius_scale)
        self._syncing = False
        self._apply_live_tweaks(target_map=MapType.AO)
        params = self.regen_params_for(MapType.AO)
        params["_live"] = True
        self._emit_regen(MapType.AO, params)

    def _emit_height_regen(self, source: str, live: bool = False) -> None:
        params = {
            "source": source,
            "delight": self.height_delight.value(),
            "fine_weight": self.height_fine.value(),
            "mid_weight": self.height_mid.value(),
            "broad_weight": self.height_broad.value(),
            "smoothness": self.height_smooth.value(),
        }
        if live:
            params["_live"] = True
        self._emit_regen(MapType.HEIGHT, params)

    def _apply_height_preset(
        self,
        fw: float,
        mw: float,
        bw: float,
        delight: float,
        smooth: float = 0.50,
        *,
        disp: float = 0.08,
        con: float = 1.0,
        br: float = 0.0,
        hmin: float = 0.0,
        hmax: float = 1.0,
        blur: float = 0.0,
        inv: bool = False,
    ) -> None:
        self._syncing = True
        self.height_fine.setValue(fw)
        self.height_mid.setValue(mw)
        self.height_broad.setValue(bw)
        self.height_delight.setValue(delight)
        self.height_smooth.setValue(smooth)
        self.disp_scale.setValue(disp)
        self.height_contrast.setValue(con)
        self.height_brightness.setValue(br)
        self.height_min.setValue(hmin)
        self.height_max.setValue(hmax)
        self.height_blur.setValue(blur)
        self.height_invert_cb.setChecked(inv)
        self._syncing = False
        if self.disp_enabled_cb.isChecked():
            self.displacementChanged.emit(disp)
        self._apply_live_tweaks(target_map=MapType.HEIGHT)
        self._emit_height_regen("albedo", live=True)

    def _apply_sculpt_preset(
        self,
        shape: str,
        radius: float,
        softness: float,
        flatness: float,
        mid_level: float,
        *,
        detail: float = 1.25,
        con: float = 1.0,
        br: float = 0.0,
        smin: float = 0.0,
        smax: float = 1.0,
        blur: float = 0.0,
        inv: bool = False,
    ) -> None:
        self._syncing = True
        idx_m = self.sculpt_mask_combo.findData(shape)
        if idx_m >= 0:
            self.sculpt_mask_combo.setCurrentIndex(idx_m)
        idx_b = self.sculpt_baseline_combo.findData(mid_level)
        if idx_b >= 0:
            self.sculpt_baseline_combo.setCurrentIndex(idx_b)
        self.sculpt_radius.setValue(radius)
        self.sculpt_softness.setValue(softness)
        self.sculpt_flatness.setValue(flatness)
        self.sculpt_detail.setValue(detail)
        self.sculpt_contrast.setValue(con)
        self.sculpt_brightness.setValue(br)
        self.sculpt_min.setValue(smin)
        self.sculpt_max.setValue(smax)
        self.sculpt_blur.setValue(blur)
        self.sculpt_invert_cb.setChecked(inv)
        self._syncing = False
        self._apply_live_tweaks(target_map=MapType.SCULPT_ALPHA)
        params = self.regen_params_for(MapType.SCULPT_ALPHA)
        params["_live"] = True
        self._emit_regen(MapType.SCULPT_ALPHA, params)

    def _apply_edge_preset(
        self,
        con: float,
        br: float,
        blur: float,
        inv: bool,
        width: float,
    ) -> None:
        self._syncing = True
        self.edge_contrast.setValue(con)
        self.edge_brightness.setValue(br)
        self.edge_blur.setValue(blur)
        self.edge_invert_cb.setChecked(inv)
        self.edge_width.setValue(width)
        self._syncing = False
        self._apply_live_tweaks(target_map=MapType.EDGE)
        params = self.regen_params_for(MapType.EDGE)
        params["_live"] = True
        self._emit_regen(MapType.EDGE, params)

    def _apply_emission_preset(
        self,
        *,
        intensity: float = 1.0,
        sat: float = 1.0,
        hue: float = 0.0,
        blur: float = 0.0,
    ) -> None:
        self._syncing = True
        self.emission_intensity.setValue(intensity)
        self.emission_saturation.setValue(sat)
        self.emission_hue.setValue(hue)
        self.emission_blur.setValue(blur)
        self._syncing = False
        self._apply_live_tweaks(target_map=MapType.EMISSION)

    def _apply_opacity_preset(
        self,
        *,
        cutoff: float = 0.0,
        con: float = 1.0,
        br: float = 0.0,
        blur: float = 0.0,
        inv: bool = False,
    ) -> None:
        self._syncing = True
        self.opacity_cutoff.setValue(cutoff)
        self.opacity_contrast.setValue(con)
        self.opacity_brightness.setValue(br)
        self.opacity_blur.setValue(blur)
        self.opacity_invert_cb.setChecked(inv)
        self._syncing = False
        self._apply_live_tweaks(target_map=MapType.OPACITY)

    def _emit_metal_regen(self) -> None:
        self._emit_regen(
            MapType.METALLIC,
            {
                "sample_color": self._sampled_colors.get(MapType.METALLIC),
                "color_tolerance": self.metal_color_tol.value(),
            },
        )

    def _emit_rough_regen(self) -> None:
        self._emit_regen(
            MapType.ROUGHNESS,
            {
                "sample_color": self._sampled_colors.get(MapType.ROUGHNESS),
                "sample_roughness": self.rough_sample_val.value(),
                "color_tolerance": self.rough_color_tol.value(),
            },
        )

    def regen_params_for(self, map_type: MapType) -> dict[str, Any]:
        if map_type == MapType.METALLIC:
            return {
                "sample_color": self._sampled_colors.get(MapType.METALLIC),
                "color_tolerance": self.metal_color_tol.value(),
            }
        if map_type == MapType.ROUGHNESS:
            return {
                "sample_color": self._sampled_colors.get(MapType.ROUGHNESS),
                "sample_roughness": self.rough_sample_val.value(),
                "color_tolerance": self.rough_color_tol.value(),
            }
        if map_type == MapType.NORMAL:
            return {
                "strength": max(0.5, 2.5 * self.normal_strength.value()),
                "fine_weight": self.normal_fine.value(),
                "medium_weight": self.normal_medium.value(),
                "large_weight": self.normal_large.value(),
            }
        if map_type == MapType.HEIGHT:
            return {
                "source": "albedo",
                "delight": self.height_delight.value(),
                "fine_weight": self.height_fine.value(),
                "mid_weight": self.height_mid.value(),
                "broad_weight": self.height_broad.value(),
                "smoothness": self.height_smooth.value(),
            }
        if map_type == MapType.SCULPT_ALPHA:
            return {
                "falloff_shape": str(self.sculpt_mask_combo.currentData() or "circle"),
                "falloff_radius": self.sculpt_radius.value(),
                "falloff_softness": self.sculpt_softness.value(),
                "flatness": self.sculpt_flatness.value(),
                "detail_contrast": self.sculpt_detail.value(),
                "mid_level": float(self.sculpt_baseline_combo.currentData() or 0.0),
            }
        if map_type == MapType.EDGE:
            return {"radius": self.edge_width.value(), "contrast": 1.5}
        if map_type == MapType.AO:
            return {"radius_scale": self.ao_radius_scale.value()}
        return {}

    def set_sampled_color(
        self,
        map_type: MapType,
        rgb: Optional[tuple[float, float, float]],
        trigger_regen: bool = True,
    ) -> None:
        self._sampled_colors[map_type] = rgb
        swatch = self.metal_color_swatch if map_type == MapType.METALLIC else self.rough_color_swatch
        pick_btn = self.metal_pick_btn if map_type == MapType.METALLIC else self.rough_pick_btn

        pick_btn.blockSignals(True)
        pick_btn.setChecked(False)
        pick_btn.blockSignals(False)

        if rgb is None:
            swatch.setStyleSheet("background-color: #242424; border: 1px dashed #525252; border-radius: 4px;")
        else:
            r, g, b = (int(round(max(0.0, min(1.0, c)) * 255)) for c in rgb)
            swatch.setStyleSheet(f"background-color: rgb({r}, {g}, {b}); border: 1px solid #B8B8B8; border-radius: 4px;")

        if trigger_regen:
            self._emit_regen(map_type, self.regen_params_for(map_type))

    def _emit_regen(self, map_type: MapType, params: dict[str, Any]) -> None:
        self.regenerateMapRequested.emit(map_type, params)

    def set_active_map(self, map_type: MapType) -> None:
        self._active_map = map_type
        self.prop_header.setText(f"{map_type.label.upper()} PROPERTIES")
        idx = self._page_index.get(map_type, 0)
        self.prop_stack.setCurrentIndex(idx)
        self.prop_stack.updateGeometry()
        self.sync_from_controller()

    def _on_disp_enabled_toggled(self, enabled: bool) -> None:
        self.disp_scale.setEnabled(enabled)
        if not self._syncing:
            self.displacementEnabledChanged.emit(enabled)

    def set_displacement_enabled(self, enabled: bool) -> None:
        self._syncing = True
        self.disp_enabled_cb.setChecked(enabled)
        self.disp_scale.setEnabled(enabled)
        self._syncing = False

    def reset_active_slot(self) -> None:
        mt = self._active_map
        if mt == MapType.HEIGHT:
            self.set_displacement_enabled(True)
            self.displacementEnabledChanged.emit(True)
            self.disp_scale.setValue(0.08)
            self.height_fine.setValue(0.20)
            self.height_mid.setValue(0.45)
            self.height_broad.setValue(0.35)
            self.height_delight.setValue(0.35)
            self.height_smooth.setValue(0.50)
        elif mt == MapType.NORMAL:
            self.normal_fine.setValue(0.70)
            self.normal_medium.setValue(0.22)
            self.normal_large.setValue(0.08)
        elif mt == MapType.AO:
            self.ao_radius_scale.setValue(1.0)
        elif mt == MapType.SCULPT_ALPHA:
            self._syncing = True
            self.sculpt_mask_combo.setCurrentIndex(0)
            self.sculpt_baseline_combo.setCurrentIndex(0)
            self._syncing = False
            self.sculpt_radius.setValue(0.72)
            self.sculpt_softness.setValue(0.45)
            self.sculpt_flatness.setValue(0.55)
            self.sculpt_detail.setValue(1.25)
        elif mt == MapType.EDGE:
            self.edge_width.setValue(2.0)
        elif mt in (MapType.METALLIC, MapType.ROUGHNESS):
            self.set_sampled_color(mt, None, trigger_regen=False)

        slot = self._ctrl.slots[mt]
        default_adj = MapAdjustments()
        if slot.is_loaded and not slot.adjustments.is_default():
            self._ctrl.set_adjustments(mt, default_adj)
        else:
            slot.adjustments = default_adj
            self.sync_from_controller()

    def sync_from_controller(self) -> None:
        self._syncing = True
        self._tweak_timer.stop()

        a_adj = self._ctrl.slots[MapType.ALBEDO].adjustments
        self.albedo_equalize.setValue(a_adj.light_equalize)
        self.albedo_remove_shadow.setValue(a_adj.remove_shadow)
        self.albedo_remove_highlight.setValue(a_adj.remove_highlight)
        self.albedo_brightness.setValue(a_adj.brightness)
        self.albedo_contrast.setValue(a_adj.contrast)
        self.albedo_saturation.setValue(a_adj.saturation)
        self.albedo_hue.setValue(a_adj.hue_shift)
        self.pbr_clamp_cb.setChecked(a_adj.pbr_albedo_clamp)
        self.albedo_invert_cb.setChecked(a_adj.invert)

        n_slot = self._ctrl.slots[MapType.NORMAL]
        self.normal_strength.setValue(n_slot.adjustments.normal_strength)
        self.normal_blur.setValue(n_slot.adjustments.blur)
        effective_gl = (n_slot.normal_format == NormalFormat.OPENGL) ^ n_slot.adjustments.flip_green
        self.normal_fmt_btn.setText("OpenGL (+Y)" if effective_gl else "DirectX (-Y)")

        r_adj = self._ctrl.slots[MapType.ROUGHNESS].adjustments
        self.rough_brightness.setValue(r_adj.brightness)
        self.rough_contrast.setValue(r_adj.contrast)
        self.rough_min.setValue(r_adj.range_min)
        self.rough_max.setValue(r_adj.range_max)
        self.rough_blur.setValue(r_adj.blur)
        self.rough_invert_cb.setChecked(r_adj.invert)

        m_adj = self._ctrl.slots[MapType.METALLIC].adjustments
        self.metal_brightness.setValue(m_adj.brightness)
        self.metal_contrast.setValue(m_adj.contrast)
        self.metal_min.setValue(m_adj.range_min)
        self.metal_max.setValue(m_adj.range_max)
        self.metal_invert_cb.setChecked(m_adj.invert)

        ao_adj = self._ctrl.slots[MapType.AO].adjustments
        self.ao_intensity.setValue(ao_adj.ao_intensity)
        self.ao_contrast.setValue(ao_adj.contrast)
        self.ao_brightness.setValue(ao_adj.brightness)
        self.ao_blur.setValue(ao_adj.blur)

        h_adj = self._ctrl.slots[MapType.HEIGHT].adjustments
        self.height_contrast.setValue(h_adj.contrast)
        self.height_brightness.setValue(h_adj.brightness)
        self.height_min.setValue(h_adj.range_min)
        self.height_max.setValue(h_adj.range_max)
        self.height_blur.setValue(h_adj.blur)
        self.height_invert_cb.setChecked(h_adj.invert)

        sc_adj = self._ctrl.slots[MapType.SCULPT_ALPHA].adjustments
        self.sculpt_contrast.setValue(sc_adj.contrast)
        self.sculpt_brightness.setValue(sc_adj.brightness)
        self.sculpt_min.setValue(sc_adj.range_min)
        self.sculpt_max.setValue(sc_adj.range_max)
        self.sculpt_blur.setValue(sc_adj.blur)
        self.sculpt_invert_cb.setChecked(sc_adj.invert)

        ed_adj = self._ctrl.slots[MapType.EDGE].adjustments
        self.edge_contrast.setValue(ed_adj.contrast)
        self.edge_brightness.setValue(ed_adj.brightness)
        self.edge_blur.setValue(ed_adj.blur)
        self.edge_invert_cb.setChecked(ed_adj.invert)

        e_adj = self._ctrl.slots[MapType.EMISSION].adjustments
        self.emission_intensity.setValue(e_adj.emission_intensity)
        self.emission_saturation.setValue(e_adj.saturation)
        self.emission_hue.setValue(e_adj.hue_shift)
        self.emission_blur.setValue(e_adj.blur)

        o_adj = self._ctrl.slots[MapType.OPACITY].adjustments
        self.opacity_cutoff.setValue(o_adj.alpha_cutoff)
        self.opacity_contrast.setValue(o_adj.contrast)
        self.opacity_brightness.setValue(o_adj.brightness)
        self.opacity_blur.setValue(o_adj.blur)
        self.opacity_invert_cb.setChecked(o_adj.invert)

        self._syncing = False

    def _schedule_tweaks(self, *_args) -> None:
        if not self._syncing:
            self._tweak_timer.start()

    def _read_active_adjustments(self, mt: MapType, base: MapAdjustments) -> MapAdjustments:
        adj = base.clone()
        if mt == MapType.ALBEDO:
            adj.light_equalize = self.albedo_equalize.value()
            adj.remove_shadow = self.albedo_remove_shadow.value()
            adj.remove_highlight = self.albedo_remove_highlight.value()
            adj.brightness = self.albedo_brightness.value()
            adj.contrast = self.albedo_contrast.value()
            adj.saturation = self.albedo_saturation.value()
            adj.hue_shift = self.albedo_hue.value()
            adj.pbr_albedo_clamp = self.pbr_clamp_cb.isChecked()
            adj.invert = self.albedo_invert_cb.isChecked()
        elif mt == MapType.NORMAL:
            adj.normal_strength = self.normal_strength.value()
            adj.blur = self.normal_blur.value()
        elif mt == MapType.ROUGHNESS:
            adj.brightness = self.rough_brightness.value()
            adj.contrast = self.rough_contrast.value()
            adj.range_min = self.rough_min.value()
            adj.range_max = self.rough_max.value()
            adj.blur = self.rough_blur.value()
            adj.invert = self.rough_invert_cb.isChecked()
        elif mt == MapType.METALLIC:
            adj.brightness = self.metal_brightness.value()
            adj.contrast = self.metal_contrast.value()
            adj.range_min = self.metal_min.value()
            adj.range_max = self.metal_max.value()
            adj.invert = self.metal_invert_cb.isChecked()
        elif mt == MapType.AO:
            adj.ao_intensity = self.ao_intensity.value()
            adj.contrast = self.ao_contrast.value()
            adj.brightness = self.ao_brightness.value()
            adj.blur = self.ao_blur.value()
        elif mt == MapType.HEIGHT:
            adj.contrast = self.height_contrast.value()
            adj.brightness = self.height_brightness.value()
            adj.range_min = self.height_min.value()
            adj.range_max = self.height_max.value()
            adj.blur = self.height_blur.value()
            adj.invert = self.height_invert_cb.isChecked()
        elif mt == MapType.SCULPT_ALPHA:
            adj.contrast = self.sculpt_contrast.value()
            adj.brightness = self.sculpt_brightness.value()
            adj.range_min = self.sculpt_min.value()
            adj.range_max = self.sculpt_max.value()
            adj.blur = self.sculpt_blur.value()
            adj.invert = self.sculpt_invert_cb.isChecked()
        elif mt == MapType.EDGE:
            adj.contrast = self.edge_contrast.value()
            adj.brightness = self.edge_brightness.value()
            adj.blur = self.edge_blur.value()
            adj.invert = self.edge_invert_cb.isChecked()
        elif mt == MapType.EMISSION:
            adj.emission_intensity = self.emission_intensity.value()
            adj.saturation = self.emission_saturation.value()
            adj.hue_shift = self.emission_hue.value()
            adj.blur = self.emission_blur.value()
        elif mt == MapType.OPACITY:
            adj.alpha_cutoff = self.opacity_cutoff.value()
            adj.contrast = self.opacity_contrast.value()
            adj.brightness = self.opacity_brightness.value()
            adj.blur = self.opacity_blur.value()
            adj.invert = self.opacity_invert_cb.isChecked()
        return adj

    def _apply_live_tweaks(self, *_args, target_map: Optional[MapType] = None) -> None:
        if self._syncing:
            return
        self._tweak_timer.stop()

        mt = target_map or self._active_map
        slot = self._ctrl.slots[mt]
        adj = self._read_active_adjustments(mt, slot.adjustments)
        if slot.is_loaded:
            if adj != slot.adjustments:
                self._ctrl.set_adjustments(mt, adj)
        else:
            slot.adjustments = adj

    def _toggle_normal_format(self) -> None:
        n_slot = self._ctrl.slots[MapType.NORMAL]
        next_fmt = NormalFormat.OPENGL if n_slot.normal_format == NormalFormat.DIRECTX else NormalFormat.DIRECTX
        self._ctrl.set_normal_format(MapType.NORMAL, next_fmt)
        self.sync_from_controller()

    def _on_preset_changed(self) -> None:
        preset = EnginePreset(self.preset_combo.currentData())
        self._preset_summary.setText(preset.summary)
        self._custom_panel.setVisible(preset == EnginePreset.CUSTOM)
        self.settingsChanged.emit()

    def _browse_output_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Select Output Folder", self.output_dir_edit.text())
        if chosen:
            self.output_dir_edit.setText(chosen)

    def set_material_name(self, name: str) -> None:
        if name.strip():
            self.mat_name_edit.setText(name.strip())

    def set_output_dir(self, path: Path) -> None:
        self.output_dir_edit.setText(str(path))

    def reset_all_controls(self) -> None:
        self._syncing = True
        self._tweak_timer.stop()
        self._regen_timer.stop()
        self._pending_regen_map = None
        self.mat_name_edit.setText("Material")
        self.disp_enabled_cb.setChecked(True)
        self.disp_scale.setEnabled(True)
        self.disp_scale.setValue(0.05)
        self.height_fine.setValue(0.20)
        self.height_mid.setValue(0.45)
        self.height_broad.setValue(0.35)
        self.height_delight.setValue(0.35)
        self.height_smooth.setValue(0.50)
        self.normal_fine.setValue(0.70)
        self.normal_medium.setValue(0.22)
        self.normal_large.setValue(0.08)
        self.ao_radius_scale.setValue(1.0)
        self.sculpt_mask_combo.setCurrentIndex(0)
        self.sculpt_baseline_combo.setCurrentIndex(0)
        self.sculpt_radius.setValue(0.72)
        self.sculpt_softness.setValue(0.45)
        self.sculpt_flatness.setValue(0.55)
        self.sculpt_detail.setValue(1.25)
        self.edge_width.setValue(2.0)
        self.set_sampled_color(MapType.METALLIC, None, trigger_regen=False)
        self.set_sampled_color(MapType.ROUGHNESS, None, trigger_regen=False)
        self._syncing = False
        self.set_active_map(MapType.ALBEDO)

    def apply_project_settings(self, meta: dict[str, Any]) -> None:
        name = str(meta.get("material_name") or "").strip()
        if name:
            self.mat_name_edit.setText(name)
        preset_val = meta.get("preset")
        if preset_val:
            for i in range(self.preset_combo.count()):
                p = self.preset_combo.itemData(i)
                if p == preset_val or getattr(p, "value", None) == preset_val:
                    self.preset_combo.setCurrentIndex(i)
                    break
        res = meta.get("resolution")
        if res and self.res_combo.findText(str(res)) >= 0:
            self.res_combo.setCurrentText(str(res))
        fmt = meta.get("file_format")
        if fmt and self.fmt_combo.findText(str(fmt)) >= 0:
            self.fmt_combo.setCurrentText(str(fmt))
        depth = meta.get("bit_depth")
        if depth is not None:
            idx = self.depth_combo.findData(int(depth))
            if idx >= 0:
                self.depth_combo.setCurrentIndex(idx)
        out_dir = meta.get("output_dir")
        if out_dir:
            self.output_dir_edit.setText(str(out_dir))

    def get_settings(self) -> ExportSettings:
        custom_cfg = CustomPackConfig(
            suffix=self.custom_suffix.text().strip() or "Packed",
            r=self._row_r.to_binding() or ChannelBinding(None, False, 0.0),
            g=self._row_g.to_binding() or ChannelBinding(None, False, 0.0),
            b=self._row_b.to_binding() or ChannelBinding(None, False, 0.0),
            a=self._row_a.to_binding(),
        )
        return ExportSettings(
            material_name=self.mat_name_edit.text().strip() or "Material",
            output_dir=Path(self.output_dir_edit.text().strip() or "output"),
            preset=EnginePreset(self.preset_combo.currentData()),
            resolution=self.res_combo.currentText(),
            file_format=self.fmt_combo.currentText(),
            bit_depth=int(self.depth_combo.currentData() or 8),
            pbr_clamp_albedo=self.pbr_clamp_cb.isChecked(),
            custom_pack=custom_cfg,
        )
