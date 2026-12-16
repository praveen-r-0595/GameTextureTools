"""Sleek single-screen MainWindow: 44px HeaderBar + MapStrip + Full-bleed 3D/2D + StudioSidebar."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from PySide6.QtCore import QEvent, QObject, QRunnable, Qt, QThreadPool, QUrl, Signal
from PySide6.QtGui import (
    QAction,
    QDesktopServices,
    QDragEnterEvent,
    QDropEvent,
    QIcon,
    QImage,
    QKeyEvent,
    QKeySequence,
    QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QButtonGroup,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QStatusBar,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from gtt.core.generators import (
    crop_to_square,
    flip_image,
    generate_edge_from_normal,
    generate_emission_from_albedo,
    generate_hbao_from_height,
    generate_height_from_albedo,
    generate_height_from_normal,
    generate_metallic_from_albedo,
    generate_multiscale_normal,
    generate_opacity_from_albedo,
    generate_roughness_from_pbr,
    generate_roughness_from_source,
    generate_sculpt_alpha,
    make_seamless,
    rotate_90_cw,
)
from gtt.core.io import SUPPORTED_EXTENSIONS, infer_material_name, load_image, save_image
from gtt.core.models import LightingPreset, MapType, NormalFormat
from gtt.core.packing import export_packed_textures, build_packed_outputs, unpack_packed_texture
from gtt.core.project_io import load_project, save_project
from gtt.core.state import ProjectController
from gtt.render.meshes import MESH_SHAPES, MESH_SUBDIVISIONS
from gtt.render.pbr_widget import PbrGLViewport
from gtt.ui.dialogs import BatchPackDialog, TileMapsDialog, UnpackDialog
from gtt.ui.map_strip import MapStrip
from gtt.ui.online_dialog import OnlineTextureDialog
from gtt.ui.sidebar import StudioSidebar
from gtt.ui.theme import apply_dark_titlebar, get_app_icon
from gtt.ui.viewport2d import TextureViewport2D


class WorkerSignals(QObject):
    finished = Signal(object)
    error = Signal(str)


class TaskWorker(QRunnable):
    def __init__(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        super().__init__()
        self._fn = fn
        self._args = args
        self._kwargs = kwargs
        self.signals = WorkerSignals()

    def run(self) -> None:
        try:
            res = self._fn(*self._args, **self._kwargs)
            self.signals.finished.emit(res)
        except Exception as exc:
            self.signals.error.emit(str(exc))


class MainWindow(QMainWindow):
    """Streamlined 3D-first single-screen PBR studio."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Game Texture Tools")
        self.setMinimumSize(1220, 680)
        self.resize(1380, 840)
        self.setAcceptDrops(True)
        self.setWindowState(Qt.WindowState.WindowMaximized)
        self.setWindowIcon(get_app_icon())

        self.controller = ProjectController(self)
        self._view_mode = "3d"
        self._pick_target: Optional[MapType] = None
        self._online_dlg: Optional[OnlineTextureDialog] = None
        self._packed_cache: dict[str, np.ndarray] = {}
        self._active_workers: set[TaskWorker] = set()
        self._regen_in_flight: set[MapType] = set()
        self._regen_queued: dict[MapType, dict[str, Any]] = {}
        self._regen_seq: dict[MapType, int] = {}

        self._build_ui()
        self._build_shortcuts()
        self._connect_signals()
        self.set_view_mode("3d")
        self._refresh_all()

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # --- Single 44px Header Bar ---
        header = QFrame()
        header.setObjectName("HeaderBar")
        header.setFixedHeight(44)
        hl = QHBoxLayout(header)
        hl.setContentsMargins(10, 4, 10, 4)
        hl.setSpacing(5)

        title_lbl = QLabel("Game Texture Tools")
        title_lbl.setStyleSheet("font-size: 13px; font-weight: 700; color: #F2F2F2; background: transparent;")
        hl.addWidget(title_lbl)

        self.new_btn = QPushButton("New")
        self.new_btn.setObjectName("ChipButton")
        self.new_btn.setToolTip("Start a new empty material (Ctrl+N)")
        self.new_btn.clicked.connect(self.new_project)
        hl.addWidget(self.new_btn)

        file_btn = QToolButton()
        file_btn.setText("File")
        file_btn.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        file_btn.clicked.connect(self.prompt_load_files)
        file_menu = QMenu(file_btn)
        act_new = QAction("New Material (Ctrl+N)", file_menu)
        act_new.triggered.connect(self.new_project)
        act_files = QAction("Open Image(s)... (Ctrl+O)", file_menu)
        act_files.triggered.connect(self.prompt_load_files)
        act_folder = QAction("Open Material Folder... (Ctrl+Shift+O)", file_menu)
        act_folder.triggered.connect(self.prompt_load_folder)
        act_open_proj = QAction("Open Project (.gtt)...", file_menu)
        act_open_proj.triggered.connect(self.open_project_dialog)
        act_save_proj = QAction("Save Project (.gtt)... (Ctrl+S)", file_menu)
        act_save_proj.triggered.connect(self.save_project_dialog)
        act_save_map = QAction("Save Active Map... (Ctrl+Shift+S)", file_menu)
        act_save_map.triggered.connect(self.save_active_map_dialog)
        act_paste = QAction("Paste Image (Ctrl+V)", file_menu)
        act_paste.triggered.connect(lambda: self.paste_from_clipboard())
        act_copy = QAction("Copy Active Map (Ctrl+C)", file_menu)
        act_copy.triggered.connect(lambda: self.copy_map_to_clipboard())

        file_menu.addAction(act_new)
        file_menu.addSeparator()
        file_menu.addAction(act_files)
        file_menu.addAction(act_folder)
        file_menu.addAction(act_open_proj)
        file_menu.addSeparator()
        file_menu.addAction(act_save_proj)
        file_menu.addAction(act_save_map)
        file_menu.addSeparator()
        file_menu.addAction(act_paste)
        file_menu.addAction(act_copy)
        file_btn.setMenu(file_menu)
        hl.addWidget(file_btn)

        self.online_btn = QPushButton("Online")
        self.online_btn.setObjectName("ChipButton")
        self.online_btn.setToolTip("Search & import CC0 PBR textures & stock photos (Ctrl+Shift+F)")
        self.online_btn.clicked.connect(self.open_online_library)
        hl.addWidget(self.online_btn)

        tools_btn = QToolButton()
        tools_btn.setText("Tools")
        tools_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        tools_menu = QMenu(tools_btn)
        act_rebuild = QAction("Rebuild All PBR Maps", tools_menu)
        act_rebuild.triggered.connect(self.rebuild_all_pbr_maps)
        act_seamless = QAction("Tile Maps (Seamless)...", tools_menu)
        act_seamless.triggered.connect(self.open_tile_maps_dialog)
        act_crop = QAction("Crop All to Square", tools_menu)
        act_crop.triggered.connect(lambda: self.transform_loaded_maps("square"))
        act_rot = QAction("Rotate All 90° CW", tools_menu)
        act_rot.triggered.connect(lambda: self.transform_loaded_maps("rot90"))
        act_fh = QAction("Flip All Horizontal", tools_menu)
        act_fh.triggered.connect(lambda: self.transform_loaded_maps("flip_h"))
        act_fv = QAction("Flip All Vertical", tools_menu)
        act_fv.triggered.connect(lambda: self.transform_loaded_maps("flip_v"))
        act_batch = QAction("Batch Pack Folder...", tools_menu)
        act_batch.triggered.connect(self.open_batch_dialog)
        act_unpack = QAction("Unpack ORM / MaskMap...", tools_menu)
        act_unpack.triggered.connect(self.open_unpack_dialog)
        act_clear = QAction("Clear All Maps", tools_menu)
        act_clear.triggered.connect(self.clear_all_slots)

        tools_menu.addAction(act_rebuild)
        tools_menu.addAction(act_seamless)
        tools_menu.addSeparator()
        tools_menu.addAction(act_crop)
        tools_menu.addAction(act_rot)
        tools_menu.addAction(act_fh)
        tools_menu.addAction(act_fv)
        tools_menu.addSeparator()
        tools_menu.addAction(act_batch)
        tools_menu.addAction(act_unpack)
        tools_menu.addSeparator()
        tools_menu.addAction(act_clear)
        tools_btn.setMenu(tools_menu)
        hl.addWidget(tools_btn)

        hl.addStretch(1)

        # Segmented View Switcher: [ 3D | 2D | Packed ]
        self._mode_group = QButtonGroup(self)
        self._mode_btns: dict[str, QPushButton] = {}
        for key, label in (("3d", "3D"), ("2d", "2D"), ("packed", "Packed")):
            btn = QPushButton(label)
            btn.setObjectName("ChipButton")
            btn.setCheckable(True)
            btn.setChecked(key == "3d")
            btn.clicked.connect(lambda checked, m=key: self.set_view_mode(m))
            self._mode_group.addButton(btn)
            self._mode_btns[key] = btn
            hl.addWidget(btn)

        # Contextual 3D controls in header
        self.mesh_combo = QComboBox()
        self.mesh_combo.addItems(list(MESH_SHAPES))
        self.subdiv_combo = QComboBox()
        for n in MESH_SUBDIVISIONS:
            self.subdiv_combo.addItem(f"Subdiv {n}×", n)
        self.subdiv_combo.setToolTip("Mesh subdivision density (more vertices for sharper 3D height displacement)")
        self.tile_combo = QComboBox()
        self.tile_combo.addItems(["1×", "2×", "3×", "4×"])
        self.light_combo = QComboBox()
        for lp in LightingPreset:
            self.light_combo.addItem(lp.value, lp)
        self.height_toggle_btn = QPushButton("Height")
        self.height_toggle_btn.setObjectName("ChipButton")
        self.height_toggle_btn.setCheckable(True)
        self.height_toggle_btn.setChecked(True)
        self.height_toggle_btn.setToolTip("Toggle 3D height vertex displacement on/off")
        self.spin_btn = QPushButton("Spin")
        self.spin_btn.setObjectName("ChipButton")
        self.spin_btn.setCheckable(True)
        self.spin_btn.setToolTip("Toggle 3D turntable auto-rotation")
        self.reset_cam_btn = QPushButton("Reset")
        self.reset_cam_btn.setObjectName("ChipButton")
        self.reset_cam_btn.setToolTip("Reset & center view (F)")
        self._3d_controls = [
            self.mesh_combo,
            self.subdiv_combo,
            self.tile_combo,
            self.light_combo,
            self.height_toggle_btn,
            self.spin_btn,
            self.reset_cam_btn,
        ]
        for w in self._3d_controls:
            hl.addWidget(w)

        # Contextual Packed selector
        self.packed_combo = QComboBox()
        self.packed_combo.setMinimumWidth(150)
        self.packed_combo.setVisible(False)
        hl.addWidget(self.packed_combo)

        hl.addStretch(1)

        self.undo_btn = QPushButton("Undo")
        self.undo_btn.setObjectName("ChipButton")
        self.undo_btn.setEnabled(False)
        self.undo_btn.clicked.connect(self.controller.undo_stack.undo)
        self.redo_btn = QPushButton("Redo")
        self.redo_btn.setObjectName("ChipButton")
        self.redo_btn.setEnabled(False)
        self.redo_btn.clicked.connect(self.controller.undo_stack.redo)
        hl.addWidget(self.undo_btn)
        hl.addWidget(self.redo_btn)

        outer.addWidget(header)

        # --- Body: Slim MapStrip | Full-Bleed Center Stack | StudioSidebar ---
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        self.map_strip = MapStrip()
        self.viewport_stack = QStackedWidget()
        self.viewport3d = PbrGLViewport()
        self.viewport2d = TextureViewport2D()
        self.viewport_stack.addWidget(self.viewport3d)
        self.viewport_stack.addWidget(self.viewport2d)
        self.sidebar = StudioSidebar(self.controller)

        body.addWidget(self.map_strip)
        body.addWidget(self.viewport_stack, stretch=1)
        body.addWidget(self.sidebar)
        outer.addLayout(body, stretch=1)

        # --- Slim Status Bar ---
        status = QStatusBar(self)
        self.setStatusBar(status)
        self._progress = QProgressBar()
        self._progress.setFixedWidth(130)
        self._progress.setVisible(False)
        status.addPermanentWidget(self._progress)
        status.showMessage("Drop any image for instant 3D PBR, or drop PBR map files to pack.")

    def _build_shortcuts(self) -> None:
        QShortcut(QKeySequence("Ctrl+N"), self, self.new_project)
        QShortcut(QKeySequence("Ctrl+O"), self, self.prompt_load_files)
        QShortcut(QKeySequence("Ctrl+Shift+O"), self, self.prompt_load_folder)
        QShortcut(QKeySequence("Ctrl+S"), self, self.save_project_dialog)
        QShortcut(QKeySequence("Ctrl+Shift+S"), self, self.save_active_map_dialog)
        QShortcut(QKeySequence("Ctrl+C"), self, lambda: self.copy_map_to_clipboard())
        QShortcut(QKeySequence("Ctrl+V"), self, lambda: self.paste_from_clipboard())
        QShortcut(QKeySequence("Ctrl+Shift+F"), self, self.open_online_library)
        QShortcut(QKeySequence.StandardKey.Undo, self, self.controller.undo_stack.undo)
        QShortcut(QKeySequence.StandardKey.Redo, self, self.controller.undo_stack.redo)
        QShortcut(QKeySequence("Ctrl+E"), self, self.pack_and_export)
        QShortcut(QKeySequence("1"), self, lambda: self.set_view_mode("3d"))
        QShortcut(QKeySequence("2"), self, lambda: self.set_view_mode("2d"))
        QShortcut(QKeySequence("3"), self, lambda: self.set_view_mode("packed"))

    def _connect_signals(self) -> None:
        self.map_strip.slotSelected.connect(self.controller.select_map)
        self.map_strip.slotDoubleClicked.connect(self._on_slot_double_clicked)
        self.map_strip.browseRequested.connect(self._browse_slot)
        self.map_strip.clearRequested.connect(self.controller.clear_slot)
        self.map_strip.saveSlotRequested.connect(lambda mt: self.save_single_map(mt))
        self.map_strip.copySlotRequested.connect(self.copy_map_to_clipboard)
        self.map_strip.pasteSlotRequested.connect(self.paste_from_clipboard)
        self.map_strip.regenSlotRequested.connect(lambda mt: self.regenerate_single_map(mt, self.sidebar.regen_params_for(mt)))
        self.map_strip.fileDropped.connect(self._on_row_drop)
        self.map_strip.fillMissingRequested.connect(lambda: self.auto_generate_missing_maps(silent=False))
        self.map_strip.rebuildAllRequested.connect(self.rebuild_all_pbr_maps)

        self.mesh_combo.currentTextChanged.connect(self.viewport3d.set_shape)
        self.subdiv_combo.currentIndexChanged.connect(self._on_subdiv_changed)
        self.tile_combo.currentTextChanged.connect(lambda t: self.viewport3d.set_uv_scale(float(t.rstrip("×"))))
        self.light_combo.currentIndexChanged.connect(
            lambda: self.viewport3d.set_lighting_preset(LightingPreset(self.light_combo.currentData()))
        )
        self.height_toggle_btn.toggled.connect(self._set_height_displacement_enabled)
        self.spin_btn.toggled.connect(self.viewport3d.set_turntable)
        self.reset_cam_btn.clicked.connect(self.reset_active_view)
        self.packed_combo.currentTextChanged.connect(self._on_packed_choice_changed)

        for combo in (self.mesh_combo, self.subdiv_combo, self.tile_combo, self.light_combo, self.packed_combo):
            combo.installEventFilter(self)

        self.sidebar.displacementChanged.connect(self.viewport3d.set_displacement_scale)
        self.sidebar.displacementEnabledChanged.connect(self._set_height_displacement_enabled)
        self.sidebar.regenerateMapRequested.connect(self.regenerate_single_map)
        self.sidebar.colorPickModeRequested.connect(self._on_color_pick_mode)
        self.sidebar.saveMapRequested.connect(lambda mt: self.save_single_map(mt))
        self.sidebar.settingsChanged.connect(self._on_export_settings_changed)
        self.sidebar.exportRequested.connect(self.pack_and_export)
        self.viewport2d.colorPicked.connect(self._on_viewport_color_picked)

        self.controller.slotChanged.connect(self._on_slot_changed)
        self.controller.selectionChanged.connect(self._on_selection_changed)
        self.controller.undo_stack.canUndoChanged.connect(self.undo_btn.setEnabled)
        self.controller.undo_stack.canRedoChanged.connect(self.redo_btn.setEnabled)
        self.controller.undo_stack.undoTextChanged.connect(lambda t: self.undo_btn.setToolTip(f"Undo {t}" if t else "Undo"))
        self.controller.undo_stack.redoTextChanged.connect(lambda t: self.redo_btn.setToolTip(f"Redo {t}" if t else "Redo"))

    # --- View Modes & Refresh ---

    def _on_subdiv_changed(self) -> None:
        level = int(self.subdiv_combo.currentData() or 1)
        self.viewport3d.set_subdivision(level)
        verts = self.viewport3d.vertex_count
        tris = verts // 3
        self.statusBar().showMessage(
            f"{self.mesh_combo.currentText()} • Subdiv {level}× ({verts:,} verts / {tris:,} tris)"
        )

    def reset_active_view(self) -> None:
        if self._view_mode == "3d":
            self.viewport3d.reset_camera()
        else:
            self.viewport2d.reset_view()

    def _is_f_reset_event(self, event: QEvent) -> bool:
        if event.type() != QEvent.Type.KeyPress:
            return False
        key_ev = event  # type: ignore[assignment]
        return (
            isinstance(key_ev, QKeyEvent)
            and key_ev.key() == Qt.Key.Key_F
            and key_ev.modifiers() == Qt.KeyboardModifier.NoModifier
        )

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_F and event.modifiers() == Qt.KeyboardModifier.NoModifier:
            focused = QApplication.focusWidget()
            if not isinstance(focused, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox)):
                self.reset_active_view()
                event.accept()
                return
        super().keyPressEvent(event)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched in (self.mesh_combo, self.subdiv_combo, self.tile_combo, self.light_combo, self.packed_combo):
            if self._is_f_reset_event(event):
                self.reset_active_view()
                return True
        return super().eventFilter(watched, event)

    @property
    def view_mode(self) -> str:
        return self._view_mode

    def set_view_mode(self, mode: str) -> None:
        self._view_mode = mode
        for k, btn in self._mode_btns.items():
            btn.setChecked(k == mode)
        for w in self._3d_controls:
            w.setVisible(mode == "3d")
        self.packed_combo.setVisible(mode == "packed")
        self.viewport_stack.setCurrentWidget(self.viewport3d if mode == "3d" else self.viewport2d)
        self._refresh_viewport(reset_fit=True)

    def _on_slot_double_clicked(self, map_type: MapType) -> None:
        self.controller.select_map(map_type)
        self.set_view_mode("2d")

    def _on_slot_changed(self, map_type: MapType) -> None:
        slot = self.controller.slots[map_type]
        self.map_strip.update_row(slot, self.controller.evaluated_preview(map_type))
        self.sidebar.sync_from_controller()
        self._refresh_viewport(reset_fit=False)

    def _on_selection_changed(self, map_type: MapType) -> None:
        self._cancel_pick_mode()
        self.map_strip.set_selected(map_type)
        self.sidebar.set_active_map(map_type)
        if self._view_mode == "2d":
            self._refresh_viewport(reset_fit=True)

    def _cancel_pick_mode(self) -> None:
        if self._pick_target is not None:
            self._pick_target = None
            self.viewport2d.set_pick_mode(False)

    def _on_color_pick_mode(self, target_map: MapType, enabled: bool) -> None:
        if not enabled:
            self._pick_target = None
            self.viewport2d.set_pick_mode(False)
            self._refresh_viewport(reset_fit=False)
            return
        albedo = self.controller.evaluated_preview(MapType.ALBEDO)
        if albedo is None:
            QMessageBox.warning(self, "Missing Albedo", "Load an Albedo map first to sample colors.")
            self.sidebar.set_sampled_color(target_map, None, trigger_regen=False)
            return
        self._pick_target = target_map
        self.set_view_mode("2d")
        self.viewport2d.display_image(albedo, "Albedo (Pick Color Mask)", reset_fit=True)
        self.viewport2d.set_pick_mode(True)
        self.statusBar().showMessage(f"Click in the 2D Albedo view to pick a color for {target_map.label}...")

    def _on_viewport_color_picked(self, rgb: tuple[float, float, float]) -> None:
        target = self._pick_target
        self._pick_target = None
        if target is None:
            return
        self.sidebar.set_sampled_color(target, rgb, trigger_regen=True)
        self._refresh_viewport(reset_fit=False)
        r, g, b = (int(round(c * 255)) for c in rgb)
        self.statusBar().showMessage(f"Sampled RGB({r}, {g}, {b}) for {target.label} mask.")

    def _on_export_settings_changed(self) -> None:
        if self._view_mode == "packed":
            self._refresh_viewport(reset_fit=False)

    def _on_packed_choice_changed(self, name: str) -> None:
        if self._view_mode != "packed" or not name:
            return
        arr = self._packed_cache.get(name)
        if arr is not None:
            h, w = arr.shape[:2]
            self.viewport2d.display_image(arr, f"Packed: {name}  ({w}×{h})", reset_fit=True)

    def _refresh_all(self) -> None:
        for mt, slot in self.controller.slots.items():
            self.map_strip.update_row(slot, self.controller.evaluated_preview(mt))
        self.map_strip.set_selected(self.controller.selected_map)
        self.sidebar.set_active_map(self.controller.selected_map)
        self._refresh_viewport(reset_fit=True)

    def _refresh_viewport(self, reset_fit: bool) -> None:
        if self._view_mode == "3d":
            maps, norm_fmt = self.controller.material_preview_dict()
            self.viewport3d.update_material(maps, norm_fmt)
        elif self._view_mode == "2d":
            mt = self.controller.selected_map
            slot = self.controller.slots[mt]
            arr = self.controller.evaluated_preview(mt)
            if arr is None:
                self.viewport2d.display_image(None, f"{mt.label} — Empty", reset_fit=True)
            else:
                res = slot.resolution
                src = slot.path.name if slot.path else "Generated"
                res_txt = f"{res[0]}×{res[1]}" if res else ""
                self.viewport2d.display_image(
                    arr,
                    f"{mt.label}  •  {src} ({res_txt})",
                    reset_fit=reset_fit,
                    raw_arr=slot.preview_image,
                )
        elif self._view_mode == "packed":
            settings = self.sidebar.get_settings()
            self._packed_cache = build_packed_outputs(self.controller.slots, settings, preview_mode=True)
            names = list(self._packed_cache.keys())
            self.packed_combo.blockSignals(True)
            prev = self.packed_combo.currentText()
            self.packed_combo.clear()
            self.packed_combo.addItems(names)
            if prev in names:
                self.packed_combo.setCurrentText(prev)
            self.packed_combo.blockSignals(False)
            if not names:
                self.viewport2d.display_image(None, "Packed Preview — No textures loaded", reset_fit=True)
            else:
                chosen = self.packed_combo.currentText() or names[0]
                arr = self._packed_cache[chosen]
                h, w = arr.shape[:2]
                self.viewport2d.display_image(arr, f"Packed: {chosen}  ({w}×{h})", reset_fit=reset_fit)

    # --- Background Runner ---

    def _set_busy(self, busy: bool, message: str) -> None:
        if busy:
            self._progress.setRange(0, 0)
            self._progress.setVisible(True)
        else:
            self._progress.setVisible(False)
        self.statusBar().showMessage(message)

    def _run_background(
        self,
        label: str,
        fn: Callable[..., Any],
        on_done: Callable[[Any], None],
        *args: Any,
        on_error: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._set_busy(True, label)
        worker = TaskWorker(fn, *args)
        self._active_workers.add(worker)

        def _done(res: Any) -> None:
            self._active_workers.discard(worker)
            if not self._active_workers:
                self._set_busy(False, "Ready")
            on_done(res)

        def _err(err: str) -> None:
            self._active_workers.discard(worker)
            self._set_busy(False, f"Error: {err}")
            if on_error is not None:
                on_error(err)
            else:
                QMessageBox.critical(self, "Error", err)

        worker.signals.finished.connect(_done)
        worker.signals.error.connect(_err)
        QThreadPool.globalInstance().start(worker)

    # --- File Loading & Zero-Click Auto-PBR ---

    def prompt_load_files(self) -> None:
        ext_list = " ".join(f"*{ext}" for ext in sorted(SUPPORTED_EXTENSIONS))
        files, _ = QFileDialog.getOpenFileNames(
            self, "Open Texture Files", "", f"Image Files ({ext_list});;All Files (*.*)"
        )
        if files:
            self.load_files([Path(f) for f in files])

    def prompt_load_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Open Material Folder", "")
        if folder:
            self.load_files([Path(folder)])

    def _browse_slot(self, map_type: MapType) -> None:
        ext_list = " ".join(f"*{ext}" for ext in sorted(SUPPORTED_EXTENSIONS))
        file_path, _ = QFileDialog.getOpenFileName(
            self, f"Select {map_type.label}", "", f"Image Files ({ext_list});;All Files (*.*)"
        )
        if file_path:
            self._on_row_drop(map_type, Path(file_path))

    def _on_row_drop(self, map_type: MapType, path: Path) -> None:
        try:
            self.controller.load_single_slot(map_type, path)
            self.statusBar().showMessage(f"Loaded {map_type.label}: {path.name}")
        except Exception as exc:
            QMessageBox.critical(self, "Load Error", f"Could not load {path.name}:\n{exc}")

    def load_files(self, paths: list[Path]) -> int:
        try:
            count, matched, unmatched, single_albedo = self.controller.load_files(paths)
        except Exception as exc:
            QMessageBox.warning(self, "Load Error", str(exc))
            return 0

        if matched:
            inferred = infer_material_name(matched)
            mat_name = matched[0].stem if (inferred == "Material" and len(matched) == 1) else inferred
            self.sidebar.set_material_name(mat_name)

        if single_albedo:
            self.statusBar().showMessage(f"Loaded {matched[0].name} — auto-generating PBR maps...")
            self.auto_generate_missing_maps(silent=True)
            return count

        msg = f"Loaded {count} map(s)."
        if unmatched:
            msg += f" Skipped {len(unmatched)} unrecognized file(s)."
        self.statusBar().showMessage(msg)
        return count

    def _invalidate_pending_regen(self) -> None:
        self._regen_queued.clear()
        for mt in MapType:
            self._regen_seq[mt] = self._regen_seq.get(mt, 0) + 1

    def new_project(self) -> None:
        self._cancel_pick_mode()
        self._invalidate_pending_regen()
        self.spin_btn.setChecked(False)
        self._set_height_displacement_enabled(True)
        self.controller.reset_project()
        self.sidebar.reset_all_controls()
        self.viewport3d.reset_camera()
        self.statusBar().showMessage("New empty material — drop an image, paste (Ctrl+V), or browse Online.")

    def _set_height_displacement_enabled(self, enabled: bool) -> None:
        self.viewport3d.set_displacement_enabled(enabled)
        self.height_toggle_btn.blockSignals(True)
        self.height_toggle_btn.setChecked(enabled)
        self.height_toggle_btn.blockSignals(False)
        self.sidebar.set_displacement_enabled(enabled)

    def clear_all_slots(self) -> None:
        self._invalidate_pending_regen()
        if self.controller.clear_all():
            self.statusBar().showMessage("Cleared all maps.")

    def rebuild_all_pbr_maps(self) -> None:
        self.auto_generate_missing_maps(silent=False, overwrite=True)

    def auto_generate_missing_maps(self, silent: bool = False, overwrite: bool = False) -> None:
        albedo = self.controller.evaluated_source(MapType.ALBEDO)
        existing_height = self.controller.evaluated_source(MapType.HEIGHT)
        existing_normal = self.controller.evaluated_source(MapType.NORMAL)
        if albedo is None and existing_height is None and existing_normal is None:
            if not silent:
                QMessageBox.warning(self, "Missing Source", "Load an Albedo, Height, or Normal map first.")
            return

        n_slot = self.controller.slots[MapType.NORMAL]
        effective_gl = (n_slot.normal_format == NormalFormat.OPENGL) ^ n_slot.adjustments.flip_green
        existing_nrm_fmt = NormalFormat.OPENGL if effective_gl else NormalFormat.DIRECTX
        target_fmt = self.sidebar.get_settings().preset.target_normal_format

        def _job() -> dict[MapType, tuple[np.ndarray, NormalFormat]]:
            created: dict[MapType, tuple[np.ndarray, NormalFormat]] = {}
            height = None if overwrite else existing_height
            if height is None:
                if (not overwrite) and existing_normal is not None:
                    height = generate_height_from_normal(
                        existing_normal, normal_format=existing_nrm_fmt, seamless=True
                    )
                    created[MapType.HEIGHT] = (height, NormalFormat.DIRECTX)
                elif albedo is not None:
                    height = generate_height_from_albedo(albedo)
                    created[MapType.HEIGHT] = (height, NormalFormat.DIRECTX)
                else:
                    height = existing_height

            ao = None if overwrite else self.controller.evaluated_source(MapType.AO)
            if ao is None and height is not None:
                ao = generate_hbao_from_height(height)
                created[MapType.AO] = (ao, NormalFormat.DIRECTX)

            if (overwrite or not self.controller.slots[MapType.NORMAL].is_loaded) and height is not None:
                created[MapType.NORMAL] = (
                    generate_multiscale_normal(height, strength=2.5, normal_format=target_fmt, seamless=True),
                    target_fmt,
                )

            if (overwrite or not self.controller.slots[MapType.SCULPT_ALPHA].is_loaded) and height is not None:
                sculpt_params = self.sidebar.regen_params_for(MapType.SCULPT_ALPHA)
                created[MapType.SCULPT_ALPHA] = (
                    generate_sculpt_alpha(height, **sculpt_params),
                    NormalFormat.DIRECTX,
                )

            if overwrite or not self.controller.slots[MapType.EDGE].is_loaded:
                edge_nrm = created[MapType.NORMAL][0] if MapType.NORMAL in created else None
                if edge_nrm is None:
                    edge_nrm = existing_normal
                edge_fmt = created[MapType.NORMAL][1] if MapType.NORMAL in created else existing_nrm_fmt
                if edge_nrm is not None:
                    created[MapType.EDGE] = (
                        generate_edge_from_normal(edge_nrm, normal_format=edge_fmt),
                        NormalFormat.DIRECTX,
                    )

            if overwrite or not self.controller.slots[MapType.ROUGHNESS].is_loaded:
                if albedo is not None:
                    created[MapType.ROUGHNESS] = (
                        generate_roughness_from_pbr(albedo, height=height, ao=ao),
                        NormalFormat.DIRECTX,
                    )
                elif height is not None:
                    created[MapType.ROUGHNESS] = (
                        generate_roughness_from_source(height),
                        NormalFormat.DIRECTX,
                    )

            if overwrite or not self.controller.slots[MapType.METALLIC].is_loaded:
                if albedo is not None:
                    created[MapType.METALLIC] = (generate_metallic_from_albedo(albedo), NormalFormat.DIRECTX)
                elif height is not None:
                    created[MapType.METALLIC] = (np.zeros_like(height, dtype=np.float32), NormalFormat.DIRECTX)

            if overwrite or not self.controller.slots[MapType.EMISSION].is_loaded:
                if albedo is not None:
                    created[MapType.EMISSION] = (generate_emission_from_albedo(albedo), NormalFormat.DIRECTX)
                elif height is not None:
                    created[MapType.EMISSION] = (np.zeros_like(height, dtype=np.float32), NormalFormat.DIRECTX)

            if overwrite or not self.controller.slots[MapType.OPACITY].is_loaded:
                if albedo is not None:
                    created[MapType.OPACITY] = (generate_opacity_from_albedo(albedo), NormalFormat.DIRECTX)
                elif height is not None:
                    created[MapType.OPACITY] = (np.ones_like(height, dtype=np.float32), NormalFormat.DIRECTX)
            return created

        desc = "Rebuild All PBR" if overwrite else "Auto-Generate PBR"

        def _done(created: dict[MapType, tuple[np.ndarray, NormalFormat]]) -> None:
            if created:
                self.controller.commit_generated_maps(created, desc, select_first=False)
                verb = "Rebuilt" if overwrite else "Ready — generated"
                self.statusBar().showMessage(f"{verb} {', '.join(m.label for m in created)}.")
            else:
                self.statusBar().showMessage("All generatable maps are already loaded.")

        self._run_background("Generating PBR maps...", _job, _done)

    def transform_loaded_maps(self, op: str) -> None:
        loaded = [
            (mt, s.source_image, s.normal_format)
            for mt, s in self.controller.slots.items()
            if s.is_loaded and s.source_image is not None
        ]
        if not loaded:
            QMessageBox.warning(self, "No Maps", "Load at least one texture first.")
            return

        labels = {
            "square": "Crop Square",
            "rot90": "Rotate 90° CW",
            "flip_h": "Flip Horizontal",
            "flip_v": "Flip Vertical",
        }

        def _job() -> dict[MapType, tuple[np.ndarray, NormalFormat]]:
            out: dict[MapType, tuple[np.ndarray, NormalFormat]] = {}
            for mt, src, fmt in loaded:
                is_nrm = mt == MapType.NORMAL
                if op == "square":
                    out[mt] = (crop_to_square(src), fmt)
                elif op == "rot90":
                    out[mt] = (rotate_90_cw(src, is_normal=is_nrm, normal_format=fmt), fmt)
                elif op == "flip_h":
                    out[mt] = (flip_image(src, horizontal=True, is_normal=is_nrm), fmt)
                elif op == "flip_v":
                    out[mt] = (flip_image(src, horizontal=False, is_normal=is_nrm), fmt)
            return out

        title = labels.get(op, "Transform")
        self._run_background(
            f"Applying {title}...",
            _job,
            lambda res: (
                self.controller.commit_generated_maps(res, title, select_first=False, generated_flag=False),
                self.statusBar().showMessage(f"Applied {title} to {len(res)} map(s)."),
            ),
        )

    def copy_map_to_clipboard(self, map_type: Optional[MapType] = None) -> None:
        mt = map_type or self.controller.selected_map
        arr = self.controller.evaluated_source(mt)
        if arr is None:
            self.statusBar().showMessage(f"{mt.label} is empty — nothing to copy.")
            return
        u8 = np.rint(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
        h, w, c = u8.shape
        if c == 3:
            alpha = np.full((h, w, 1), 255, dtype=np.uint8)
            rgba = np.ascontiguousarray(np.concatenate([u8, alpha], axis=2))
        else:
            rgba = np.ascontiguousarray(u8[:, :, :4])
        qimg = QImage(rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
        QApplication.clipboard().setImage(qimg)
        self.statusBar().showMessage(f"Copied {mt.label} ({w}×{h}) to clipboard.")

    def paste_from_clipboard(self, target_map: Optional[MapType] = None) -> None:
        clip = QApplication.clipboard()
        mime = clip.mimeData()
        if mime is not None and mime.hasUrls():
            paths = [Path(u.toLocalFile()) for u in mime.urls() if u.isLocalFile()]
            valid = [p for p in paths if p.is_dir() or p.suffix.lower() in SUPPORTED_EXTENSIONS]
            if valid:
                self.load_files(valid)
                return

        img = clip.image()
        if img.isNull():
            self.statusBar().showMessage("Clipboard does not contain an image.")
            return

        mt = target_map or self.controller.selected_map
        rgba_img = img.convertToFormat(QImage.Format.Format_RGBA8888)
        w, h = rgba_img.width(), rgba_img.height()
        raw = bytes(rgba_img.constBits())[: w * h * 4]
        arr_u8 = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 4)).copy()
        arr_f32 = arr_u8.astype(np.float32) / 255.0
        if int(arr_u8[:, :, 3].min()) >= 254:
            arr_f32 = np.ascontiguousarray(arr_f32[:, :, :3], dtype=np.float32)

        should_auto_pbr = self.controller.load_pasted_image(mt, arr_f32)
        self.statusBar().showMessage(f"Pasted {w}×{h} image into {mt.label}.")
        if should_auto_pbr:
            self.auto_generate_missing_maps(silent=True)

    def save_active_map_dialog(self) -> None:
        self.save_single_map(self.controller.selected_map)

    def save_single_map(self, map_type: MapType, out_path: Optional[Path] = None) -> Optional[Path]:
        arr = self.controller.evaluated_source(map_type)
        if arr is None:
            QMessageBox.warning(self, "Empty Map", f"{map_type.label} map is empty.")
            return None
        if out_path is None:
            settings = self.sidebar.get_settings()
            default_name = f"{settings.material_name}_{map_type.label}.png"
            chosen, _ = QFileDialog.getSaveFileName(
                self,
                f"Save {map_type.label} Map",
                str((settings.output_dir / default_name)),
                "PNG Image (*.png);;TGA Image (*.tga);;TIFF Image (*.tif *.tiff);;JPEG Image (*.jpg)",
            )
            if not chosen:
                return None
            out_path = Path(chosen)
        ext = out_path.suffix.lstrip(".").upper() or "PNG"
        depth = 16 if (map_type in (MapType.HEIGHT, MapType.SCULPT_ALPHA) and ext in ("PNG", "TIF", "TIFF")) else 8
        saved = save_image(arr, out_path, ext, bit_depth=depth)
        self.statusBar().showMessage(f"Saved {map_type.label} -> {saved.name}")
        return saved

    def save_project_dialog(self) -> None:
        settings = self.sidebar.get_settings()
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            "Save Game Texture Tools Project",
            f"{settings.material_name}.gtt",
            "GTT Project (*.gtt)",
        )
        if chosen:
            saved = self.save_project_file(Path(chosen))
            self.statusBar().showMessage(f"Saved project: {saved.name}")

    def save_project_file(self, path: Path) -> Path:
        return save_project(path, self.controller.slots, self.sidebar.get_settings())

    def open_project_dialog(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "Open Game Texture Tools Project",
            "",
            "GTT Project (*.gtt)",
        )
        if chosen:
            self.load_project_file(Path(chosen))

    def load_project_file(self, path: Path) -> None:
        snapshots, meta = load_project(path)
        self.controller.load_snapshots(snapshots, clear_undo=True)
        self.sidebar.apply_project_settings(meta)
        self.sidebar.sync_from_controller()
        self.statusBar().showMessage(f"Loaded project: {path.name} ({len(snapshots)} map(s))")

    def open_tile_maps_dialog(self) -> None:
        slot = self.controller.slots.get(self.controller.selected_map)
        if slot is None or not slot.is_loaded or slot.source_image is None:
            for mt in (MapType.ALBEDO, MapType.NORMAL, MapType.HEIGHT, *MapType):
                cand = self.controller.slots.get(mt)
                if cand is not None and cand.is_loaded and cand.source_image is not None:
                    slot = cand
                    break
        if slot is None or not slot.is_loaded or slot.source_image is None:
            QMessageBox.warning(self, "No Maps", "Load at least one texture first.")
            return
        preview = self.controller.evaluated_preview(slot.map_type)
        assert preview is not None
        dlg = TileMapsDialog(preview, is_normal=(slot.map_type == MapType.NORMAL), parent=self)
        if dlg.exec() == dlg.DialogCode.Accepted:
            self.make_loaded_seamless(**dlg.result_params())

    def make_loaded_seamless(self, **params: Any) -> None:
        loaded = [(mt, s.source_image, s.normal_format) for mt, s in self.controller.slots.items() if s.is_loaded and s.source_image is not None]
        if not loaded:
            QMessageBox.warning(self, "No Maps", "Load at least one texture first.")
            return

        def _job() -> dict[MapType, tuple[np.ndarray, NormalFormat]]:
            return {mt: (make_seamless(src, is_normal=(mt == MapType.NORMAL), **params), fmt) for mt, src, fmt in loaded}

        self._run_background(
            "Making textures seamless...",
            _job,
            lambda res: (
                self.controller.commit_generated_maps(res, "Make Seamless", select_first=False, generated_flag=False),
                self.statusBar().showMessage(f"Made {len(res)} map(s) tile seamlessly."),
            ),
        )

    def regenerate_single_map(self, map_type: MapType, params: dict[str, Any]) -> None:
        is_live = bool(params.get("_live", False))
        albedo = self.controller.evaluated_source(MapType.ALBEDO)
        height = self.controller.evaluated_source(MapType.HEIGHT)
        normal = self.controller.evaluated_source(MapType.NORMAL)
        ao = self.controller.evaluated_source(MapType.AO)

        if map_type == MapType.HEIGHT and params.get("source") == "normal":
            if normal is None:
                if not is_live:
                    QMessageBox.warning(self, "Missing Source", "Load or generate a Normal map first.")
                return
        elif map_type == MapType.HEIGHT and albedo is None:
            if not is_live:
                QMessageBox.warning(self, "Missing Source", "Load an Albedo map first to generate Height.")
            return
        elif albedo is None and height is None and normal is None:
            if not is_live:
                QMessageBox.warning(self, "Missing Source", "Load an Albedo, Height, or Normal map first.")
            return

        if map_type in self._regen_in_flight:
            self._regen_queued[map_type] = dict(params)
            return

        self._regen_in_flight.add(map_type)
        seq = self._regen_seq.get(map_type, 0) + 1
        self._regen_seq[map_type] = seq

        norm_slot = self.controller.slots[MapType.NORMAL]
        target_fmt = (
            norm_slot.normal_format
            if norm_slot.is_loaded
            else self.sidebar.get_settings().preset.target_normal_format
        )

        def _job() -> dict[MapType, tuple[np.ndarray, NormalFormat]]:
            h_src = height
            if h_src is None and albedo is not None and map_type in (
                MapType.NORMAL,
                MapType.AO,
                MapType.EDGE,
                MapType.SCULPT_ALPHA,
            ):
                h_src = generate_height_from_albedo(albedo)
            elif h_src is None and normal is not None and map_type == MapType.SCULPT_ALPHA:
                h_src = generate_height_from_normal(normal, normal_format=target_fmt, seamless=True)

            if map_type == MapType.HEIGHT:
                if params.get("source") == "normal" and normal is not None:
                    arr = generate_height_from_normal(normal, normal_format=target_fmt, seamless=True)
                    return {MapType.HEIGHT: (arr, NormalFormat.DIRECTX)}
                assert albedo is not None
                arr = generate_height_from_albedo(
                    albedo,
                    delight=float(params.get("delight", 0.35)),
                    fine_weight=float(params.get("fine_weight", 0.20)),
                    mid_weight=float(params.get("mid_weight", 0.45)),
                    broad_weight=float(params.get("broad_weight", 0.35)),
                    smoothness=float(params.get("smoothness", 0.50)),
                )
                return {MapType.HEIGHT: (arr, NormalFormat.DIRECTX)}

            if map_type == MapType.NORMAL and h_src is not None:
                arr = generate_multiscale_normal(
                    h_src,
                    strength=float(params.get("strength", 2.5)),
                    normal_format=target_fmt,
                    seamless=True,
                    fine_weight=float(params.get("fine_weight", 0.70)),
                    medium_weight=float(params.get("medium_weight", 0.22)),
                    large_weight=float(params.get("large_weight", 0.08)),
                )
                return {MapType.NORMAL: (arr, target_fmt)}

            if map_type == MapType.SCULPT_ALPHA and h_src is not None:
                arr = generate_sculpt_alpha(
                    h_src,
                    falloff_shape=str(params.get("falloff_shape", "circle")),
                    falloff_radius=float(params.get("falloff_radius", 0.72)),
                    falloff_softness=float(params.get("falloff_softness", 0.45)),
                    flatness=float(params.get("flatness", 0.55)),
                    detail_contrast=float(params.get("detail_contrast", 1.25)),
                    mid_level=float(params.get("mid_level", 0.0)),
                )
                return {MapType.SCULPT_ALPHA: (arr, NormalFormat.DIRECTX)}

            if map_type == MapType.EDGE:
                n_src = normal
                if n_src is None and h_src is not None:
                    n_src = generate_multiscale_normal(h_src, strength=2.5, normal_format=target_fmt, seamless=True)
                if n_src is not None:
                    arr = generate_edge_from_normal(
                        n_src,
                        normal_format=target_fmt,
                        radius=float(params.get("radius", 2.0)),
                        contrast=float(params.get("contrast", 1.5)),
                    )
                    return {MapType.EDGE: (arr, NormalFormat.DIRECTX)}
                return {}

            if map_type == MapType.AO and h_src is not None:
                proxy_dim = min(min(h_src.shape[0], h_src.shape[1]), 512)
                radius_px = max(4, int(round(proxy_dim * 0.05 * float(params.get("radius_scale", 1.0)))))
                arr = generate_hbao_from_height(h_src, radius_px=radius_px)
                return {MapType.AO: (arr, NormalFormat.DIRECTX)}

            if map_type == MapType.ROUGHNESS:
                if albedo is not None:
                    arr = generate_roughness_from_pbr(
                        albedo,
                        height=h_src,
                        ao=ao,
                        sample_color=params.get("sample_color"),
                        sample_roughness=float(params.get("sample_roughness", 0.25)),
                        color_tolerance=float(params.get("color_tolerance", 0.25)),
                    )
                else:
                    assert h_src is not None
                    arr = generate_roughness_from_source(h_src)
                return {MapType.ROUGHNESS: (arr, NormalFormat.DIRECTX)}

            if map_type == MapType.METALLIC:
                if albedo is not None:
                    arr = generate_metallic_from_albedo(
                        albedo,
                        sample_color=params.get("sample_color"),
                        color_tolerance=float(params.get("color_tolerance", 0.25)),
                    )
                else:
                    assert h_src is not None
                    arr = np.zeros_like(h_src, dtype=np.float32)
                return {MapType.METALLIC: (arr, NormalFormat.DIRECTX)}

            if map_type == MapType.EMISSION:
                if albedo is not None:
                    arr = generate_emission_from_albedo(albedo)
                else:
                    assert h_src is not None
                    arr = np.zeros_like(h_src, dtype=np.float32)
                return {MapType.EMISSION: (arr, NormalFormat.DIRECTX)}

            if map_type == MapType.OPACITY:
                if albedo is not None:
                    arr = generate_opacity_from_albedo(albedo)
                else:
                    assert h_src is not None
                    arr = np.ones_like(h_src, dtype=np.float32)
                return {MapType.OPACITY: (arr, NormalFormat.DIRECTX)}
            return {}

        def _done(created: dict[MapType, tuple[np.ndarray, NormalFormat]]) -> None:
            self._regen_in_flight.discard(map_type)
            if created and self._regen_seq.get(map_type) == seq:
                self.controller.commit_generated_maps(
                    created,
                    f"Regenerate {map_type.label}",
                    select_first=False,
                    preserve_adjustments=is_live,
                    merge_key=f"live_regen:{map_type.value}" if is_live else None,
                )
                self.statusBar().showMessage(f"Regenerated {map_type.label} map.")
            queued = self._regen_queued.pop(map_type, None)
            if queued is not None and self._regen_seq.get(map_type) == seq:
                self.regenerate_single_map(map_type, queued)

        def _err(err: str) -> None:
            self._regen_in_flight.discard(map_type)
            queued = self._regen_queued.pop(map_type, None)
            if queued is not None and self._regen_seq.get(map_type) == seq:
                self.regenerate_single_map(map_type, queued)
            elif not is_live:
                QMessageBox.critical(self, "Error", err)

        self._run_background(f"Regenerating {map_type.label}...", _job, _done, on_error=_err)

    # --- Tools Dialogs ---

    def open_unpack_dialog(self) -> None:
        dlg = UnpackDialog(self)
        if dlg.exec() == dlg.DialogCode.Accepted:
            path, layout = dlg.result_values()
            self.unpack_texture_file(path, layout)

    def unpack_texture_file(self, path: Path, layout: str) -> None:
        img = load_image(path)
        extracted = unpack_packed_texture(img, layout)
        created = {mt: (arr, NormalFormat.DIRECTX) for mt, arr in extracted.items()}
        self.controller.commit_generated_maps(created, f"Unpack {layout}", select_first=True)
        self.statusBar().showMessage(f"Unpacked {len(created)} channel(s) from {path.name}.")

    def open_batch_dialog(self) -> None:
        dlg = BatchPackDialog(self.sidebar.get_settings(), self)
        dlg.exec()

    def open_online_library(self) -> None:
        if self._online_dlg is None:
            self._online_dlg = OnlineTextureDialog(self)
            self._online_dlg.assetDownloaded.connect(self._on_online_asset_downloaded)
        self._online_dlg.show()
        self._online_dlg.raise_()
        self._online_dlg.activateWindow()

    def _on_online_asset_downloaded(
        self,
        slot_map: dict[Any, tuple[Path, NormalFormat]],
        material_name: str,
        is_pbr_set: bool,
    ) -> None:
        if not slot_map:
            return
        normalized = {MapType(mt): val for mt, val in slot_map.items()}
        self.controller.load_mapped_files(
            normalized,
            description=f"Import {material_name}",
            clear_existing=True,
        )
        self.sidebar.set_material_name(material_name)
        loaded_labels = ", ".join(mt.label for mt in normalized)
        self.statusBar().showMessage(
            f"Loaded {material_name} ({loaded_labels}) — filling remaining PBR maps..."
        )
        self.auto_generate_missing_maps(silent=True)

    # --- Export ---

    def pack_and_export(self) -> None:
        if not any(s.is_loaded for s in self.controller.slots.values()):
            QMessageBox.warning(self, "No Textures", "Load or drop a texture first.")
            return

        settings = self.sidebar.get_settings()

        def _done(paths: list[Path]) -> None:
            names = "\n".join(f"• {p.name}" for p in paths)
            self.statusBar().showMessage(f"Exported {len(paths)} file(s) to {settings.output_dir}")
            res = QMessageBox.information(
                self,
                "Export Complete",
                f"Exported {len(paths)} texture(s) to:\n{settings.output_dir}\n\n{names}",
                QMessageBox.StandardButton.Open | QMessageBox.StandardButton.Ok,
            )
            if res == QMessageBox.StandardButton.Open:
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(settings.output_dir.resolve())))

        self._run_background("Packing & exporting...", export_packed_textures, _done, self.controller.slots, settings)

    # --- Drag & Drop ---

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile():
                    p = Path(url.toLocalFile())
                    if p.is_dir() or p.suffix.lower() in SUPPORTED_EXTENSIONS:
                        event.acceptProposedAction()
                        return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        paths = [Path(u.toLocalFile()) for u in event.mimeData().urls() if u.isLocalFile()]
        if paths:
            self.load_files(paths)
            event.acceptProposedAction()
        else:
            event.ignore()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        apply_dark_titlebar(self)

    def closeEvent(self, event) -> None:
        self.viewport3d.cleanup()
        QThreadPool.globalInstance().waitForDone(2000)
        super().closeEvent(event)
