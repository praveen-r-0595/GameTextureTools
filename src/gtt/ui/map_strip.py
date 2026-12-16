"""Slim vertical PBR map strip with direct drag-and-drop and click-to-browse/inspect."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QAction, QColor, QDragEnterEvent, QDropEvent, QMouseEvent, QPainter, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from gtt.core.io import SUPPORTED_EXTENSIONS
from gtt.core.models import MapType, SlotState
from gtt.ui.theme import numpy_to_qpixmap


class MapStripRow(QFrame):
    """Compact 48px horizontal PBR slot row."""

    selected = Signal(MapType)
    doubleClicked = Signal(MapType)
    browseRequested = Signal(MapType)
    clearRequested = Signal(MapType)
    saveRequested = Signal(MapType)
    copyRequested = Signal(MapType)
    pasteRequested = Signal(MapType)
    regenRequested = Signal(MapType)
    fileDropped = Signal(MapType, Path)

    def __init__(self, map_type: MapType, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.map_type = map_type
        self._is_loaded = False
        self.setObjectName("StripRow")
        self.setProperty("selected", "false")
        self.setAcceptDrops(True)
        self.setFixedHeight(48)

        self._default_pixmap = self._load_default_pixmap()

        row = QHBoxLayout(self)
        row.setContentsMargins(6, 5, 6, 5)
        row.setSpacing(8)

        self._thumb = QLabel()
        self._thumb.setObjectName("ThumbLabel")
        self._thumb.setFixedSize(36, 36)
        self._thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._thumb.setPixmap(self._default_pixmap)
        row.addWidget(self._thumb)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(1)
        self._title = QLabel(map_type.label)
        self._title.setObjectName("RowTitle")
        self._meta = QLabel("Drop or click")
        self._meta.setObjectName("MutedText")
        text_col.addWidget(self._title)
        text_col.addWidget(self._meta)
        row.addLayout(text_col, stretch=1)

        self._clear_btn = QPushButton("✕")
        self._clear_btn.setObjectName("IconButton")
        self._clear_btn.setFixedSize(22, 22)
        self._clear_btn.setToolTip(f"Clear {map_type.label}")
        self._clear_btn.setVisible(False)
        self._clear_btn.clicked.connect(lambda: self.clearRequested.emit(self.map_type))
        row.addWidget(self._clear_btn)

    def _load_default_pixmap(self) -> QPixmap:
        pm = QPixmap(34, 34)
        c1, c2 = QColor("#202020"), QColor("#2C2C2C")
        pm.fill(c1)
        painter = QPainter(pm)
        cell = 6
        for y in range(0, 34, cell):
            for x in range(0, 34, cell):
                if ((x // cell) + (y // cell)) % 2:
                    painter.fillRect(x, y, cell, cell, c2)
        painter.end()
        return pm

    def set_selected(self, selected: bool) -> None:
        self.setProperty("selected", "true" if selected else "false")
        self.style().unpolish(self)
        self.style().polish(self)

    def update_state(self, state: SlotState, thumb_arr: Optional[np.ndarray]) -> None:
        self._is_loaded = state.is_loaded
        if not state.is_loaded:
            self._meta.setText("Drop or click")
            self._thumb.setPixmap(self._default_pixmap)
            self._clear_btn.setVisible(False)
            return

        res = state.resolution
        res_txt = f"{res[0]}×{res[1]}" if res else ""
        tag = "Auto" if state.generated else "Loaded"
        if not state.adjustments.is_default():
            tag = "Edited"
        self._meta.setText(f"{res_txt} • {tag}" if res_txt else tag)
        self._clear_btn.setVisible(True)

        arr = thumb_arr if thumb_arr is not None else state.preview_image
        if arr is not None:
            pm = numpy_to_qpixmap(arr)
            self._thumb.setPixmap(
                pm.scaled(34, 34, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            )

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.selected.emit(self.map_type)
            if not self._is_loaded:
                self.browseRequested.emit(self.map_type)
        elif event.button() == Qt.MouseButton.RightButton:
            self.selected.emit(self.map_type)
            menu = QMenu(self)
            act_open = QAction("Open Image...", menu)
            act_open.triggered.connect(lambda: self.browseRequested.emit(self.map_type))
            menu.addAction(act_open)

            act_save = QAction(f"Save {self.map_type.label} Map...", menu)
            act_save.setEnabled(self._is_loaded)
            act_save.triggered.connect(lambda: self.saveRequested.emit(self.map_type))
            menu.addAction(act_save)

            menu.addSeparator()
            act_copy = QAction("Copy to Clipboard", menu)
            act_copy.setEnabled(self._is_loaded)
            act_copy.triggered.connect(lambda: self.copyRequested.emit(self.map_type))
            act_paste = QAction("Paste from Clipboard", menu)
            act_paste.triggered.connect(lambda: self.pasteRequested.emit(self.map_type))
            menu.addAction(act_copy)
            menu.addAction(act_paste)

            menu.addSeparator()
            if self.map_type != MapType.ALBEDO:
                act_regen = QAction(f"Re-generate {self.map_type.label}", menu)
                act_regen.triggered.connect(lambda: self.regenRequested.emit(self.map_type))
                menu.addAction(act_regen)

            act_clear = QAction(f"Clear {self.map_type.label}", menu)
            act_clear.setEnabled(self._is_loaded)
            act_clear.triggered.connect(lambda: self.clearRequested.emit(self.map_type))
            menu.addAction(act_clear)

            menu.exec(event.globalPosition().toPoint())
            return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._is_loaded:
            self.doubleClicked.emit(self.map_type)
        super().mouseDoubleClickEvent(event)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() in SUPPORTED_EXTENSIONS:
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            if url.isLocalFile():
                p = Path(url.toLocalFile())
                if p.suffix.lower() in SUPPORTED_EXTENSIONS:
                    self.fileDropped.emit(self.map_type, p)
                    event.acceptProposedAction()
                    return
        event.ignore()


class MapStrip(QFrame):
    """Slim 212px vertical strip of 8 PBR texture slots + Fill Missing action."""

    slotSelected = Signal(MapType)
    slotDoubleClicked = Signal(MapType)
    browseRequested = Signal(MapType)
    clearRequested = Signal(MapType)
    saveSlotRequested = Signal(MapType)
    copySlotRequested = Signal(MapType)
    pasteSlotRequested = Signal(MapType)
    regenSlotRequested = Signal(MapType)
    fileDropped = Signal(MapType, Path)
    fillMissingRequested = Signal()
    rebuildAllRequested = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("LeftStrip")
        self.setFixedWidth(214)

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 10, 8, 10)
        root.setSpacing(6)

        hdr = QLabel("MAPS")
        hdr.setObjectName("SectionTitle")
        root.addWidget(hdr)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        host = QWidget()
        col = QVBoxLayout(host)
        col.setContentsMargins(0, 0, 2, 0)
        col.setSpacing(5)

        self.rows: dict[MapType, MapStripRow] = {}
        ordered = (
            MapType.ALBEDO,
            MapType.NORMAL,
            MapType.ROUGHNESS,
            MapType.METALLIC,
            MapType.AO,
            MapType.HEIGHT,
            MapType.SCULPT_ALPHA,
            MapType.EDGE,
            MapType.EMISSION,
            MapType.OPACITY,
        )
        for mt in ordered:
            row = MapStripRow(mt)
            row.selected.connect(self.slotSelected.emit)
            row.doubleClicked.connect(self.slotDoubleClicked.emit)
            row.browseRequested.connect(self.browseRequested.emit)
            row.clearRequested.connect(self.clearRequested.emit)
            row.saveRequested.connect(self.saveSlotRequested.emit)
            row.copyRequested.connect(self.copySlotRequested.emit)
            row.pasteRequested.connect(self.pasteSlotRequested.emit)
            row.regenRequested.connect(self.regenSlotRequested.emit)
            row.fileDropped.connect(self.fileDropped.emit)
            self.rows[mt] = row
            col.addWidget(row)

        col.addStretch(1)
        scroll.setWidget(host)
        root.addWidget(scroll, stretch=1)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(5)
        self.fill_btn = QPushButton("Fill Missing")
        self.fill_btn.setToolTip("Generate missing PBR maps from Albedo/Height")
        self.fill_btn.clicked.connect(self.fillMissingRequested.emit)
        self.rebuild_btn = QPushButton("Rebuild All")
        self.rebuild_btn.setToolTip("Regenerate ALL derived PBR maps from current Albedo")
        self.rebuild_btn.clicked.connect(self.rebuildAllRequested.emit)
        btn_row.addWidget(self.fill_btn)
        btn_row.addWidget(self.rebuild_btn)
        root.addLayout(btn_row)

    def set_selected(self, active: MapType) -> None:
        for mt, row in self.rows.items():
            row.set_selected(mt == active)

    def update_row(self, state: SlotState, thumb: Optional[np.ndarray]) -> None:
        self.rows[state.map_type].update_state(state, thumb)
