"""Minimal 2D texture inspection viewport with channel isolation and 2x2 tiling."""

from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QMouseEvent, QPainter, QPixmap, QWheelEvent
from PySide6.QtWidgets import (
    QButtonGroup,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from gtt.ui.theme import numpy_to_qpixmap


class _InteractiveCanvas(QGraphicsView):
    pixelHovered = Signal(int, int)
    pixelClicked = Signal(int, int)
    hoverLeft = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._pixmap_item = QGraphicsPixmapItem()
        self._scene.addItem(self._pixmap_item)

        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setMouseTracking(True)
        self.setStyleSheet("QGraphicsView { background-color: #121212; border: none; }")
        self._zoom_factor = 1.0
        self._has_image = False
        self._pick_mode = False
        self._rmb_drag_pos: Optional[QPoint] = None
        self.setToolTip("Drag / Right-Drag: Pan • Wheel: Zoom • F: Fit & Center")

    def reset_view(self) -> None:
        self._canvas.fit_to_view()

    def set_pick_mode(self, enabled: bool) -> None:
        self._pick_mode = enabled
        if enabled:
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def set_pixmap(self, pixmap: Optional[QPixmap], reset_fit: bool = False) -> None:
        if pixmap is None or pixmap.isNull():
            self._pixmap_item.setPixmap(QPixmap())
            self._scene.setSceneRect(0, 0, 1, 1)
            self._has_image = False
            return
        prev_empty = not self._has_image
        self._pixmap_item.setPixmap(pixmap)
        w, h = pixmap.width(), pixmap.height()
        self._scene.setSceneRect(-w, -h, 3 * w, 3 * h)
        self._has_image = True
        if reset_fit or prev_empty:
            self.fit_to_view()

    def fit_to_view(self) -> None:
        if not self._has_image:
            return
        self.resetTransform()
        self.fitInView(self._pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)
        self.centerOn(self._pixmap_item)
        self._zoom_factor = self.transform().m11()

    def reset_zoom_100(self) -> None:
        if not self._has_image:
            return
        self.resetTransform()
        self.centerOn(self._pixmap_item)
        self._zoom_factor = 1.0

    def wheelEvent(self, event: QWheelEvent) -> None:
        if not self._has_image:
            return
        factor = 1.15 if event.angleDelta().y() > 0 else 1.0 / 1.15
        next_zoom = self._zoom_factor * factor
        if 0.05 <= next_zoom <= 24.0:
            self.scale(factor, factor)
            self._zoom_factor = next_zoom

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._rmb_drag_pos is not None and (
            event.buttons() & (Qt.MouseButton.RightButton | Qt.MouseButton.MiddleButton)
        ):
            cur = event.position().toPoint()
            delta = cur - self._rmb_drag_pos
            self._rmb_drag_pos = cur
            hbar = self.horizontalScrollBar()
            vbar = self.verticalScrollBar()
            hbar.setValue(hbar.value() - delta.x())
            vbar.setValue(vbar.value() - delta.y())
            event.accept()
            return
        if self._has_image:
            scene_pos = self.mapToScene(event.position().toPoint())
            x, y = int(scene_pos.x()), int(scene_pos.y())
            rect = self._pixmap_item.boundingRect()
            if 0 <= x < int(rect.width()) and 0 <= y < int(rect.height()):
                self.pixelHovered.emit(x, y)
            else:
                self.hoverLeft.emit()
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self._rmb_drag_pos = event.position().toPoint()
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        if self._pick_mode and event.button() == Qt.MouseButton.LeftButton and self._has_image:
            scene_pos = self.mapToScene(event.position().toPoint())
            x, y = int(scene_pos.x()), int(scene_pos.y())
            rect = self._pixmap_item.boundingRect()
            if 0 <= x < int(rect.width()) and 0 <= y < int(rect.height()):
                self.pixelClicked.emit(x, y)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._rmb_drag_pos is not None and event.button() in (
            Qt.MouseButton.RightButton,
            Qt.MouseButton.MiddleButton,
        ):
            self._rmb_drag_pos = None
            if self._pick_mode:
                self.viewport().setCursor(Qt.CursorShape.CrossCursor)
            else:
                self.viewport().unsetCursor()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event) -> None:
        self.hoverLeft.emit()
        super().leaveEvent(event)


class TextureViewport2D(QWidget):
    """Minimal 2D viewport with RGB/R/G/B/A isolation, 2x2 tiling, and eyedropper pick."""

    colorPicked = Signal(tuple)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._current_array: Optional[np.ndarray] = None
        self._compare_array: Optional[np.ndarray] = None
        self._current_title: str = "No Texture"
        self._channel_mode: str = "RGB"
        self._tile_2x2: bool = False
        self._pick_mode: bool = False
        self._compare_enabled: bool = False
        self._compare_split: float = 0.5

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        bar = QWidget()
        bar_l = QHBoxLayout(bar)
        bar_l.setContentsMargins(8, 6, 8, 4)
        bar_l.setSpacing(5)

        self._title_info = QLabel("No Texture")
        self._title_info.setObjectName("MutedText")
        bar_l.addWidget(self._title_info)
        bar_l.addStretch(1)

        self._chan_group = QButtonGroup(self)
        for ch in ("RGB", "R", "G", "B", "A"):
            btn = QPushButton(ch)
            btn.setObjectName("ChipButton")
            btn.setCheckable(True)
            btn.setChecked(ch == "RGB")
            btn.clicked.connect(lambda checked, c=ch: self._set_channel_mode(c))
            self._chan_group.addButton(btn)
            bar_l.addWidget(btn)

        self.tile_btn = QPushButton("2×2 Tile")
        self.tile_btn.setObjectName("ChipButton")
        self.tile_btn.setCheckable(True)
        self.tile_btn.toggled.connect(self._set_tile_mode)
        bar_l.addWidget(self.tile_btn)

        self.compare_btn = QPushButton("Compare")
        self.compare_btn.setObjectName("ChipButton")
        self.compare_btn.setCheckable(True)
        self.compare_btn.setToolTip("Split view: Original source (left) vs Edited (right)")
        self.compare_btn.toggled.connect(self._set_compare_mode)
        bar_l.addWidget(self.compare_btn)

        self.compare_slider = QSlider(Qt.Orientation.Horizontal)
        self.compare_slider.setRange(5, 95)
        self.compare_slider.setValue(50)
        self.compare_slider.setFixedWidth(84)
        self.compare_slider.setVisible(False)
        self.compare_slider.valueChanged.connect(self._on_compare_split)
        bar_l.addWidget(self.compare_slider)

        fit_btn = QPushButton("Fit")
        fit_btn.setObjectName("ChipButton")
        fit_btn.setToolTip("Fit & center view (F)")
        fit_btn.clicked.connect(lambda: self.reset_view())
        bar_l.addWidget(fit_btn)

        one_btn = QPushButton("100%")
        one_btn.setObjectName("ChipButton")
        one_btn.clicked.connect(lambda: self._canvas.reset_zoom_100())
        bar_l.addWidget(one_btn)
        root.addWidget(bar)

        self._canvas = _InteractiveCanvas(self)
        self._canvas.pixelHovered.connect(self._on_pixel_hover)
        self._canvas.pixelClicked.connect(self._on_pixel_clicked)
        self._canvas.hoverLeft.connect(self._on_hover_left)
        root.addWidget(self._canvas, stretch=1)

        self._pixel_info = QLabel("")
        self._pixel_info.setObjectName("MutedText")
        self._pixel_info.setContentsMargins(8, 2, 8, 4)
        self._pixel_info.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        root.addWidget(self._pixel_info)

    def reset_view(self) -> None:
        self._canvas.fit_to_view()

    def set_pick_mode(self, enabled: bool) -> None:
        self._pick_mode = enabled
        self._canvas.set_pick_mode(enabled)
        if enabled:
            self._title_info.setText(f"{self._current_title}  •  Click image to sample color")
        else:
            self._title_info.setText(self._current_title)

    def _on_pixel_clicked(self, x: int, y: int) -> None:
        if self._current_array is None or not self._pick_mode:
            return
        h, w = self._current_array.shape[:2]
        px, py = x % w, y % h
        pixel = self._current_array[py, px]
        r = float(np.clip(pixel[0], 0.0, 1.0))
        g = float(np.clip(pixel[1], 0.0, 1.0)) if len(pixel) > 1 else r
        b = float(np.clip(pixel[2], 0.0, 1.0)) if len(pixel) > 2 else r
        self.set_pick_mode(False)
        self.colorPicked.emit((r, g, b))

    def _set_channel_mode(self, mode: str) -> None:
        self._channel_mode = mode
        self._refresh_pixmap(reset_fit=False)

    def _set_tile_mode(self, checked: bool) -> None:
        self._tile_2x2 = checked
        self._refresh_pixmap(reset_fit=True)

    def _set_compare_mode(self, checked: bool) -> None:
        self._compare_enabled = checked
        self.compare_slider.setVisible(checked)
        self._refresh_pixmap(reset_fit=False)

    def _on_compare_split(self, val: int) -> None:
        self._compare_split = max(0.05, min(0.95, float(val) / 100.0))
        if self._compare_enabled:
            self._refresh_pixmap(reset_fit=False)

    def display_image(
        self,
        arr: Optional[np.ndarray],
        title: str,
        reset_fit: bool = False,
        raw_arr: Optional[np.ndarray] = None,
    ) -> None:
        self._current_array = arr
        self._compare_array = raw_arr
        self._current_title = title
        self._title_info.setText(title)
        self._refresh_pixmap(reset_fit=reset_fit)

    def _refresh_pixmap(self, reset_fit: bool) -> None:
        if self._current_array is None:
            self._canvas.set_pixmap(None)
            self._pixel_info.setText("")
            return
        display_arr = self._current_array
        if (
            self._compare_enabled
            and self._compare_array is not None
            and self._compare_array.shape[:2] == self._current_array.shape[:2]
        ):
            left = self._compare_array[:, :, :3]
            right = self._current_array[:, :, :3]
            comp = right.copy()
            h, w = comp.shape[:2]
            sx = max(1, min(w - 1, int(round(w * self._compare_split))))
            comp[:, :sx, :] = left[:, :sx, :]
            x0, x1 = max(0, sx - 1), min(w, sx + 1)
            comp[:, x0:x1, :] = (0.23, 0.51, 0.96)
            display_arr = comp
        pm = numpy_to_qpixmap(display_arr, self._channel_mode, self._tile_2x2)
        self._canvas.set_pixmap(pm, reset_fit=reset_fit)

    def _on_pixel_hover(self, x: int, y: int) -> None:
        if self._current_array is None:
            return
        h, w = self._current_array.shape[:2]
        px, py = x % w, y % h
        pixel = self._current_array[py, px]
        r = int(round(float(pixel[0]) * 255))
        g = int(round(float(pixel[1]) * 255)) if len(pixel) > 1 else r
        b = int(round(float(pixel[2]) * 255)) if len(pixel) > 2 else r
        if len(pixel) == 4:
            a = int(round(float(pixel[3]) * 255))
            self._pixel_info.setText(f"({px}, {py})  RGBA({r}, {g}, {b}, {a})")
        else:
            self._pixel_info.setText(f"({px}, {py})  RGB({r}, {g}, {b})")

    def _on_hover_left(self) -> None:
        self._pixel_info.setText("")
