"""Minimalist dark studio theme, SVG icon rendering, Windows DWM title bar, and NumPy-to-QPixmap helpers."""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path
from typing import Optional

import numpy as np
from PySide6.QtCore import QEvent, QObject, QSize, Qt
from PySide6.QtGui import QColor, QGuiApplication, QIcon, QImage, QPainter, QPalette, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication, QWidget

_ICONS_DIR = Path(__file__).resolve().parent / "icons"
APP_ICON_PATH = _ICONS_DIR / "app_icon.svg"

_DOWN_ICON = (_ICONS_DIR / "chevron_down.svg").as_posix()
_UP_ICON = (_ICONS_DIR / "chevron_up.svg").as_posix()
_CHECK_ICON = (_ICONS_DIR / "check.svg").as_posix()

_CACHED_APP_ICON: Optional[QIcon] = None


def _hex_to_colorref(hex_color: str) -> int:
    s = hex_color.lstrip("#")
    r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    return (b << 16) | (g << 8) | r


def set_windows_app_id(app_id: str = "GameTextureTools.Studio.3") -> None:
    """Assign an explicit AppUserModelID so Windows taskbar uses the app icon."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(app_id)
    except Exception:
        pass


def get_app_icon() -> QIcon:
    """Render the minimalist monochrome SVG app icon across taskbar/titlebar sizes."""
    global _CACHED_APP_ICON
    if _CACHED_APP_ICON is not None and not _CACHED_APP_ICON.isNull():
        return _CACHED_APP_ICON
    icon = QIcon()
    if APP_ICON_PATH.exists():
        renderer = QSvgRenderer(str(APP_ICON_PATH))
        if renderer.isValid():
            for size in (16, 24, 32, 48, 64, 128, 256):
                pm = QPixmap(QSize(size, size))
                pm.fill(Qt.GlobalColor.transparent)
                painter = QPainter(pm)
                renderer.render(painter)
                painter.end()
                icon.addPixmap(pm)
        if icon.isNull():
            icon = QIcon(str(APP_ICON_PATH))
    _CACHED_APP_ICON = icon
    return icon


def apply_dark_titlebar(
    widget: QWidget,
    caption_hex: str = "#1A1A1A",
    text_hex: str = "#E5E5E5",
    border_hex: str = "#2B2B2B",
) -> None:
    """Apply dark-grey Windows 10/11 DWM title bar styling to a top-level widget."""
    if sys.platform != "win32" or QGuiApplication.platformName() != "windows":
        return
    try:
        hwnd = int(widget.winId())
        if not hwnd:
            return
        dwmapi = ctypes.windll.dwmapi
        dark_val = ctypes.c_int(1)
        for attr in (20, 19):  # DWMWA_USE_IMMERSIVE_DARK_MODE (+ older Windows 10 build)
            dwmapi.DwmSetWindowAttribute(
                ctypes.c_void_p(hwnd), ctypes.c_uint(attr), ctypes.byref(dark_val), ctypes.sizeof(dark_val)
            )
        for attr, hex_val in ((34, border_hex), (35, caption_hex), (36, text_hex)):
            colorref = ctypes.c_uint(_hex_to_colorref(hex_val))
            dwmapi.DwmSetWindowAttribute(
                ctypes.c_void_p(hwnd), ctypes.c_uint(attr), ctypes.byref(colorref), ctypes.sizeof(colorref)
            )
    except Exception:
        pass


class _DarkTitlebarFilter(QObject):
    """Automatically style top-level windows and dialogs with dark-grey title bars."""

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if event.type() in (QEvent.Type.Show, QEvent.Type.WinIdChange):
            if isinstance(obj, QWidget) and obj.isWindow():
                apply_dark_titlebar(obj)
        return super().eventFilter(obj, event)


def _make_checkerboard(height: int, width: int, cell: int = 16) -> np.ndarray:
    yy, xx = np.indices((height, width))
    pattern = ((yy // cell) + (xx // cell)) % 2
    board = np.where(pattern[:, :, None] == 0, 0.20, 0.28).astype(np.float32)
    return np.repeat(board, 3, axis=2)


def numpy_to_qpixmap(
    img: np.ndarray,
    channel_mode: str = "RGB",
    tile_2x2: bool = False,
) -> QPixmap:
    """Convert a float32 [0, 1] RGB/RGBA NumPy array into a safe QPixmap."""
    arr = np.tile(img, (2, 2, 1)) if tile_2x2 else img
    h, w, c = arr.shape
    mode = channel_mode.upper()

    if mode == "R":
        rgb = np.repeat(arr[:, :, 0:1], 3, axis=2)
    elif mode == "G":
        ch = arr[:, :, 1:2] if c > 1 else arr[:, :, 0:1]
        rgb = np.repeat(ch, 3, axis=2)
    elif mode == "B":
        ch = arr[:, :, 2:3] if c > 2 else arr[:, :, 0:1]
        rgb = np.repeat(ch, 3, axis=2)
    elif mode == "A":
        alpha = arr[:, :, 3:4] if c == 4 else np.ones((h, w, 1), dtype=np.float32)
        rgb = np.repeat(alpha, 3, axis=2)
    else:
        if c == 4:
            alpha = arr[:, :, 3:4]
            if float(alpha.min()) < 0.999:
                bg = _make_checkerboard(h, w)
                rgb = arr[:, :, :3] * alpha + bg * (1.0 - alpha)
            else:
                rgb = arr[:, :, :3]
        else:
            rgb = arr[:, :, :3]

    rgb_u8 = np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    alpha_u8 = np.full((h, w, 1), 255, dtype=np.uint8)
    rgba_u8 = np.ascontiguousarray(np.concatenate([rgb_u8, alpha_u8], axis=2))

    qimg = QImage(rgba_u8.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
    return QPixmap.fromImage(qimg)


DARK_STYLESHEET = """
QWidget {
    background-color: #121212;
    color: #E5E5E5;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 12px;
}

QFrame#HeaderBar {
    background-color: #1A1A1A;
    border-bottom: 1px solid #2E2E2E;
}

QFrame#SidePanel {
    background-color: #1A1A1A;
    border-left: 1px solid #2E2E2E;
}

QFrame#LeftStrip {
    background-color: #1A1A1A;
    border-right: 1px solid #2E2E2E;
}

QFrame#StripRow {
    background-color: #212121;
    border: 1px solid #2E2E2E;
    border-radius: 6px;
}

QFrame#StripRow:hover {
    background-color: #2B2B2B;
    border-color: #464646;
}

QFrame#StripRow[selected="true"] {
    background-color: #2A2A2A;
    border: 1px solid #6E6E6E;
    border-left: 3px solid #D4D4D4;
}

QLabel#ThumbLabel {
    background-color: #101010;
    border: 1px solid #2E2E2E;
    border-radius: 4px;
}

QLabel#RowTitle {
    font-size: 12px;
    font-weight: 600;
    color: #F2F2F2;
    background: transparent;
}

QLabel#SectionTitle {
    font-size: 11px;
    font-weight: 700;
    color: #9E9E9E;
    letter-spacing: 0.6px;
    background: transparent;
}

QLabel#MutedText {
    color: #8A8A8A;
    font-size: 11px;
    background: transparent;
}

QFrame#Divider {
    background-color: #2E2E2E;
    max-height: 1px;
}

QFrame#HeaderBar QPushButton,
QFrame#HeaderBar QToolButton,
QFrame#HeaderBar QComboBox {
    min-height: 26px;
    max-height: 26px;
    padding: 0px 10px;
    font-size: 12px;
}

QFrame#HeaderBar QComboBox {
    padding: 0px 26px 0px 10px;
}

QFrame#HeaderBar QToolButton[popupMode="2"] {
    padding-right: 22px;
}

QFrame#HeaderBar QToolButton[popupMode="1"] {
    padding-right: 24px;
}

QPushButton, QToolButton {
    background-color: #262626;
    border: 1px solid #383838;
    border-radius: 6px;
    padding: 5px 10px;
    color: #E5E5E5;
    font-weight: 500;
}

QToolButton::menu-indicator {
    image: url("__DOWN_ICON__");
    subcontrol-origin: padding;
    subcontrol-position: right center;
    right: 7px;
    width: 10px;
    height: 10px;
}

QToolButton::menu-button {
    border: none;
    border-left: 1px solid #383838;
    width: 18px;
    border-top-right-radius: 6px;
    border-bottom-right-radius: 6px;
    background: transparent;
}

QToolButton::menu-button:hover {
    background-color: #383838;
}

QToolButton::menu-arrow {
    image: url("__DOWN_ICON__");
    width: 10px;
    height: 10px;
}

QPushButton:hover, QToolButton:hover {
    background-color: #313131;
    border-color: #4E4E4E;
}

QPushButton:pressed, QToolButton:pressed {
    background-color: #1D1D1D;
}

QPushButton:disabled, QToolButton:disabled {
    color: #666666;
    background-color: #1B1B1B;
    border-color: #282828;
}

QPushButton#PrimaryButton {
    background-color: #3E3E3E;
    border-color: #666666;
    color: #FFFFFF;
    font-weight: 600;
    padding: 8px 14px;
}

QPushButton#PrimaryButton:hover {
    background-color: #4C4C4C;
}

QPushButton#PrimaryButton:pressed {
    background-color: #323232;
}

QPushButton#ChipButton {
    padding: 4px 9px;
    font-size: 11px;
    border-radius: 5px;
}

QPushButton#ChipButton:checked {
    background-color: #4A4A4A;
    border-color: #707070;
    color: #FFFFFF;
}

QPushButton#IconButton {
    padding: 2px 5px;
    font-size: 11px;
    border-radius: 4px;
    background: transparent;
    border: none;
    color: #8A8A8A;
}

QPushButton#IconButton:hover {
    background-color: #303030;
    color: #F2F2F2;
}

QLineEdit, QComboBox, QDoubleSpinBox, QTextEdit, QTableWidget {
    background-color: #262626;
    border: 1px solid #383838;
    border-radius: 6px;
    padding: 4px 8px;
    color: #F2F2F2;
}

QComboBox {
    padding: 4px 20px 4px 7px;
    min-height: 18px;
}

QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 18px;
    border: none;
    background: transparent;
    border-top-right-radius: 6px;
    border-bottom-right-radius: 6px;
}

QComboBox::down-arrow {
    image: url("__DOWN_ICON__");
    width: 11px;
    height: 11px;
}

QDoubleSpinBox {
    padding-right: 18px;
}

QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {
    border: none;
    background: transparent;
    width: 16px;
}

QDoubleSpinBox::up-button:hover, QDoubleSpinBox::down-button:hover {
    background-color: #383838;
}

QDoubleSpinBox::up-arrow {
    image: url("__UP_ICON__");
    width: 9px;
    height: 9px;
}

QDoubleSpinBox::down-arrow {
    image: url("__DOWN_ICON__");
    width: 9px;
    height: 9px;
}

QLineEdit:focus, QComboBox:focus, QDoubleSpinBox:focus {
    border-color: #7A7A7A;
}

QComboBox QAbstractItemView {
    background-color: #1A1A1A;
    border: 1px solid #383838;
    border-radius: 6px;
    padding: 4px;
    outline: 0;
    selection-background-color: #3A3A3A;
    selection-color: #FFFFFF;
}

QHeaderView::section {
    background-color: #212121;
    color: #9E9E9E;
    border: none;
    border-bottom: 1px solid #2E2E2E;
    padding: 5px 8px;
    font-weight: 600;
}

QDialog {
    background-color: #121212;
}

QMenu {
    background-color: #1A1A1A;
    border: 1px solid #383838;
    padding: 4px;
}

QMenu::item {
    padding: 6px 14px;
    border-radius: 4px;
}

QMenu::item:selected {
    background-color: #3A3A3A;
    color: #FFFFFF;
}

QSlider {
    background: transparent;
}

QSlider::groove:horizontal {
    height: 4px;
    background: #333333;
    border-radius: 2px;
}

QSlider::handle:horizontal {
    background: #D4D4D4;
    width: 13px;
    height: 13px;
    margin: -5px 0;
    border-radius: 7px;
}

QSlider::handle:horizontal:hover {
    background: #F0F0F0;
}

QSlider::sub-page:horizontal {
    background: #8A8A8A;
    border-radius: 2px;
}

QCheckBox {
    spacing: 6px;
    background: transparent;
}

QCheckBox::indicator {
    width: 14px;
    height: 14px;
    border-radius: 4px;
    border: 1px solid #525252;
    background-color: #262626;
}

QCheckBox::indicator:checked {
    background-color: #5A5A5A;
    border-color: #8A8A8A;
    image: url("__CHECK_ICON__");
}

QScrollArea {
    border: none;
    background: transparent;
}

QScrollBar:vertical {
    background: transparent;
    width: 8px;
}

QScrollBar::handle:vertical {
    background: #3A3A3A;
    border-radius: 4px;
    min-height: 24px;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}

QStatusBar {
    background-color: #1A1A1A;
    border-top: 1px solid #2E2E2E;
    color: #8A8A8A;
    font-size: 11px;
    max-height: 24px;
}

QProgressBar {
    background-color: #262626;
    border: 1px solid #383838;
    border-radius: 4px;
    text-align: center;
    max-height: 12px;
}

QProgressBar::chunk {
    background-color: #8A8A8A;
    border-radius: 3px;
}
"""

DARK_STYLESHEET = (
    DARK_STYLESHEET
    .replace("__DOWN_ICON__", _DOWN_ICON)
    .replace("__UP_ICON__", _UP_ICON)
    .replace("__CHECK_ICON__", _CHECK_ICON)
)


def apply_theme(app: QApplication) -> None:
    """Apply Fusion base style, neutral dark-grey palette, SVG icon, and dark title bars."""
    app.setStyle("Fusion")
    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, QColor("#121212"))
    pal.setColor(QPalette.ColorRole.WindowText, QColor("#E5E5E5"))
    pal.setColor(QPalette.ColorRole.Base, QColor("#1A1A1A"))
    pal.setColor(QPalette.ColorRole.AlternateBase, QColor("#212121"))
    pal.setColor(QPalette.ColorRole.Text, QColor("#E5E5E5"))
    pal.setColor(QPalette.ColorRole.Button, QColor("#262626"))
    pal.setColor(QPalette.ColorRole.ButtonText, QColor("#E5E5E5"))
    pal.setColor(QPalette.ColorRole.Highlight, QColor("#4A4A4A"))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor("#FFFFFF"))
    pal.setColor(QPalette.ColorRole.ToolTipBase, QColor("#1A1A1A"))
    pal.setColor(QPalette.ColorRole.ToolTipText, QColor("#E5E5E5"))
    app.setPalette(pal)
    app.setStyleSheet(DARK_STYLESHEET)
    app.setWindowIcon(get_app_icon())
    if not hasattr(app, "_gtt_titlebar_filter"):
        flt = _DarkTitlebarFilter(app)
        app._gtt_titlebar_filter = flt  # type: ignore[attr-defined]
        app.installEventFilter(flt)
