"""Application entrypoint for Game Texture Tools v3.0."""

from __future__ import annotations

import os
import sys

from PySide6.QtWidgets import QApplication

from gtt.ui.main_window import MainWindow
from gtt.ui.theme import apply_theme, set_windows_app_id


def main() -> int:
    """Launch Game Texture Tools v3.0."""
    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
    set_windows_app_id()
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("Game Texture Tools")
    app.setOrganizationName("GameTextureTools")
    apply_theme(app)

    window = MainWindow()
    window.show()
    return app.exec()
