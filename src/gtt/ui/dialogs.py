"""Clean utility dialogs for Batch Folder Pack and Unpack ORM / MaskMap."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from gtt.core.generators import make_seamless
from gtt.core.io import SUPPORTED_EXTENSIONS, collect_image_files, detect_map_type, make_preview_proxy
from gtt.core.models import ExportSettings
from gtt.core.packing import UNPACK_LAYOUTS, batch_pack_folders, discover_material_folders
from gtt.ui.sidebar import CompactSlider
from gtt.ui.theme import numpy_to_qpixmap


def _image_filter() -> str:
    ext_list = " ".join(f"*{ext}" for ext in sorted(SUPPORTED_EXTENSIONS))
    return f"Image Files ({ext_list});;All Files (*.*)"


class UnpackDialog(QDialog):
    """Split an existing ORM / MaskMap / RMA texture into individual PBR slots."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Unpack Channel-Packed Texture")
        self.resize(460, 150)

        layout = QVBoxLayout(self)
        form = QFormLayout()

        row = QHBoxLayout()
        self.file_edit = QLineEdit()
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse)
        row.addWidget(self.file_edit, stretch=1)
        row.addWidget(browse)
        form.addRow("Packed Texture:", row)

        self.layout_combo = QComboBox()
        self.layout_combo.addItems(list(UNPACK_LAYOUTS))
        form.addRow("Layout:", self.layout_combo)
        layout.addLayout(form)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._validate)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select Packed Texture", "", _image_filter())
        if path:
            self.file_edit.setText(path)

    def _validate(self) -> None:
        if not Path(self.file_edit.text().strip()).is_file():
            QMessageBox.warning(self, "Missing File", "Select a valid packed image file.")
            return
        self.accept()

    def result_values(self) -> tuple[Path, str]:
        return Path(self.file_edit.text().strip()), self.layout_combo.currentText()


class _BatchSignals(QObject):
    progress = Signal(int, int, str)
    finished = Signal(object)
    error = Signal(str)


class _BatchRunner(QRunnable):
    def __init__(self, root_dir: Path, out_dir: Path, settings: ExportSettings) -> None:
        super().__init__()
        self._root = root_dir
        self._out = out_dir
        self._settings = settings
        self.signals = _BatchSignals()

    def run(self) -> None:
        try:
            res = batch_pack_folders(
                self._root,
                self._out,
                self._settings,
                progress_cb=lambda idx, total, name: self.signals.progress.emit(idx, total, name),
            )
            self.signals.finished.emit(res)
        except Exception as exc:
            self.signals.error.emit(str(exc))


class BatchPackDialog(QDialog):
    """Batch pack multiple material folders using active sidebar Export settings."""

    def __init__(self, settings: ExportSettings, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._settings = settings
        self._worker: Optional[_BatchRunner] = None
        self._folders: list[Path] = []
        self.setWindowTitle("Batch Pack Material Folders")
        self.resize(560, 380)

        layout = QVBoxLayout(self)
        form = QFormLayout()

        r_row = QHBoxLayout()
        self.root_edit = QLineEdit()
        r_btn = QPushButton("Browse...")
        r_btn.clicked.connect(lambda: self._pick_dir(self.root_edit))
        r_row.addWidget(self.root_edit, stretch=1)
        r_row.addWidget(r_btn)
        form.addRow("Materials Root:", r_row)

        o_row = QHBoxLayout()
        self.out_edit = QLineEdit(str(settings.output_dir))
        o_btn = QPushButton("Browse...")
        o_btn.clicked.connect(lambda: self._pick_dir(self.out_edit))
        o_row.addWidget(self.out_edit, stretch=1)
        o_row.addWidget(o_btn)
        form.addRow("Output Root:", o_row)
        layout.addLayout(form)

        ctrl = QHBoxLayout()
        self.scan_btn = QPushButton("Scan Folders")
        self.scan_btn.clicked.connect(self.scan_folders)
        self.run_btn = QPushButton("Run Batch Pack")
        self.run_btn.setObjectName("PrimaryButton")
        self.run_btn.clicked.connect(self.run_batch)
        ctrl.addWidget(self.scan_btn)
        ctrl.addWidget(self.run_btn)
        ctrl.addStretch(1)
        layout.addLayout(ctrl)

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Material Folder", "Maps", "Status"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self.table, stretch=1)

        self.progress = QProgressBar()
        self.progress.setValue(0)
        layout.addWidget(self.progress)

        self.status_lbl = QLabel(
            f"{settings.preset.value}  •  {settings.resolution}  •  {settings.file_format} ({settings.bit_depth}-bit)"
        )
        self.status_lbl.setObjectName("MutedText")
        layout.addWidget(self.status_lbl)

        close_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close_box.rejected.connect(self.reject)
        layout.addWidget(close_box)

    def _pick_dir(self, target: QLineEdit) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Select Folder", target.text())
        if chosen:
            target.setText(chosen)

    def scan_folders(self) -> int:
        root = Path(self.root_edit.text().strip())
        self._folders = discover_material_folders(root)
        self.table.setRowCount(len(self._folders))
        for i, folder in enumerate(self._folders):
            count = sum(1 for f in collect_image_files([folder]) if detect_map_type(f)[0] is not None)
            self.table.setItem(i, 0, QTableWidgetItem(folder.name))
            self.table.setItem(i, 1, QTableWidgetItem(str(count)))
            self.table.setItem(i, 2, QTableWidgetItem("Ready"))
        self.status_lbl.setText(f"Found {len(self._folders)} material folder(s).")
        return len(self._folders)

    def run_batch(self) -> None:
        root = Path(self.root_edit.text().strip())
        out = Path(self.out_edit.text().strip() or "output")
        if not root.is_dir():
            QMessageBox.warning(self, "Invalid Folder", "Select an existing Materials Root folder.")
            return
        if not self._folders:
            self.scan_folders()
        if not self._folders:
            QMessageBox.warning(self, "Nothing Found", "No recognized PBR textures found.")
            return

        self.run_btn.setEnabled(False)
        self.scan_btn.setEnabled(False)
        self.progress.setRange(0, len(self._folders))

        worker = _BatchRunner(root, out, self._settings)
        self._worker = worker
        worker.signals.progress.connect(self._on_progress)
        worker.signals.finished.connect(self._on_finished)
        worker.signals.error.connect(self._on_error)
        QThreadPool.globalInstance().start(worker)

    def _on_progress(self, idx: int, total: int, name: str) -> None:
        self.progress.setMaximum(max(1, total))
        self.progress.setValue(idx)
        self.status_lbl.setText(f"Packing ({idx}/{total}): {name}")

    def _on_finished(self, results: list[tuple[str, list[Path], Optional[str]]]) -> None:
        self._worker = None
        self.run_btn.setEnabled(True)
        self.scan_btn.setEnabled(True)
        ok = 0
        for i, (_name, files, err) in enumerate(results):
            msg = f"Error: {err}" if err else f"Exported {len(files)}"
            if not err:
                ok += 1
            if i < self.table.rowCount():
                self.table.setItem(i, 2, QTableWidgetItem(msg))
        self.status_lbl.setText(f"Done — {ok}/{len(results)} succeeded.")

    def _on_error(self, err: str) -> None:
        self._worker = None
        self.run_btn.setEnabled(True)
        self.scan_btn.setEnabled(True)
        QMessageBox.critical(self, "Batch Failed", err)


class TileMapsDialog(QDialog):
    """Interactive Materialize-style Seamless Tiler with live 2x2 preview and seam guides."""

    def __init__(
        self,
        preview_img: np.ndarray,
        is_normal: bool = False,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._proxy = make_preview_proxy(preview_img, max_dim=256)
        self._is_normal = is_normal
        self.setWindowTitle("Tile Maps — Seamless Maker")
        self.resize(740, 500)

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(60)
        self._preview_timer.timeout.connect(self._update_preview)

        root = QHBoxLayout(self)
        root.setSpacing(14)

        self.preview_lbl = QLabel()
        self.preview_lbl.setFixedSize(440, 440)
        self.preview_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_lbl.setStyleSheet("background-color: #121212; border: 1px solid #2E2E2E; border-radius: 6px;")
        root.addWidget(self.preview_lbl)

        right = QVBoxLayout()
        right.setSpacing(8)

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Mode"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Overlap Blend", "overlap")
        self.mode_combo.addItem("Mirror Tile", "mirror")
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        mode_row.addWidget(self.mode_combo, stretch=1)
        right.addLayout(mode_row)

        self.overlap_slider = CompactSlider("Overlap Width", 0.05, 0.45, 0.18, step=0.02)
        self.falloff_slider = CompactSlider("Falloff", 0.4, 3.0, 1.0, step=0.05)
        self.wave_slider = CompactSlider("Seam Jitter", 0.0, 2.0, 1.0, step=0.05)
        self.offset_x_slider = CompactSlider("Offset X", 0.0, 1.0, 0.50, step=0.02)
        self.offset_y_slider = CompactSlider("Offset Y", 0.0, 1.0, 0.50, step=0.02)
        self._overlap_controls = (
            self.overlap_slider,
            self.falloff_slider,
            self.wave_slider,
            self.offset_x_slider,
            self.offset_y_slider,
        )
        for s in self._overlap_controls:
            s.valueChanged.connect(lambda *_: self._preview_timer.start())
            right.addWidget(s)

        self.guides_cb = QCheckBox("Show Seam Guides")
        self.guides_cb.setChecked(True)
        self.guides_cb.toggled.connect(lambda *_: self._update_preview())
        right.addWidget(self.guides_cb)
        right.addStretch(1)

        btn_row = QHBoxLayout()
        self.apply_btn = QPushButton("Apply to All Loaded Maps")
        self.apply_btn.setObjectName("PrimaryButton")
        self.apply_btn.clicked.connect(self.accept)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(self.apply_btn, stretch=1)
        btn_row.addWidget(cancel_btn)
        right.addLayout(btn_row)

        root.addLayout(right, stretch=1)
        self._update_preview()

    def _on_mode_changed(self) -> None:
        is_overlap = self.mode_combo.currentData() == "overlap"
        for w in self._overlap_controls:
            w.setEnabled(is_overlap)
        self._update_preview()

    def result_params(self) -> dict[str, Any]:
        return {
            "mode": str(self.mode_combo.currentData() or "overlap"),
            "blend_fraction": self.overlap_slider.value(),
            "falloff": self.falloff_slider.value(),
            "wave_amount": self.wave_slider.value(),
            "offset_x": self.offset_x_slider.value(),
            "offset_y": self.offset_y_slider.value(),
        }

    def _update_preview(self) -> None:
        self._preview_timer.stop()
        params = self.result_params()
        tiled_single = make_seamless(self._proxy, is_normal=self._is_normal, **params)
        pm = numpy_to_qpixmap(tiled_single, "RGB", tile_2x2=True).scaled(
            436, 436, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        if self.guides_cb.isChecked():
            painter = QPainter(pm)
            pen = QPen(QColor(56, 189, 248, 175), 1, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            cx, cy = pm.width() // 2, pm.height() // 2
            painter.drawLine(cx, 0, cx, pm.height())
            painter.drawLine(0, cy, pm.width(), cy)
            painter.end()
        self.preview_lbl.setPixmap(pm)
