"""Affinity-style Online Texture & Stock Photo Browser (Poly Haven, ambientCG, Openverse, Pexels)."""

from __future__ import annotations

from typing import Any, Callable, Optional

from PySide6.QtCore import QObject, QRunnable, QSettings, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QMouseEvent, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from gtt.core.online import (
    OnlineProvider,
    OnlineTextureItem,
    download_online_asset,
    fetch_thumbnail_bytes,
    search_online_textures,
)


class _WorkerSignals(QObject):
    finished = Signal(object)
    error = Signal(str)
    progress = Signal(str)


class _OnlineWorker(QRunnable):
    def __init__(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        super().__init__()
        self._fn = fn
        self._args = args
        self._kwargs = kwargs
        self.signals = _WorkerSignals()

    def run(self) -> None:
        try:
            res = self._fn(*self._args, **self._kwargs)
            self.signals.finished.emit(res)
        except Exception as exc:
            self.signals.error.emit(str(exc))


class _TextureCard(QFrame):
    clicked = Signal(object)
    doubleClicked = Signal(object)

    def __init__(self, item: OnlineTextureItem, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.item = item
        self._selected = False
        self.setObjectName("TextureCard")
        self.setFixedSize(208, 212)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._apply_style()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(7, 7, 7, 7)
        layout.setSpacing(5)

        self.thumb_lbl = QLabel("Loading...")
        self.thumb_lbl.setFixedSize(192, 146)
        self.thumb_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.thumb_lbl.setStyleSheet("background-color: #121212; border-radius: 4px; color: #8A8A8A;")
        layout.addWidget(self.thumb_lbl)

        title = item.name if len(item.name) <= 26 else f"{item.name[:24]}…"
        self.title_lbl = QLabel(title)
        self.title_lbl.setToolTip(item.name)
        self.title_lbl.setStyleSheet("font-weight: 600; color: #E5E5E5; background: transparent;")
        layout.addWidget(self.title_lbl)

        self.meta_lbl = QLabel(item.license_label)
        self.meta_lbl.setObjectName("MutedText")
        self.meta_lbl.setStyleSheet("font-size: 11px; color: #9E9E9E; background: transparent;")
        layout.addWidget(self.meta_lbl)

    def set_selected(self, selected: bool) -> None:
        self._selected = selected
        self._apply_style()

    def _apply_style(self) -> None:
        if self._selected:
            self.setStyleSheet(
                "QFrame#TextureCard { background-color: #2A2A2A; border: 2px solid #8A8A8A; border-radius: 6px; }"
            )
        else:
            self.setStyleSheet(
                "QFrame#TextureCard { background-color: #212121; border: 1px solid #2E2E2E; border-radius: 6px; }"
            )

    def set_thumbnail_bytes(self, data: bytes) -> None:
        pm = QPixmap()
        if pm.loadFromData(data):
            self.thumb_lbl.setText("")
            self.thumb_lbl.setPixmap(
                pm.scaled(192, 146, Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation)
            )
        else:
            self.thumb_lbl.setText("Preview N/A")

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self)
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self)
            self.doubleClicked.emit(self)
        super().mouseDoubleClickEvent(event)


class OnlineTextureDialog(QDialog):
    """Search and 1-click import online CC0 PBR sets & stock photos into GameTextureTools."""

    assetDownloaded = Signal(object, str, bool)

    _CATEGORIES: tuple[tuple[str, str], ...] = (
        ("Popular", ""),
        ("Brick", "brick"),
        ("Wood", "wood"),
        ("Metal", "metal"),
        ("Stone", "stone"),
        ("Concrete", "concrete"),
        ("Fabric", "fabric"),
        ("Ground", "ground"),
        ("Tiles", "tiles"),
    )

    def __init__(self, parent: Optional[QWidget] = None, auto_search: bool = True) -> None:
        super().__init__(parent)
        self.setWindowTitle("Online Texture Library")
        self.resize(960, 670)
        self._settings = QSettings("GameTextureTools", "Online")

        self._page = 1
        self._search_gen = 0
        self._cards: list[_TextureCard] = []
        self._selected_card: Optional[_TextureCard] = None
        self._active_workers: set[_OnlineWorker] = set()

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(8)

        # --- Top Search Bar ---
        top = QHBoxLayout()
        top.setSpacing(6)

        self.provider_combo = QComboBox()
        for prov in OnlineProvider:
            self.provider_combo.addItem(prov.value, prov)
        self.provider_combo.setMinimumWidth(200)
        self.provider_combo.currentIndexChanged.connect(self._on_provider_changed)
        top.addWidget(self.provider_combo)

        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Search brick, wood, metal, stone, fabric...")
        self.search_edit.returnPressed.connect(lambda: self.run_search(reset_page=True))
        top.addWidget(self.search_edit, stretch=1)

        self.res_combo = QComboBox()
        self.res_combo.addItems(["1K", "2K", "4K"])
        self.res_combo.setToolTip("Download resolution for multi-map PBR sets")
        top.addWidget(self.res_combo)

        self.search_btn = QPushButton("Search")
        self.search_btn.setObjectName("PrimaryButton")
        self.search_btn.clicked.connect(lambda: self.run_search(reset_page=True))
        top.addWidget(self.search_btn)
        root.addLayout(top)

        # --- Optional API Key Bar (Pexels only) ---
        self._key_bar = QWidget()
        kb_l = QHBoxLayout(self._key_bar)
        kb_l.setContentsMargins(0, 2, 0, 2)
        kb_l.setSpacing(6)
        kb_l.addWidget(QLabel("Pexels API Key:"))
        self.api_key_edit = QLineEdit(str(self._settings.value("pexels_api_key", "")))
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key_edit.setPlaceholderText("Paste your free Pexels API key (pexels.com/api)")
        kb_l.addWidget(self.api_key_edit, stretch=1)
        self.save_key_btn = QPushButton("Save Key")
        self.save_key_btn.setObjectName("ChipButton")
        self.save_key_btn.clicked.connect(self._save_api_key)
        kb_l.addWidget(self.save_key_btn)
        hint_lbl = QLabel("Free key at pexels.com/api")
        hint_lbl.setObjectName("MutedText")
        kb_l.addWidget(hint_lbl)
        self._key_bar.setVisible(False)
        root.addWidget(self._key_bar)

        # --- Category Chips ---
        chips_row = QHBoxLayout()
        chips_row.setSpacing(5)
        for label, kw in self._CATEGORIES:
            btn = QPushButton(label)
            btn.setObjectName("ChipButton")
            btn.clicked.connect(lambda _=False, q=kw: self._search_category(q))
            chips_row.addWidget(btn)
        chips_row.addStretch(1)
        root.addLayout(chips_row)

        # --- Scrollable 4-Column Card Grid ---
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._grid_host = QWidget()
        self._grid = QGridLayout(self._grid_host)
        self._grid.setContentsMargins(6, 6, 6, 6)
        self._grid.setSpacing(10)
        self._grid.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self._scroll.setWidget(self._grid_host)
        root.addWidget(self._scroll, stretch=1)

        # --- Footer ---
        foot = QHBoxLayout()
        foot.setSpacing(8)
        self.progress = QProgressBar()
        self.progress.setFixedWidth(120)
        self.progress.setMaximumHeight(12)
        self.progress.setVisible(False)
        self.status_lbl = QLabel("Select a source or search above.")
        self.status_lbl.setObjectName("MutedText")
        foot.addWidget(self.progress)
        foot.addWidget(self.status_lbl, stretch=1)

        attr = QLabel("Powered by Poly Haven • ambientCG • Openverse • Pexels")
        attr.setObjectName("MutedText")
        foot.addWidget(attr)

        self.more_btn = QPushButton("Load More")
        self.more_btn.setEnabled(False)
        self.more_btn.clicked.connect(self._load_more)
        foot.addWidget(self.more_btn)

        self.import_btn = QPushButton("Load into Studio")
        self.import_btn.setObjectName("PrimaryButton")
        self.import_btn.setEnabled(False)
        self.import_btn.clicked.connect(self.download_selected)
        foot.addWidget(self.import_btn)

        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.close)
        foot.addWidget(close_btn)
        root.addLayout(foot)

        self._sync_provider_ui()
        if auto_search:
            QTimer.singleShot(60, lambda: self.run_search(reset_page=True))

    def current_provider(self) -> OnlineProvider:
        return OnlineProvider(self.provider_combo.currentData())

    def _sync_provider_ui(self) -> None:
        prov = self.current_provider()
        self.res_combo.setVisible(prov.is_pbr_provider)
        self._key_bar.setVisible(prov.needs_api_key)

    def _on_provider_changed(self) -> None:
        self._sync_provider_ui()
        prov = self.current_provider()
        if prov.needs_api_key and not self.api_key_edit.text().strip():
            self._clear_cards()
            self.status_lbl.setText("Enter your free Pexels API key above and click Search.")
            return
        self.run_search(reset_page=True)

    def _save_api_key(self) -> None:
        key = self.api_key_edit.text().strip()
        self._settings.setValue("pexels_api_key", key)
        self.status_lbl.setText("Pexels API key saved.")
        if key:
            self.run_search(reset_page=True)

    def _search_category(self, keyword: str) -> None:
        self.search_edit.setText(keyword)
        self.run_search(reset_page=True)

    def _clear_cards(self) -> None:
        self._selected_card = None
        self.import_btn.setEnabled(False)
        self.more_btn.setEnabled(False)
        for card in self._cards:
            self._grid.removeWidget(card)
            card.deleteLater()
        self._cards.clear()

    def _start_worker(self, worker: _OnlineWorker) -> None:
        self._active_workers.add(worker)
        worker.signals.finished.connect(lambda *_: self._active_workers.discard(worker))
        worker.signals.error.connect(lambda *_: self._active_workers.discard(worker))
        QThreadPool.globalInstance().start(worker)

    def _set_busy(self, busy: bool, msg: str) -> None:
        self.progress.setRange(0, 0 if busy else 1)
        self.progress.setVisible(busy)
        self.search_btn.setEnabled(not busy)
        self.status_lbl.setText(msg)

    def run_search(self, reset_page: bool = True) -> None:
        if reset_page:
            self._page = 1
            self._clear_cards()
        self._search_gen += 1
        gen = self._search_gen

        prov = self.current_provider()
        query = self.search_edit.text().strip()
        api_key = self.api_key_edit.text().strip()
        page = self._page
        page_limit = 20 if prov == OnlineProvider.OPENVERSE else 24

        self._set_busy(True, f"Searching {prov.value}...")
        worker = _OnlineWorker(
            search_online_textures,
            prov,
            query=query,
            limit=page_limit,
            page=page,
            api_key=api_key,
        )

        def _done(items: list[OnlineTextureItem]) -> None:
            if gen != self._search_gen:
                return
            self._set_busy(False, f"Showing {len(self._cards) + len(items)} result(s) from {prov.value}.")
            self._populate_results(items, append=(page > 1), gen=gen, page_limit=page_limit)

        def _err(msg: str) -> None:
            if gen != self._search_gen:
                return
            self._set_busy(False, f"Search failed: {msg}")

        worker.signals.finished.connect(_done)
        worker.signals.error.connect(_err)
        self._start_worker(worker)

    def _load_more(self) -> None:
        self._page += 1
        self.run_search(reset_page=False)

    def _populate_results(
        self,
        items: list[OnlineTextureItem],
        append: bool = False,
        gen: Optional[int] = None,
        load_thumbs: bool = True,
        page_limit: int = 24,
    ) -> None:
        if not append:
            self._clear_cards()
        if gen is None:
            gen = self._search_gen

        start_idx = len(self._cards)
        for offset, item in enumerate(items):
            idx = start_idx + offset
            card = _TextureCard(item)
            card.clicked.connect(self._on_card_selected)
            card.doubleClicked.connect(lambda _c: self.download_selected())
            self._grid.addWidget(card, idx // 4, idx % 4)
            self._cards.append(card)
            if load_thumbs:
                self._queue_thumbnail(card, item.thumbnail_url, gen)

        self.more_btn.setEnabled(len(items) >= page_limit)
        if not self._cards:
            self.status_lbl.setText("No textures matched that query.")

    def _queue_thumbnail(self, card: _TextureCard, url: str, gen: int) -> None:
        worker = _OnlineWorker(fetch_thumbnail_bytes, url)

        def _done(data: bytes) -> None:
            if gen != self._search_gen:
                return
            try:
                card.set_thumbnail_bytes(data)
            except RuntimeError:
                pass

        worker.signals.finished.connect(_done)
        self._start_worker(worker)

    def _on_card_selected(self, card: _TextureCard) -> None:
        if self._selected_card is not None and self._selected_card is not card:
            self._selected_card.set_selected(False)
        self._selected_card = card
        card.set_selected(True)
        self.import_btn.setEnabled(True)

    def download_selected(self) -> None:
        if self._selected_card is None:
            return
        item = self._selected_card.item
        res = self.res_combo.currentText()
        self.import_btn.setEnabled(False)
        self._set_busy(True, f"Downloading {item.name}...")

        worker = _OnlineWorker(download_online_asset, item, resolution=res)

        def _done(result: tuple[dict, str]) -> None:
            slot_map, mat_name = result
            names = ", ".join(mt.label for mt in slot_map)
            self._set_busy(False, f"Loaded {mat_name} ({names}).")
            self.import_btn.setEnabled(True)
            self.assetDownloaded.emit(slot_map, mat_name, item.is_pbr_set)
            self.accept()

        def _err(msg: str) -> None:
            self._set_busy(False, f"Download failed: {msg}")
            self.import_btn.setEnabled(True)
            QMessageBox.warning(self, "Download Failed", msg)

        worker.signals.finished.connect(_done)
        worker.signals.error.connect(_err)
        self._start_worker(worker)
