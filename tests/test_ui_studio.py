"""Offscreen PySide6 integration test for the streamlined single-screen Studio."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PIL import Image
from PySide6.QtCore import QPointF, Qt, QThreadPool
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from gtt.core.models import EnginePreset, MapType, NormalFormat
from gtt.core.online import OnlineProvider, OnlineTextureItem
from gtt.ui.dialogs import BatchPackDialog, TileMapsDialog
from gtt.ui.main_window import MainWindow
from gtt.ui.online_dialog import OnlineTextureDialog
from gtt.ui.theme import DARK_STYLESHEET, apply_theme, get_app_icon


def _write_png(path: Path, value: tuple[int, int, int]) -> None:
    arr = np.zeros((32, 32, 3), dtype=np.uint8)
    arr[:, :] = value
    arr[8:24, 8:24] = (min(255, value[0] + 40), min(255, value[1] + 40), min(255, value[2] + 40))
    Image.fromarray(arr, mode="RGB").save(path)


def test_single_screen_studio_workflow(tmp_path: Path, monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])

    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok))
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok))

    window = MainWindow()
    window.show()
    app.processEvents()
    assert window.view_mode == "3d"

    # 1. Drop 1 unrecognized image -> auto-assigns Albedo AND auto-generates PBR maps!
    raw_photo = tmp_path / "brick_photo.png"
    _write_png(raw_photo, (140, 70, 50))
    window.load_files([raw_photo])
    QThreadPool.globalInstance().waitForDone(5000)
    app.processEvents()

    for mt in MapType:
        assert window.controller.slots[mt].is_loaded, f"{mt} should be populated"
    assert window.sidebar.get_settings().material_name == "brick_photo"

    # 2. Undo / Redo auto-generated maps
    assert window.controller.undo_stack.canUndo()
    window.controller.undo_stack.undo()
    app.processEvents()
    assert not window.controller.slots[MapType.NORMAL].is_loaded
    window.controller.undo_stack.redo()
    app.processEvents()
    assert window.controller.slots[MapType.NORMAL].is_loaded

    # 3. Contextual properties switching + Reset + Single-map Re-generate
    window.controller.select_map(MapType.NORMAL)
    app.processEvents()
    assert "NORMAL" in window.sidebar.prop_header.text()
    assert window.sidebar.prop_stack.currentIndex() == window.sidebar._page_index[MapType.NORMAL]

    window.sidebar.normal_strength.setValue(2.2)
    window.sidebar._apply_live_tweaks()
    assert abs(window.controller.slots[MapType.NORMAL].adjustments.normal_strength - 2.2) < 1e-4

    window.sidebar.reset_active_slot()
    app.processEvents()
    assert abs(window.controller.slots[MapType.NORMAL].adjustments.normal_strength - 1.0) < 1e-4

    window.sidebar.normal_fine.setValue(0.8)
    window.sidebar.regen_normal_btn.click()
    QThreadPool.globalInstance().waitForDone(5000)
    app.processEvents()
    assert window.controller.slots[MapType.NORMAL].is_loaded

    window.controller.select_map(MapType.ROUGHNESS)
    app.processEvents()
    assert "ROUGHNESS" in window.sidebar.prop_header.text()
    assert window.sidebar.prop_stack.currentIndex() == window.sidebar._page_index[MapType.ROUGHNESS]

    window.controller.select_map(MapType.ALBEDO)
    app.processEvents()
    assert "ALBEDO" in window.sidebar.prop_header.text()
    window.sidebar.pbr_clamp_cb.setChecked(True)
    window.sidebar.albedo_equalize.setValue(0.6)
    window.sidebar._apply_live_tweaks()
    app.processEvents()
    assert window.controller.slots[MapType.ALBEDO].adjustments.pbr_albedo_clamp
    assert abs(window.controller.slots[MapType.ALBEDO].adjustments.light_equalize - 0.6) < 1e-4

    # Materialize features: Height From Normal, Edge Regen, Metallic Eyedropper, TileMapsDialog
    window.controller.select_map(MapType.HEIGHT)
    app.processEvents()
    window.sidebar.regen_height_norm_btn.click()
    QThreadPool.globalInstance().waitForDone(5000)
    app.processEvents()
    assert window.controller.slots[MapType.HEIGHT].is_loaded

    window.controller.select_map(MapType.EDGE)
    app.processEvents()
    window.sidebar.regen_edge_btn.click()
    QThreadPool.globalInstance().waitForDone(5000)
    app.processEvents()
    assert window.controller.slots[MapType.EDGE].is_loaded

    window.controller.select_map(MapType.METALLIC)
    app.processEvents()
    window.sidebar.metal_pick_btn.setChecked(True)
    app.processEvents()
    assert window._pick_target == MapType.METALLIC
    window.viewport2d.colorPicked.emit((0.55, 0.27, 0.20))
    QThreadPool.globalInstance().waitForDone(5000)
    app.processEvents()
    assert window._pick_target is None
    assert window.sidebar._sampled_colors[MapType.METALLIC] is not None

    tile_dlg = TileMapsDialog(window.controller.evaluated_preview(MapType.ALBEDO), parent=window)
    tile_params = tile_dlg.result_params()
    tile_dlg.close()

    window.make_loaded_seamless(**tile_params)
    QThreadPool.globalInstance().waitForDone(5000)
    app.processEvents()

    # 4. View switches: 2D and Packed
    window.set_view_mode("2d")
    app.processEvents()
    assert window.view_mode == "2d"

    window.set_view_mode("packed")
    app.processEvents()
    assert window.view_mode == "packed"
    assert len(window._packed_cache) >= 3

    # 5. Custom Packer + 16-bit PNG Export
    custom_idx = window.sidebar.preset_combo.findData(EnginePreset.CUSTOM)
    window.sidebar.preset_combo.setCurrentIndex(custom_idx)
    assert window.sidebar._custom_panel.isVisible()
    depth_idx = window.sidebar.depth_combo.findData(16)
    window.sidebar.depth_combo.setCurrentIndex(depth_idx)

    out_dir = tmp_path / "out"
    window.sidebar.set_output_dir(out_dir)
    window.pack_and_export()
    QThreadPool.globalInstance().waitForDone(5000)
    app.processEvents()

    assert (out_dir / "brick_photo_BaseColor.png").exists()
    assert (out_dir / "brick_photo_Packed.png").exists()
    assert (out_dir / "brick_photo_Packed.png").read_bytes()[24] == 16

    # 6. Unpack & Batch Dialog smoke
    window.unpack_texture_file(out_dir / "brick_photo_Packed.png", "ORM (Unreal / glTF)")
    app.processEvents()
    assert window.controller.slots[MapType.METALLIC].is_loaded

    batch_dlg = BatchPackDialog(window.sidebar.get_settings(), window)
    batch_dlg.root_edit.setText(str(tmp_path))
    assert batch_dlg.scan_folders() >= 1
    batch_dlg.close()

    # 7. Online Texture Library dialog + asset import smoke (offline)
    online_dlg = OnlineTextureDialog(window, auto_search=False)
    online_dlg.show()
    app.processEvents()
    assert not online_dlg._key_bar.isVisible()
    px_idx = online_dlg.provider_combo.findData(OnlineProvider.PEXELS)
    online_dlg.provider_combo.setCurrentIndex(px_idx)
    app.processEvents()
    assert online_dlg._key_bar.isVisible()
    assert not online_dlg.res_combo.isVisible()

    fake_item = OnlineTextureItem(
        provider=OnlineProvider.POLYHAVEN,
        asset_id="test_brick",
        name="Test Brick",
        thumbnail_url="",
        license_label="CC0 • PBR",
        is_pbr_set=True,
    )
    online_dlg._populate_results([fake_item], load_thumbs=False)
    assert len(online_dlg._cards) == 1
    online_dlg._cards[0].set_selected(True)
    online_dlg._selected_card = online_dlg._cards[0]

    dl_tex = tmp_path / "Online_Wood_Door.png"
    _write_png(dl_tex, (90, 60, 40))
    online_dlg.assetDownloaded.connect(window._on_online_asset_downloaded)
    online_dlg.assetDownloaded.emit({MapType.ALBEDO: (dl_tex, NormalFormat.DIRECTX)}, "Online_Wood", False)
    QThreadPool.globalInstance().waitForDone(5000)
    app.processEvents()
    assert window.sidebar.get_settings().material_name == "Online_Wood"
    assert window.controller.slots[MapType.ALBEDO].is_loaded
    for mt in MapType:
        assert window.controller.slots[mt].is_loaded, f"{mt} should be auto-generated on online import"
    online_dlg.close()

    # 8. Rebuild All, Transform, Save Single Map, Save/Open .gtt Project, New Project, Spin & Compare
    window.rebuild_all_pbr_maps()
    QThreadPool.globalInstance().waitForDone(5000)
    app.processEvents()
    assert window.controller.slots[MapType.NORMAL].is_loaded

    window.transform_loaded_maps("square")
    QThreadPool.globalInstance().waitForDone(5000)
    app.processEvents()
    assert window.controller.slots[MapType.ALBEDO].resolution[0] == window.controller.slots[MapType.ALBEDO].resolution[1]

    single_saved = window.save_single_map(MapType.NORMAL, tmp_path / "single_nrm.png")
    assert single_saved is not None and single_saved.is_file()

    proj_file = window.save_project_file(tmp_path / "wood_proj.gtt")
    assert proj_file.is_file()

    window.spin_btn.setChecked(True)
    assert window.viewport3d._spin_timer.isActive()
    assert window.height_toggle_btn.isChecked()
    assert window.viewport3d._displacement_enabled
    window.height_toggle_btn.setChecked(False)
    app.processEvents()
    assert not window.viewport3d._displacement_enabled
    assert not window.sidebar.disp_enabled_cb.isChecked()
    assert not window.sidebar.disp_scale.isEnabled()
    window.sidebar.disp_enabled_cb.setChecked(True)
    app.processEvents()
    assert window.viewport3d._displacement_enabled
    assert window.height_toggle_btn.isChecked()

    window.set_view_mode("2d")
    window.viewport2d.compare_btn.setChecked(True)
    assert window.viewport2d.compare_slider.isVisible()

    window.new_project()
    app.processEvents()
    assert window.sidebar.get_settings().material_name == "Material"
    assert not any(s.is_loaded for s in window.controller.slots.values())
    assert not window.controller.undo_stack.canUndo()

    window.load_project_file(proj_file)
    app.processEvents()
    assert window.sidebar.get_settings().material_name == "Online_Wood"
    assert window.controller.slots[MapType.ALBEDO].is_loaded

    window.close()
    app.processEvents()


def test_pan_and_f_reset_view(tmp_path: Path, monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok))
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok))

    window = MainWindow()
    window.resize(1200, 800)
    window.show()
    app.processEvents()

    tex = tmp_path / "stone.png"
    _write_png(tex, (110, 110, 110))
    window.load_files([tex])
    QThreadPool.globalInstance().waitForDone(5000)
    app.processEvents()

    # 1. 3D right-click drag pans _pan_target, and F resets & centers
    window.set_view_mode("3d")
    window.viewport3d.setFocus()
    app.processEvents()

    press_3d = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress,
        QPointF(100.0, 100.0),
        QPointF(100.0, 100.0),
        Qt.MouseButton.RightButton,
        Qt.MouseButton.RightButton,
        Qt.KeyboardModifier.NoModifier,
    )
    move_3d = QMouseEvent(
        QMouseEvent.Type.MouseMove,
        QPointF(180.0, 140.0),
        QPointF(180.0, 140.0),
        Qt.MouseButton.NoButton,
        Qt.MouseButton.RightButton,
        Qt.KeyboardModifier.NoModifier,
    )
    release_3d = QMouseEvent(
        QMouseEvent.Type.MouseButtonRelease,
        QPointF(180.0, 140.0),
        QPointF(180.0, 140.0),
        Qt.MouseButton.RightButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    window.viewport3d.mousePressEvent(press_3d)
    window.viewport3d.mouseMoveEvent(move_3d)
    window.viewport3d.mouseReleaseEvent(release_3d)
    assert window.viewport3d._pan_target.length() > 1e-4

    window.viewport3d._yaw = 90.0
    window.viewport3d._distance = 4.5
    QTest.keyClick(window.viewport3d, Qt.Key.Key_F)
    app.processEvents()
    assert window.viewport3d._pan_target.length() < 1e-6
    assert abs(window.viewport3d._yaw - 35.0) < 1e-6
    assert abs(window.viewport3d._pitch - 20.0) < 1e-6
    assert abs(window.viewport3d._distance - 3.1) < 1e-6

    # 2. Typing 'f' in Material Name must type 'f', not hijack camera reset
    window.viewport3d._yaw = 123.0
    window.sidebar.mat_name_edit.clear()
    window.sidebar.mat_name_edit.setFocus()
    app.processEvents()
    QTest.keyClick(window.sidebar.mat_name_edit, Qt.Key.Key_F)
    app.processEvents()
    assert window.sidebar.mat_name_edit.text() == "f"
    assert abs(window.viewport3d._yaw - 123.0) < 1e-6

    # 3. 2D right-click drag pans scrollbars, and F fits & centers
    window.set_view_mode("2d")
    window.viewport2d._canvas.scale(12.0, 12.0)
    window.viewport2d._canvas._zoom_factor *= 12.0
    app.processEvents()

    canvas = window.viewport2d._canvas
    h_before = canvas.horizontalScrollBar().value()
    v_before = canvas.verticalScrollBar().value()
    press_2d = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress,
        QPointF(120.0, 120.0),
        QPointF(120.0, 120.0),
        Qt.MouseButton.RightButton,
        Qt.MouseButton.RightButton,
        Qt.KeyboardModifier.NoModifier,
    )
    move_2d = QMouseEvent(
        QMouseEvent.Type.MouseMove,
        QPointF(80.0, 90.0),
        QPointF(80.0, 90.0),
        Qt.MouseButton.NoButton,
        Qt.MouseButton.RightButton,
        Qt.KeyboardModifier.NoModifier,
    )
    release_2d = QMouseEvent(
        QMouseEvent.Type.MouseButtonRelease,
        QPointF(80.0, 90.0),
        QPointF(80.0, 90.0),
        Qt.MouseButton.RightButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    canvas.mousePressEvent(press_2d)
    canvas.mouseMoveEvent(move_2d)
    canvas.mouseReleaseEvent(release_2d)
    assert canvas.horizontalScrollBar().value() != h_before or canvas.verticalScrollBar().value() != v_before

    zoomed_scale = canvas._zoom_factor
    canvas.setFocus()
    app.processEvents()
    QTest.keyClick(canvas, Qt.Key.Key_F)
    app.processEvents()
    assert canvas._zoom_factor != zoomed_scale

    window.close()
    app.processEvents()


def test_svg_app_icon_and_neutral_grey_theme() -> None:
    app = QApplication.instance() or QApplication([])
    icon = get_app_icon()
    assert not icon.isNull()
    assert not icon.pixmap(16, 16).isNull()
    assert not icon.pixmap(48, 48).isNull()

    apply_theme(app)
    assert not app.windowIcon().isNull()

    window = MainWindow()
    assert not window.windowIcon().isNull()
    assert "#2563EB" not in DARK_STYLESHEET
    assert "#3B82F6" not in DARK_STYLESHEET

    base_verts = window.viewport3d.vertex_count
    idx2 = window.subdiv_combo.findData(2)
    assert idx2 >= 0
    window.subdiv_combo.setCurrentIndex(idx2)
    app.processEvents()
    assert window.viewport3d.subdivision == 2
    assert window.viewport3d.vertex_count > base_verts

    window.set_view_mode("2d")
    app.processEvents()
    assert not window.subdiv_combo.isVisible()

    window.close()
    app.processEvents()


def test_live_generator_sliders_auto_regenerate(tmp_path: Path, monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])
    warnings: list[tuple[Any, ...]] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        staticmethod(lambda *a, **k: (warnings.append(a), QMessageBox.StandardButton.Ok)[1]),
    )
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok))

    window = MainWindow()
    window.show()
    app.processEvents()

    # Empty project: dragging generator sliders must NOT pop a warning
    window.controller.select_map(MapType.HEIGHT)
    window.sidebar.height_broad._slider.setValue(window.sidebar.height_broad._to_tick(0.90))
    QTest.qWait(180)
    QThreadPool.globalInstance().waitForDone(5000)
    app.processEvents()
    assert not warnings

    # Load patterned Albedo so Height / Normal multi-band outputs differ across weights
    rng = np.random.default_rng(7)
    noise = rng.integers(30, 220, size=(64, 64, 3), dtype=np.uint8)
    noise[12:52, 12:52] = np.clip(noise[12:52, 12:52].astype(np.int32) + 45, 0, 255).astype(np.uint8)
    tex = tmp_path / "rock.png"
    Image.fromarray(noise, mode="RGB").save(tex)
    window.load_files([tex])
    QThreadPool.globalInstance().waitForDone(5000)
    app.processEvents()

    # Set Height contrast adjustment, then drag Broad Relief & Fine Detail sliders directly
    window.controller.select_map(MapType.HEIGHT)
    window.sidebar.height_contrast.setValue(1.6)
    window.sidebar._apply_live_tweaks()
    app.processEvents()

    prev_height = window.controller.slots[MapType.HEIGHT].source_image.copy()
    window.sidebar.height_fine._slider.setValue(window.sidebar.height_fine._to_tick(0.05))
    window.sidebar.height_broad._slider.setValue(window.sidebar.height_broad._to_tick(0.95))
    QTest.qWait(180)
    QThreadPool.globalInstance().waitForDone(5000)
    app.processEvents()

    new_height = window.controller.slots[MapType.HEIGHT].source_image
    assert new_height is not None
    assert float(np.max(np.abs(new_height - prev_height))) > 1e-3
    assert abs(window.controller.slots[MapType.HEIGHT].adjustments.contrast - 1.6) < 1e-4

    # Normal generator sliders auto-regenerate without clicking Re-generate Normal
    window.controller.select_map(MapType.NORMAL)
    prev_nrm = window.controller.slots[MapType.NORMAL].source_image.copy()
    window.sidebar.normal_fine._slider.setValue(window.sidebar.normal_fine._to_tick(0.05))
    window.sidebar.normal_large._slider.setValue(window.sidebar.normal_large._to_tick(0.95))
    QTest.qWait(180)
    QThreadPool.globalInstance().waitForDone(5000)
    app.processEvents()

    new_nrm = window.controller.slots[MapType.NORMAL].source_image
    assert new_nrm is not None
    assert float(np.max(np.abs(new_nrm - prev_nrm))) > 1e-3

    # Sculpt Alpha auto-generated, live radius change updates map, mid-grey preset works, and 16-bit PNG saves cleanly
    assert window.controller.slots[MapType.SCULPT_ALPHA].is_loaded
    window.controller.select_map(MapType.SCULPT_ALPHA)
    app.processEvents()
    assert "SCULPT ALPHA" in window.sidebar.prop_header.text()
    prev_sculpt = window.controller.slots[MapType.SCULPT_ALPHA].source_image.copy()
    assert float(prev_sculpt[0, 0, 0]) < 1e-4

    window.sidebar.sculpt_baseline_combo.setCurrentIndex(1)  # Mid-Grey 0.5 (+/-)
    QTest.qWait(180)
    QThreadPool.globalInstance().waitForDone(5000)
    app.processEvents()
    new_sculpt = window.controller.slots[MapType.SCULPT_ALPHA].source_image
    assert new_sculpt is not None
    assert abs(float(new_sculpt[0, 0, 0]) - 0.5) < 1e-4

    saved_sculpt = window.save_single_map(MapType.SCULPT_ALPHA, tmp_path / "brush_alpha.png")
    assert saved_sculpt is not None and saved_sculpt.read_bytes()[24] == 16

    assert not warnings
    window.close()
    app.processEvents()


def test_all_maps_have_working_presets(tmp_path: Path, monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])
    warnings: list[tuple[Any, ...]] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        staticmethod(lambda *a, **k: (warnings.append(a), QMessageBox.StandardButton.Ok)[1]),
    )
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok))

    window = MainWindow()
    window.show()
    app.processEvents()

    tex = tmp_path / "preset_brick.png"
    _write_png(tex, (120, 80, 60))
    window.load_files([tex])
    QThreadPool.globalInstance().waitForDone(5000)
    app.processEvents()

    for mt in MapType:
        btns = window.sidebar._preset_buttons.get(mt, [])
        assert len(btns) >= 6, f"{mt} should have at least 6 presets"
        window.controller.select_map(mt)
        app.processEvents()
        # Click a non-default preset (index 2) on every map
        btns[2].click()
        QThreadPool.globalInstance().waitForDone(5000)
        app.processEvents()
        assert window.controller.slots[mt].is_loaded

    assert not window.controller.slots[MapType.ALBEDO].adjustments.is_default()
    assert not window.controller.slots[MapType.ROUGHNESS].adjustments.is_default()
    assert not window.controller.slots[MapType.METALLIC].adjustments.is_default()
    assert not window.controller.slots[MapType.EMISSION].adjustments.is_default()
    assert not window.controller.slots[MapType.OPACITY].adjustments.is_default()
    assert not warnings

    window.close()
    app.processEvents()
