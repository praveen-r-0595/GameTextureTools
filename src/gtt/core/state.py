"""Reactive project state controller with QUndoStack and single-image auto-Albedo support."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QUndoCommand, QUndoStack

from gtt.core.color import apply_adjustments
from gtt.core.io import collect_image_files, detect_map_type, load_image, make_preview_proxy
from gtt.core.models import MapAdjustments, MapType, NormalFormat, SlotState


@dataclass
class SlotSnapshot:
    """Immutable snapshot of a single SlotState for Undo/Redo."""

    path: Optional[Path]
    source_image: Optional[np.ndarray]
    preview_image: Optional[np.ndarray]
    generated: bool
    normal_format: NormalFormat
    adjustments: MapAdjustments

    @classmethod
    def from_slot(cls, slot: SlotState) -> "SlotSnapshot":
        return cls(
            path=slot.path,
            source_image=slot.source_image,
            preview_image=slot.preview_image,
            generated=slot.generated,
            normal_format=slot.normal_format,
            adjustments=slot.adjustments.clone(),
        )

    def apply_to(self, slot: SlotState) -> None:
        slot.path = self.path
        slot.source_image = self.source_image
        slot.preview_image = self.preview_image
        slot.generated = self.generated
        slot.normal_format = self.normal_format
        slot.adjustments = self.adjustments.clone()


class _SlotStateCommand(QUndoCommand):
    _REGEN_CMD_ID = 3002

    def __init__(
        self,
        controller: "ProjectController",
        changes: dict[MapType, tuple[SlotSnapshot, SlotSnapshot]],
        description: str,
        select_after: Optional[MapType] = None,
        merge_key: Optional[str] = None,
    ) -> None:
        super().__init__(description)
        self._ctrl = controller
        self._changes = changes
        self._select_after = select_after
        self._merge_key = merge_key

    def id(self) -> int:
        return self._REGEN_CMD_ID if self._merge_key is not None else -1

    def mergeWith(self, other: QUndoCommand) -> bool:
        if (
            self._merge_key is None
            or not isinstance(other, _SlotStateCommand)
            or other._merge_key != self._merge_key
        ):
            return False
        for mt, (other_old, other_new) in other._changes.items():
            if mt in self._changes:
                orig_old, _ = self._changes[mt]
                self._changes[mt] = (orig_old, other_new)
            else:
                self._changes[mt] = (other_old, other_new)
        return True

    def redo(self) -> None:
        for mt, (_old_snap, new_snap) in self._changes.items():
            new_snap.apply_to(self._ctrl.slots[mt])
            self._ctrl.slotChanged.emit(mt)
        if self._select_after is not None:
            self._ctrl.select_map(self._select_after)

    def undo(self) -> None:
        for mt, (old_snap, _new_snap) in self._changes.items():
            old_snap.apply_to(self._ctrl.slots[mt])
            self._ctrl.slotChanged.emit(mt)


class _AdjustmentsCommand(QUndoCommand):
    _CMD_ID = 3001

    def __init__(
        self,
        controller: "ProjectController",
        map_type: MapType,
        old_adj: MapAdjustments,
        new_adj: MapAdjustments,
    ) -> None:
        super().__init__(f"Adjust {map_type.label}")
        self._ctrl = controller
        self._map_type = map_type
        self._old_adj = old_adj.clone()
        self._new_adj = new_adj.clone()

    def id(self) -> int:
        return self._CMD_ID

    def mergeWith(self, other: QUndoCommand) -> bool:
        if not isinstance(other, _AdjustmentsCommand) or other._map_type != self._map_type:
            return False
        self._new_adj = other._new_adj.clone()
        return True

    def redo(self) -> None:
        self._ctrl.slots[self._map_type].adjustments = self._new_adj.clone()
        self._ctrl.slotChanged.emit(self._map_type)

    def undo(self) -> None:
        self._ctrl.slots[self._map_type].adjustments = self._old_adj.clone()
        self._ctrl.slotChanged.emit(self._map_type)


class ProjectController(QObject):
    """Central reactive store for PBR slots and Undo/Redo."""

    slotChanged = Signal(MapType)
    selectionChanged = Signal(MapType)

    def __init__(self, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self.slots: dict[MapType, SlotState] = {mt: SlotState(mt) for mt in MapType}
        self.undo_stack = QUndoStack(self)
        self.selected_map: MapType = MapType.ALBEDO

    def select_map(self, map_type: MapType) -> None:
        self.selected_map = map_type
        self.selectionChanged.emit(map_type)

    def _build_loaded_snapshot(self, map_type: MapType, path: Path) -> SlotSnapshot:
        img = load_image(path)
        _, meta = detect_map_type(path)
        adj = MapAdjustments()
        if meta.get("invert"):
            adj.invert = True
        norm_fmt = (
            meta.get("normal_format", NormalFormat.DIRECTX)
            if map_type == MapType.NORMAL
            else NormalFormat.DIRECTX
        )
        return SlotSnapshot(
            path=path,
            source_image=img,
            preview_image=make_preview_proxy(img, map_type=map_type),
            generated=False,
            normal_format=norm_fmt,
            adjustments=adj,
        )

    def load_single_slot(self, map_type: MapType, path: Path) -> None:
        new_snap = self._build_loaded_snapshot(map_type, path)
        old_snap = SlotSnapshot.from_slot(self.slots[map_type])
        self.undo_stack.push(
            _SlotStateCommand(self, {map_type: (old_snap, new_snap)}, f"Load {map_type.label}", select_after=map_type)
        )

    def load_files(self, paths: list[Path]) -> tuple[int, list[Path], list[Path], bool]:
        """Auto-detect and load files/folders.

        If a single unrecognized image is dropped, assigns it to Albedo and clears
        previously auto-generated maps so instant auto-PBR can regenerate cleanly.
        Returns (count, matched_paths, unmatched_paths, single_albedo_drop).
        """
        files = collect_image_files(paths)
        if not files:
            return 0, [], [], False

        # Smart single-image drop (e.g. brick.jpg or single Albedo file)
        if len(files) == 1:
            mt, _ = detect_map_type(files[0])
            target_mt = mt or MapType.ALBEDO
            new_snap = self._build_loaded_snapshot(target_mt, files[0])
            changes: dict[MapType, tuple[SlotSnapshot, SlotSnapshot]] = {
                target_mt: (SlotSnapshot.from_slot(self.slots[target_mt]), new_snap)
            }
            is_single_albedo = target_mt == MapType.ALBEDO
            if is_single_albedo:
                empty = SlotSnapshot(None, None, None, False, NormalFormat.DIRECTX, MapAdjustments())
                for gen_mt in (
                    MapType.NORMAL,
                    MapType.ROUGHNESS,
                    MapType.METALLIC,
                    MapType.AO,
                    MapType.HEIGHT,
                    MapType.SCULPT_ALPHA,
                    MapType.EDGE,
                    MapType.EMISSION,
                    MapType.OPACITY,
                ):
                    if self.slots[gen_mt].is_loaded and self.slots[gen_mt].generated:
                        changes[gen_mt] = (SlotSnapshot.from_slot(self.slots[gen_mt]), empty)
            self.undo_stack.push(
                _SlotStateCommand(self, changes, f"Load {target_mt.label}", select_after=target_mt)
            )
            return 1, [files[0]], [], is_single_albedo

        changes = {}
        matched: list[Path] = []
        unmatched: list[Path] = []
        for file_path in files:
            mt, _ = detect_map_type(file_path)
            if mt is None:
                unmatched.append(file_path)
                continue
            new_snap = self._build_loaded_snapshot(mt, file_path)
            old_snap = SlotSnapshot.from_slot(self.slots[mt])
            changes[mt] = (old_snap, new_snap)
            matched.append(file_path)

        if changes:
            first_mt = detect_map_type(matched[0])[0] or MapType.ALBEDO
            self.undo_stack.push(
                _SlotStateCommand(self, changes, f"Load {len(changes)} Map(s)", select_after=first_mt)
            )
        return len(changes), matched, unmatched, False

    def load_mapped_files(
        self,
        slot_map: dict[MapType, tuple[Path, NormalFormat]],
        description: str = "Load Online Material",
        clear_existing: bool = True,
    ) -> int:
        """Load explicit {MapType: (path, NormalFormat)} mappings as one atomic Undo command."""
        if not slot_map:
            return 0
        changes: dict[MapType, tuple[SlotSnapshot, SlotSnapshot]] = {}
        empty = SlotSnapshot(None, None, None, False, NormalFormat.DIRECTX, MapAdjustments())

        if clear_existing:
            for mt, slot in self.slots.items():
                if slot.is_loaded and mt not in slot_map:
                    changes[mt] = (SlotSnapshot.from_slot(slot), empty)

        for mt, (path, norm_fmt) in slot_map.items():
            img = load_image(path)
            new_snap = SlotSnapshot(
                path=path,
                source_image=img,
                preview_image=make_preview_proxy(img, map_type=mt),
                generated=False,
                normal_format=norm_fmt,
                adjustments=MapAdjustments(),
            )
            changes[mt] = (SlotSnapshot.from_slot(self.slots[mt]), new_snap)

        select_after = MapType.ALBEDO if MapType.ALBEDO in slot_map else next(iter(slot_map))
        self.undo_stack.push(
            _SlotStateCommand(self, changes, description, select_after=select_after)
        )
        return len(slot_map)

    def reset_project(self) -> None:
        """Start a brand-new empty material and clear Undo/Redo history."""
        for slot in self.slots.values():
            slot.clear()
        self.undo_stack.clear()
        self.selected_map = MapType.ALBEDO
        for mt in self.slots:
            self.slotChanged.emit(mt)
        self.selectionChanged.emit(MapType.ALBEDO)

    def load_snapshots(
        self,
        snapshots: dict[MapType, SlotSnapshot],
        clear_undo: bool = True,
    ) -> None:
        """Restore full slot states cleanly from a saved .gtt project."""
        for mt, slot in self.slots.items():
            if mt in snapshots:
                snapshots[mt].apply_to(slot)
            else:
                slot.clear()
        if clear_undo:
            self.undo_stack.clear()
        self.selected_map = MapType.ALBEDO if MapType.ALBEDO in snapshots else (
            next(iter(snapshots)) if snapshots else MapType.ALBEDO
        )
        for mt in self.slots:
            self.slotChanged.emit(mt)
        self.selectionChanged.emit(self.selected_map)

    def load_pasted_image(self, map_type: MapType, img: np.ndarray) -> bool:
        """Load an in-memory float32 image (e.g. from clipboard) into a slot with Undo support."""
        arr = np.ascontiguousarray(np.clip(img, 0.0, 1.0), dtype=np.float32)
        new_snap = SlotSnapshot(
            path=None,
            source_image=arr,
            preview_image=make_preview_proxy(arr, map_type=map_type),
            generated=False,
            normal_format=NormalFormat.DIRECTX,
            adjustments=MapAdjustments(),
        )
        changes: dict[MapType, tuple[SlotSnapshot, SlotSnapshot]] = {
            map_type: (SlotSnapshot.from_slot(self.slots[map_type]), new_snap)
        }
        is_albedo = map_type == MapType.ALBEDO
        if is_albedo:
            empty = SlotSnapshot(None, None, None, False, NormalFormat.DIRECTX, MapAdjustments())
            for mt_other, slot in self.slots.items():
                if mt_other != MapType.ALBEDO and slot.is_loaded and slot.generated:
                    changes[mt_other] = (SlotSnapshot.from_slot(slot), empty)
        self.undo_stack.push(
            _SlotStateCommand(self, changes, f"Paste {map_type.label}", select_after=map_type)
        )
        return is_albedo

    def clear_slot(self, map_type: MapType) -> None:
        if not self.slots[map_type].is_loaded:
            return
        old_snap = SlotSnapshot.from_slot(self.slots[map_type])
        empty = SlotSnapshot(None, None, None, False, NormalFormat.DIRECTX, MapAdjustments())
        self.undo_stack.push(_SlotStateCommand(self, {map_type: (old_snap, empty)}, f"Clear {map_type.label}"))

    def clear_all(self) -> bool:
        changes: dict[MapType, tuple[SlotSnapshot, SlotSnapshot]] = {}
        empty = SlotSnapshot(None, None, None, False, NormalFormat.DIRECTX, MapAdjustments())
        for mt, slot in self.slots.items():
            if slot.is_loaded:
                changes[mt] = (SlotSnapshot.from_slot(slot), empty)
        if not changes:
            return False
        self.undo_stack.push(_SlotStateCommand(self, changes, "Clear All Slots"))
        return True

    def set_adjustments(self, map_type: MapType, new_adj: MapAdjustments) -> None:
        old_adj = self.slots[map_type].adjustments
        self.undo_stack.push(_AdjustmentsCommand(self, map_type, old_adj, new_adj))

    def set_normal_format(self, map_type: MapType, fmt: NormalFormat) -> None:
        self.slots[map_type].normal_format = fmt
        self.slotChanged.emit(map_type)

    def commit_generated_maps(
        self,
        created: dict[MapType, tuple[np.ndarray, NormalFormat]],
        description: str,
        select_first: bool = False,
        generated_flag: bool = True,
        preserve_adjustments: bool = False,
        merge_key: Optional[str] = None,
    ) -> None:
        if not created:
            return
        changes: dict[MapType, tuple[SlotSnapshot, SlotSnapshot]] = {}
        for mt, (arr, fmt) in created.items():
            old_snap = SlotSnapshot.from_slot(self.slots[mt])
            adj = old_snap.adjustments.clone() if preserve_adjustments else MapAdjustments()
            new_snap = SlotSnapshot(
                path=None,
                source_image=arr,
                preview_image=make_preview_proxy(arr, map_type=mt),
                generated=generated_flag,
                normal_format=fmt,
                adjustments=adj,
            )
            changes[mt] = (old_snap, new_snap)
        first = next(iter(created)) if select_first else None
        self.undo_stack.push(
            _SlotStateCommand(self, changes, description, select_after=first, merge_key=merge_key)
        )

    def evaluated_preview(self, map_type: MapType) -> Optional[np.ndarray]:
        slot = self.slots[map_type]
        if not slot.is_loaded or slot.preview_image is None:
            return None
        return apply_adjustments(slot.preview_image, map_type, slot.adjustments)

    def evaluated_source(self, map_type: MapType) -> Optional[np.ndarray]:
        slot = self.slots[map_type]
        if not slot.is_loaded or slot.source_image is None:
            return None
        return apply_adjustments(slot.source_image, map_type, slot.adjustments)

    def material_preview_dict(self) -> tuple[dict[MapType, Optional[np.ndarray]], NormalFormat]:
        maps = {mt: self.evaluated_preview(mt) for mt in MapType}
        n_slot = self.slots[MapType.NORMAL]
        effective_gl = (n_slot.normal_format == NormalFormat.OPENGL) ^ n_slot.adjustments.flip_green
        effective_fmt = NormalFormat.OPENGL if effective_gl else NormalFormat.DIRECTX
        return maps, effective_fmt
