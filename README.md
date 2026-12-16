# Game Texture Tools

Fast, 3D-first `PySide6` + `uv` PBR texture generator and game-engine channel packer.

## Features

- **Zero-Click Instant PBR**: Drop any image anywhere to load Albedo, auto-generate Height, Multi-Scale Normal, Roughness, and Horizon AO (`HBAO`), and preview immediately on a displaced 3D PBR mesh (`Sphere`, `Cube`, `Plane`, `Cylinder`).
- **Fast Multi-Map Packing**: Drop a folder or set of PBR maps to auto-detect slots and pack for **Unreal Engine (`ORM`)**, **Unity URP**, **Unity HDRP**, **Godot / glTF 2.0**, or a **Custom R/G/B/A Channel Packer**.
- **Focused Tools**: Seamless Tile Maker (2-pass wrap blend), Batch Folder Pack, Channel Unpacker (`ORM` / `MaskMap` / `MetallicSmoothness` / `RMA`), and 8/16-bit PNG export.
- **Clean Single-Screen UI**: 44px Header Bar (`[3D | 2D | Packed]`), slim left Map Strip, full-bleed 3D/2D viewport, and single right Material + Export sidebar with `Ctrl+Z` / `Ctrl+Y` Undo/Redo.

## Setup & Run (`uv`)

```powershell
uv sync --python 3.12 --dev
uv run game-texture-tools
```

Or:

```powershell
uv run python src/main.py
```

## Shortcuts

- `Ctrl+O` / `Ctrl+Shift+O`: Open image(s) / material folder
- `Ctrl+Z` / `Ctrl+Y`: Undo / Redo
- `Ctrl+E`: Pack & Export
- `1` / `2` / `3`: Switch `3D` / `2D` / `Packed` view

## Tests & Windows Build

```powershell
uv run pytest -v
uv run --group build python scripts/build_exe.py
```
