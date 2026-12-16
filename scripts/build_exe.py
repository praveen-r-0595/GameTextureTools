"""Build a standalone Windows executable using PyInstaller."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    entry = root / "src" / "main.py"
    icons_dir = root / "src" / "gtt" / "ui" / "icons"

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--windowed",
        "--name",
        "GameTextureTools",
        "--paths",
        str(root / "src"),
        "--add-data",
        f"{icons_dir};gtt/ui/icons",
    ]
    cmd.append(str(entry))

    print("Running:", " ".join(cmd))
    return subprocess.call(cmd, cwd=root)


if __name__ == "__main__":
    raise SystemExit(main())
