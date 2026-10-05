#!/usr/bin/env python3
"""Show which week-02 datasets are already on disk."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.paths import data_root  # noqa: E402

CHECKS = [
    ("issai-ksc2/extracted/ISSAI_KSC2/Train", "KSC2 train"),
    ("issai-ksc2/extracted/ISSAI_KSC2/Dev", "KSC2 valid"),
    ("issai-ksc2/extracted/ISSAI_KSC2/Test", "KSC2 test — do not train on this"),
    ("speechocean762/data", "learner English scores"),
    ("l2-arctic", "L2-ARCTIC speaker zips"),
    ("issai-english/ISSAI_CV_330.tar.gz", "ISSAI English archive"),
    ("demo", "two-speaker demo sessions (end-to-end only)"),
    ("classroom", "two-speaker sessions if stored here instead of demo/"),
]


def size_of(path: Path) -> str:
    if path.is_file():
        total, n = path.stat().st_size, 1
    else:
        total = n = 0
        for p in path.rglob("*"):
            if p.is_file():
                total += p.stat().st_size
                n += 1
    return f"{total / (1024**3):6.2f} GB  {n:>8} files"


def main() -> None:
    root = data_root()
    print(f"data root: {root}")
    status = root / "issai-ksc2" / "STATUS"
    if status.is_file():
        print(f"ksc2 STATUS: {status.read_text().strip()}")
    print()
    for rel, label in CHECKS:
        path = root / rel
        ok = path.is_file() or (path.is_dir() and any(path.iterdir()))
        if ok:
            print(f"OK   {rel:42} {size_of(path)}  {label}")
        else:
            print(f"--   {rel:42} {'missing':>20}  {label}")


if __name__ == "__main__":
    main()
