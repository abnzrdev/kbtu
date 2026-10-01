"""Where datasets live. On shk that is /home/abe/datasets."""

from __future__ import annotations

import os
from pathlib import Path

SHK_DATA = Path("/home/abe/datasets")


def data_root() -> Path:
    env = os.environ.get("KBTU_DATA")
    if env:
        return Path(env)
    if SHK_DATA.parent.is_dir():
        return SHK_DATA
    return Path(__file__).resolve().parents[1] / "data"


def dataset_dir(name: str) -> Path:
    return data_root() / name
