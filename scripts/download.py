#!/usr/bin/env python3
"""Run the same download scripts already used on shk.

On shk the week-02 sets are already at /home/abe/datasets (STATUS=ready).
Re-run only if a folder is missing:

    python3 scripts/download.py
    python3 scripts/download.py ksc2
    python3 scripts/download.py extra
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = {
    "ksc2": HERE / "download_ksc2.sh",
    "extra": HERE / "download_extra.sh",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*", default=list(SCRIPTS))
    args = parser.parse_args()
    for name in args.names:
        script = SCRIPTS.get(name)
        if script is None:
            sys.exit(f"unknown {name!r}. choose: {' '.join(SCRIPTS)}")
        print(f"== {script.name} ==")
        subprocess.check_call(["bash", str(script)])


if __name__ == "__main__":
    main()
