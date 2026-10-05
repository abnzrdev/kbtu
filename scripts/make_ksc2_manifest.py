"""Build a paired KSC2 Dev manifest without modifying or downloading data."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import dataset_dir


def make_manifest(root: Path, output: Path) -> int:
    """Write absolute audio paths and gold text for a Dev directory."""
    root = root.resolve()
    if root.name != "Dev" or "Test" in root.parts:
        raise ValueError("This trial accepts only a KSC2 Dev directory.")
    if not root.is_dir():
        raise ValueError(f"Dev directory is missing: {root}")
    audio_files = sorted(root.rglob("*.flac"))
    if not audio_files:
        raise ValueError(f"No FLAC files found in {root}")
    missing = [audio for audio in audio_files if not audio.with_suffix(".txt").is_file()]
    if missing:
        raise ValueError(f"Missing {len(missing)} paired transcripts; first: {missing[0]}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for audio in audio_files:
            reference = audio.with_suffix(".txt").read_text(encoding="utf-8-sig").strip()
            if not reference:
                raise ValueError(f"Empty transcript: {audio.with_suffix('.txt')}")
            handle.write(json.dumps({"id": str(audio.relative_to(root).with_suffix("")),
                                     "split": "Dev", "audio": str(audio),
                                     "text": reference}, ensure_ascii=False) + "\n")
    return len(audio_files)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=dataset_dir("issai-ksc2") / "extracted/ISSAI_KSC2/Dev")
    parser.add_argument("--output", type=Path, default=Path("manifests/ksc2_dev.jsonl"))
    args = parser.parse_args()
    print(f"Wrote {make_manifest(args.root, args.output)} Dev pairs to {args.output}")


if __name__ == "__main__":
    main()
