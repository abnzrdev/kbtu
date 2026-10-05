"""Explicit, bounded KSC2 Dev WER evaluation; never runs Test or training."""

import argparse
import json
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.asr import transcribe


def normalize_text(text: str) -> str:
    """Casefold and replace Unicode punctuation with spaces for WER."""
    text = unicodedata.normalize("NFC", text).casefold()
    return " ".join("".join(" " if unicodedata.category(character).startswith("P")
                            else character for character in text).split())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("manifests/ksc2_dev.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("results/ksc2_dev_turbo.json"))
    parser.add_argument("--limit", type=int, default=10, help="Positive clip limit; default 10, not full Dev")
    parser.add_argument("--model", default="turbo")
    parser.add_argument("--vad", action="store_true", help="Enable VAD explicitly; default OFF for evaluation")
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("--limit must be positive; full Dev requires an explicit clip count")
    records = []
    with args.manifest.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            audio = Path(record["audio"]).resolve()
            if record.get("split") != "Dev" or "Dev" not in audio.parts or "Test" in audio.parts:
                parser.error("Only KSC2 Dev entries are accepted; Test is forbidden in this trial")
            if not audio.is_file() or not normalize_text(record["text"]):
                parser.error(f"Missing audio or empty normalized reference: {audio}")
            records.append(record)
            if len(records) == args.limit:
                break
    if not records:
        parser.error("Manifest contains no records")
    from jiwer import process_words

    predictions = []
    for index, record in enumerate(records, 1):
        print(f"[{index}/{len(records)}] {record['id']}", flush=True)
        result = transcribe(record["audio"], language="kk", vad_filter=args.vad, model_name=args.model)
        predictions.append({**record, "hypothesis": result["transcript"]})
    score = process_words([normalize_text(record["text"]) for record in predictions],
                          [normalize_text(record["hypothesis"]) for record in predictions])
    report = {"split": "Dev", "model": args.model, "device": "cuda", "compute_type": "float16",
              "language": "kk", "vad_filter": args.vad, "beam_size": 5, "clips": len(records),
              "normalization": "NFC, casefold, Unicode punctuation to spaces, collapse whitespace",
              "wer": score.wer, "substitutions": score.substitutions, "deletions": score.deletions,
              "insertions": score.insertions, "hits": score.hits, "predictions": predictions}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Dev WER: {score.wer:.4f}; saved {args.output}")


if __name__ == "__main__":
    main()
