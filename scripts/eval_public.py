"""Download a fixed 40-clip public sample and measure the local app's ASR."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from urllib.parse import urlencode, urlparse
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jiwer import process_words
from scripts.eval_asr import normalize_text

ROOT = Path(__file__).resolve().parents[1]


def score(records):
    result = process_words([normalize_text(row["reference"]) for row in records],
                           [normalize_text(row["hypothesis"]) for row in records])
    duration = sum(row["duration_seconds"] for row in records)
    processing = sum(row["processing_seconds"] for row in records)
    return {"clips": len(records), "reference_words": result.hits + result.substitutions + result.deletions,
            "wer": result.wer, "substitutions": result.substitutions, "deletions": result.deletions,
            "insertions": result.insertions, "hits": result.hits,
            "audio_seconds": duration, "processing_seconds": processing,
            "real_time_factor": processing / duration}


def download(selection):
    dataset, config, split, offset, language = selection
    query = urlencode(dict(dataset=dataset, config=config, split=split, offset=offset, length=1))
    with urlopen("https://datasets-server.huggingface.co/rows?" + query, timeout=60) as response:
        data = json.load(response)
    assert len(data["rows"]) == 1 and not data["rows"][0]["truncated_cells"], "Incomplete dataset row"
    row = data["rows"][0]["row"]
    reference = row["text"]
    if not isinstance(reference, str) or not normalize_text(reference):
        raise ValueError("Empty reference transcript")
    source = row["audio"][0]["src"]
    parsed = urlparse(source)
    if parsed.scheme != "https" or parsed.hostname != "datasets-server.huggingface.co":
        raise ValueError("Unexpected audio download host")
    revision = parsed.path.split("/--/")[1]
    identifier = row.get("id") or row["sentence_id"]
    if not isinstance(identifier, str) or not identifier.replace("-", "").replace("_", "").isalnum():
        raise ValueError("Invalid audio sample identifier")
    if not revision.replace("-", "").isalnum():
        raise ValueError("Invalid dataset revision")
    audio = ROOT / "data/public-eval" / language / revision / f"{split}-{offset}-{identifier}{Path(parsed.path).suffix}"
    audio.parent.mkdir(parents=True, exist_ok=True)
    if not audio.is_file():
        with urlopen(source, timeout=90) as response:
            content = response.read(30_000_001)
        if not content or len(content) > 30_000_000:
            raise ValueError("Audio download is empty or unexpectedly large")
        partial = audio.with_suffix(audio.suffix + ".part")
        partial.write_bytes(content)
        partial.replace(audio)
    return {"dataset": dataset, "revision": revision, "config": config, "split": split,
            "row_index": offset, "id": identifier, "speaker_id": row.get("speaker_id"),
            "language": language, "audio": str(audio.relative_to(ROOT)),
            "sha256": hashlib.sha256(audio.read_bytes()).hexdigest(), "reference": reference,
            "source_url": source.split("?")[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Run scoring self-check without downloads or models")
    args = parser.parse_args()
    if args.check:
        rows = [{"reference": "A b.", "hypothesis": "a x", "duration_seconds": 2, "processing_seconds": 1},
                {"reference": "C", "hypothesis": "c d", "duration_seconds": 2, "processing_seconds": 1}]
        result = score(rows)
        assert result["reference_words"] == 3 and result["substitutions"] == 1
        assert result["deletions"] == 0 and result["insertions"] == 1 and result["hits"] == 2
        assert abs(result["wer"] - 2 / 3) < 1e-10 and result["real_time_factor"] == 0.5
        from io import BytesIO
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        with TemporaryDirectory() as directory, patch(__name__ + ".ROOT", Path(directory)):
            cached = []
            for revision in ("revision-a", "revision-b"):
                metadata = {"rows": [{"truncated_cells": [], "row": {"id": "sample", "text": "Hello",
                    "audio": [{"src": f"https://datasets-server.huggingface.co/assets/d/--/{revision}/--/audio.wav"}]}}]}
                with patch(__name__ + ".urlopen", side_effect=[BytesIO(json.dumps(metadata).encode()), BytesIO(revision.encode())]):
                    cached.append(download(("d", "default", "validation", 0, "en")))
            assert cached[0]["audio"] != cached[1]["audio"], "Cache must separate dataset revisions"
            assert cached[0]["sha256"] != cached[1]["sha256"]
        print("Public evaluation scoring self-check passed.")
        return

    from src.asr import get_model, transcribe
    from src.runtime import baseline_model, compute_type, inference_device
    from faster_whisper.audio import decode_audio

    selections = [("openslr/librispeech_asr", "clean", "validation", i * 135, "en") for i in range(20)]
    selections += [("issai/KazNERD_H", "default", f"sample{i % 6 + 1}",
                    (i // 6) * 23 + (i % 6) * 3, "kk") for i in range(20)]
    print("Downloading 20 English and 20 Kazakh clips with published references...", flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        records = list(pool.map(download, selections))
    manifest = ROOT / "manifests/public-eval.json"
    manifest.parent.mkdir(exist_ok=True)
    manifest.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    started = perf_counter()
    get_model("turbo")
    load_seconds = perf_counter() - started
    output = ROOT / "results/public-eval.json"
    output.parent.mkdir(exist_ok=True)
    predictions = []
    for index, row in enumerate(records, 1):
        samples = decode_audio(str(ROOT / row["audio"]), sampling_rate=16000)
        started = perf_counter()
        prediction = transcribe(samples, language=row["language"], model_name="turbo", vad_filter=True,
                                condition_on_previous_text=False, hallucination_silence_threshold=1.0)
        row = {**row, "hypothesis": prediction["transcript"], "duration_seconds": len(samples) / 16000,
               "processing_seconds": perf_counter() - started}
        predictions.append(row)
        clip_score = score([row])
        print(f"[{index:02d}/40] {row['language']} {row['id']}: WER {clip_score['wer']:.1%}, "
              f"{row['processing_seconds']:.2f}s / {row['duration_seconds']:.2f}s audio", flush=True)
        output.write_text(json.dumps({"completed": len(predictions), "predictions": predictions},
                                     ensure_ascii=False, indent=2), encoding="utf-8")
    report = {"date": datetime.now(timezone.utc).isoformat(),
              "model": baseline_model(), "device": inference_device(), "compute_type": compute_type(),
              "beam_size": 1 if inference_device() == "cpu" else 5, "vad_filter": True,
              "condition_on_previous_text": False, "hallucination_silence_threshold": 1.0,
              "language_mode": "reference language forced separately for en and kk",
              "scope": "ASR on published single-utterance clips; excludes diarization and model-loading time",
              "selection": "English validation rows i*135, i=0..19; Kazakh sample(i%6+1), row=(i//6)*23+(i%6)*3",
              "normalization": "NFC, casefold, Unicode punctuation to spaces, collapse whitespace",
              "wer_formula": "(substitutions + deletions + insertions) / reference_words",
              "model_load_seconds": load_seconds,
              "overall": score(predictions),
              "by_language": {lang: score([row for row in predictions if row["language"] == lang]) for lang in ("en", "kk")},
              "predictions": predictions}
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"overall": report["overall"], "by_language": report["by_language"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
