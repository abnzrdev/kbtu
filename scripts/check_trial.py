"""GPU-free Trial 1 checks: python3 scripts/check_trial.py."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.asr import get_model, transcribe
from src.events import detect_events
from scripts.make_ksc2_manifest import make_manifest
from scripts.eval_asr import normalize_text


def main() -> None:
    words = [
        {"word": " because", "start": 0.0, "end": 1.0, "probability": 0.9},
        {"word": " Umm...", "start": 2.0, "end": 2.4, "probability": 0.8},
        {"word": "predict", "start": 2.3, "end": 2.8, "probability": None},
    ]
    events = detect_events(words, pause_threshold=1.0)
    assert [event["type"] for event in events] == ["pause", "filler"]
    assert events[0]["duration"] == 1.0
    assert detect_events(words, pause_threshold=1.1)[0]["type"] == "filler"
    assert detect_events([]) == []
    assert detect_events([{"word": "human", "start": None, "end": None}]) == []
    with TemporaryDirectory() as directory:
        audio = Path(directory) / "clip.wav"
        audio.touch()
        segment = SimpleNamespace(id=0, start=0.0, end=2.8, text=" because Umm... predict",
                                  words=[SimpleNamespace(**word) for word in words])
        calls = []

        def fake_transcribe(path, **options):
            calls.append(options)
            return iter([segment]), SimpleNamespace(language="en", language_probability=0.94, duration=3.0)

        with patch("src.asr.get_model", return_value=SimpleNamespace(transcribe=fake_transcribe)):
            result = transcribe(audio, language="en", vad_filter=True)
            assert result["words"] == words
            assert result["segments"][0]["words"] == words
            assert calls[0]["word_timestamps"] and calls[0]["vad_filter"]
            transcribe(audio, language="kk", vad_filter=False)
            assert not calls[1]["vad_filter"]
            json.dumps(result)
    get_model.cache_clear()
    fake_backend = SimpleNamespace(get_cuda_device_count=lambda: 0)
    with patch.dict(sys.modules, {"ctranslate2": fake_backend}):
        try:
            get_model()
        except RuntimeError as error:
            assert "CUDA" in str(error)
        else:
            raise AssertionError("CUDA must be required")
    get_model.cache_clear()
    loaded = []
    fake_backend.get_cuda_device_count = lambda: 1

    def fake_model(*args, **kwargs):
        loaded.append(kwargs)
        return object()

    with patch.dict(sys.modules, {"ctranslate2": fake_backend,
                                 "faster_whisper": SimpleNamespace(WhisperModel=fake_model)}):
        assert get_model() is get_model()
        assert loaded == [{"device": "cuda", "compute_type": "float16"}]
    get_model.cache_clear()
    with TemporaryDirectory() as directory:
        root = Path(directory) / "Dev"
        root.mkdir()
        (root / "sample.flac").touch()
        (root / "sample.txt").write_text("Сәлем, Әлем!", encoding="utf-8")
        output = Path(directory) / "manifest.jsonl"
        assert make_manifest(root, output) == 1
        assert json.loads(output.read_text())["text"] == "Сәлем, Әлем!"
        try:
            make_manifest(Path(directory) / "Test", output)
        except ValueError:
            pass
        else:
            raise AssertionError("Test must be rejected")
    assert normalize_text("  Сәлем, Әлем! ") == "сәлем әлем"
    print("Trial checks passed (no GPU, model download, or datasets used).")


if __name__ == "__main__":
    main()
