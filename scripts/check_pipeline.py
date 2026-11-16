"""Small offline checks for speaker boundaries, timestamps and language events."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.diarization import diarize, get_diarizer, merge_turns
from src.pipeline import analyze_conversation
from src.language import detect_switches, tag_words


def main() -> None:
    turns = merge_turns([
        {"speaker": "S0", "start": 0.0, "end": 2.0},
        {"speaker": "S0", "start": 3.0, "end": 4.0},
        {"speaker": "S1", "start": 5.0, "end": 7.0},
        {"speaker": "S0", "start": 8.0, "end": 10.0},
    ])
    assert len(turns) == 3
    assert turns[0] == {"speaker": "Speaker A", "start": 0.0, "end": 4.0}
    assert turns[2]["speaker"] == "Speaker A"
    tagged = [
        {"word": "predict", "start": 0.0, "end": 0.4, "language": "en"},
        {"word": "болжау", "start": 0.5, "end": 1.0, "language": "kk"},
        {"word": "результат", "start": 1.1, "end": 1.5, "language": "ru"},
    ]
    assert len(detect_switches(tagged)) == 1
    assert detect_switches([tagged[0], {**tagged[1], "language": None}, tagged[1]]) == []
    actual = tag_words([{"word": token, "start": index, "end": index + 0.5}
                        for index, token in enumerate(["learning", "болжау", "future", "результат", "I"])])
    assert [word["language"] for word in actual] == ["en", "kk", "en", "ru", None]
    assert len(detect_switches(actual)) == 2
    get_diarizer.cache_clear()
    with patch("huggingface_hub.get_token", return_value=None):
        try:
            get_diarizer()
        except RuntimeError as error:
            assert "auth login" in str(error)
        else:
            raise AssertionError("No token must produce an explicit access error")
    annotation = SimpleNamespace(itertracks=lambda **kwargs: [(SimpleNamespace(start=0, end=1), 0, "S0")])
    with patch("src.diarization.get_diarizer", return_value=lambda audio, **kwargs:
               SimpleNamespace(exclusive_speaker_diarization=annotation)), \
         patch("src.diarization.inference_device", return_value="cuda"), \
         patch("torch.cuda.is_available", return_value=True), \
         patch("torch.cuda.empty_cache") as empty_cache:
        assert diarize(np.zeros(16000, dtype=np.float32))[0]["speaker"] == "Speaker A"
        empty_cache.assert_called_once()
    with patch("src.diarization.get_diarizer", side_effect=RuntimeError("out of memory")), \
         patch("src.diarization.inference_device", return_value="cuda"), \
         patch("torch.cuda.is_available", return_value=True), \
         patch("torch.cuda.empty_cache") as empty_cache:
        try:
            diarize(np.zeros(16000, dtype=np.float32))
        except RuntimeError:
            pass
        else:
            raise AssertionError("Diarization failures must propagate")
        empty_cache.assert_called_once()
    fake_pipeline = SimpleNamespace(to=lambda device: None)
    with patch("huggingface_hub.get_token", return_value="test-token"), \
         patch("torch.cuda.is_available", return_value=True), \
         patch("pyannote.audio.Pipeline.from_pretrained", return_value=fake_pipeline):
        loaded = get_diarizer()
        assert loaded.segmentation_batch_size == 4
        assert loaded.embedding_batch_size == 4
    get_diarizer.cache_clear()
    calls = []

    def fake_transcribe(audio, **options):
        calls.append(options)
        word = {"word": " hello", "start": 0.2, "end": 0.5, "probability": 0.9}
        return {"transcript": "hello", "language": options["language"], "language_probability": 1.0,
                "duration": len(audio) / 16000, "words": [word],
                "segments": [{"id": 0, "start": 0.2, "end": 0.5, "text": "hello", "words": [word]}]}

    with TemporaryDirectory() as directory:
        path = Path(directory) / "clip.wav"
        path.touch()
        with patch("src.pipeline.decode_audio", return_value=np.zeros(160000, dtype=np.float32)), \
             patch("src.pipeline.diarize", return_value=turns), \
             patch("src.pipeline.transcribe", side_effect=fake_transcribe), \
             patch("src.pipeline.tag_words", side_effect=lambda words: [dict(word, language="en", language_confidence=1.0) for word in words]):
            result = analyze_conversation(path, language="en")
            assert len(result["speakers"]) == 2
            assert [round(word["start"], 1) for word in result["words"]] == [0.2, 5.2, 8.2]
            assert not result["events"], "Other speaker's turn must not become a pause"
            assert result["segments"][1]["words"][0]["start"] == 5.2
            assert all(call["model_name"] == "turbo" for call in calls)
            assert all(call["condition_on_previous_text"] is False for call in calls)
            calls.clear()
            model = Path(directory) / "kazakh-whisper-large-v3-turbo-ct2"
            model.mkdir()
            (model / "model.bin").touch()
            with patch("src.pipeline.KAZAKH_MODEL", str(model)):
                analyze_conversation(path, language="kk", diarization_enabled=False)
            assert calls[0]["model_name"].endswith("kazakh-whisper-large-v3-turbo-ct2")
            calls.clear()
            with patch("src.pipeline.KAZAKH_MODEL", str(model)), \
                 patch("src.pipeline.get_model", return_value=SimpleNamespace(
                     detect_language=lambda **kwargs: ("kk", 0.94, [("kk", 0.94)]))):
                routed = analyze_conversation(path, diarization_enabled=False)
            assert calls[0]["language"] == "kk"
            assert routed["speakers"]["Speaker A"]["turns"][0]["language_probability"] == 0.94
    import app

    assert app.os.environ["MPLBACKEND"].lower() == "agg"
    demo = app.build_demo()
    components = [component["props"] for component in demo.get_config_file()["components"]]
    assert any(item.get("label") == "Advanced settings" and item["open"] is False for item in components)
    assert any(item.get("label") == "Language" and item["value"] == "Auto" for item in components)
    assert any(item.get("label") == "What to test" for item in components)
    assert any(item.get("label") == "Setup & recovery" for item in components)
    with patch("app.analyze_conversation", return_value=result):
        outputs = list(app.analyze_audio("clip.wav", "English", 700, "Whisper Turbo", "Two speakers"))
        assert len(outputs[-1]) == 10
        assert outputs[-1][0] == "Analysis complete."
        assert len(outputs[-1][5]) == 3
    print("Pipeline checks passed (no GPU, models or datasets used).")


if __name__ == "__main__":
    main()
