"""Offline regression checks for ten voices and participant naming."""

import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.classroom import create_session, export_report, rename_speakers
from src.diarization import diarize, merge_turns


def main():
    turns = merge_turns([
        {"speaker": str(i), "start": i * 2, "end": i * 2 + 1}
        for i in range(10)
    ])
    assert turns[-1]["speaker"] == "Speaker J"
    analysis = {"speakers": {turn["speaker"]: {"transcript": "hello"} for turn in turns},
                "words": [], "events": [], "audio": {"duration": 20}}
    session = create_session(analysis, "clip.wav", "Discussion")
    named = rename_speakers(session, *[f"Person {i}" for i in range(10)])
    assert named["names"]["Speaker J"] == "Person 9"
    assert session["names"]["Speaker J"] == "Student 10"
    from tempfile import TemporaryDirectory
    import zipfile

    with TemporaryDirectory() as directory:
        with zipfile.ZipFile(export_report(named, Path(directory))) as archive:
            assert "student-j.md" in archive.namelist()
            assert "Person 9" in archive.read("student-j.md").decode()
    try:
        rename_speakers(session, *["Same"] * 10)
    except ValueError:
        pass
    else:
        raise AssertionError("Duplicate participant names must be rejected")

    import numpy as np
    from types import SimpleNamespace

    options = []
    annotation = SimpleNamespace(itertracks=lambda **kwargs: [])

    def fake_diarizer(audio, **kwargs):
        options.append(kwargs)
        return SimpleNamespace(exclusive_speaker_diarization=annotation)

    with patch("src.diarization.get_diarizer", return_value=fake_diarizer):
        diarize(np.zeros(16000, dtype=np.float32))
        diarize(np.zeros(16000, dtype=np.float32), num_speakers=10)
        assert options == [{"min_speakers": 1, "max_speakers": 10}, {"num_speakers": 10}]
        for invalid in (0, 11, 2.5, True):
            try:
                diarize(np.zeros(16000, dtype=np.float32), num_speakers=invalid)
            except ValueError:
                pass
            else:
                raise AssertionError("Invalid participant count must be rejected")
    from src.pipeline import analyze_conversation
    from src.language import detect_switches

    switches = detect_switches([
        {"word": "predict", "start": 0, "end": 1, "language": "en", "turn": 0},
        {"word": "болжау", "start": 4, "end": 5, "language": "kk", "turn": 2},
    ])
    assert len(switches) == 1 and switches[0]["turn"] == 2
    with TemporaryDirectory() as directory:
        path = Path(directory) / "clip.wav"
        path.touch()
        def fake_transcribe(audio, **kwargs):
            word = {"word": "hello", "start": 0.1, "end": 0.5, "probability": 0.9}
            return {"transcript": "hello", "language": "en", "language_probability": 0.9,
                    "segments": [{"text": "hello", "start": 0.1, "end": 0.5, "words": [word]}]}

        with patch("src.pipeline.decode_audio", return_value=np.zeros(320000, dtype=np.float32)), \
             patch("src.pipeline.diarize", return_value=turns) as mocked_diarize, \
             patch("src.pipeline.transcribe", side_effect=fake_transcribe), \
             patch("src.pipeline.tag_words", side_effect=lambda words: [
                 {**word, "language": "en", "language_confidence": 0.9} for word in words]):
            result = analyze_conversation(path, language="en", model_mode="turbo", num_speakers=10)
            assert len(result["speakers"]) == 10
            assert result["settings"]["num_speakers"] == 10
            assert mocked_diarize.call_args.kwargs == {"num_speakers": 10}
            assert not result["events"], "Other participants' turns must not become pauses"

        import app
        with patch("app.analyze_conversation", return_value=result) as analyze:
            outputs = list(app.analyze_audio(str(path), "Auto", 700, next(iter(app.MODELS)), "10 speakers"))
            assert outputs[-1][0] == "Analysis complete."
            assert analyze.call_args.kwargs["num_speakers"] == 10
        from demo.classroom_ui import build_classroom_demo
        def fake_analyzer(*args):
            yield outputs[-1]
        demo = build_classroom_demo(fake_analyzer, app.LANGUAGES, app.MODELS)
        callbacks = {fn.api_name: fn.fn for fn in demo.fns.values() if fn.api_name}
        updates = list(callbacks["analyze_audio"](str(path), "Auto", 700, next(iter(app.MODELS)), "10 speakers", "Task"))[-1]
        import gradio as gr
        state = next(component for component in updates if isinstance(component, gr.State))
        live = updates[state]
        assert len(live["names"]) == 10
        last_name = next(component for component in updates if getattr(component, "label", "") == "Speaker J is…")
        assert updates[last_name]["visible"] is True
        last_transcript = next(component for component in updates if getattr(component, "label", "") == "Speaker J")
        assert updates[last_transcript]["value"] == "hello"
        renamed = callbacks["apply_labels"](live, *[f"Person {i}" for i in range(10)], [], None)
        assert renamed[state]["names"]["Speaker J"] == "Person 9"
    print("Ten-participant checks passed (model inference mocked).")


if __name__ == "__main__":
    main()
