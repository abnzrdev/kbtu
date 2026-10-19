"""Offline classroom checks: python3 scripts/check_classroom.py."""

import json
import sys
import zipfile
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.classroom import (
    add_manual_moment, create_session, export_report, practice_rows,
    rename_speakers, review_moment, update_practice,
)


def main() -> None:
    words = [{"word": "I", "start": 0.0, "end": 0.3, "speaker": "Speaker A", "turn": 0},
             {"word": "predict", "start": 2.0, "end": 2.5, "speaker": "Speaker A", "turn": 0},
             {"word": "thanks", "start": 3.0, "end": 3.5, "speaker": "Speaker B", "turn": 1}]
    analysis = {"audio": {"duration": 5.0}, "words": words,
                "speakers": {"Speaker A": {"transcript": "I predict"}, "Speaker B": {"transcript": "thanks"}},
                "events": [{"type": "pause", "speaker": "Speaker A", "turn": 0,
                            "start": 0.3, "end": 2.0, "duration": 1.7,
                            "previous_word": "I", "next_word": "predict"}]}
    session = create_session(analysis, "/private/audio.wav", "Discuss AI")
    assert practice_rows(session) == []
    assert "thanks" not in session["moments"][0]["excerpt"]
    named = rename_speakers(session, "Aruzhan", "Alex")
    assert session["names"]["Speaker A"] != "Aruzhan"
    reviewed = review_moment(named, "E001", "Useful for practice", "It can predict results.", "Try again slowly.")
    rows = practice_rows(reviewed)
    assert rows[0][1] == "Aruzhan"
    rows[0][3] = "It can predict future results."
    rows[0][4] = "Edited in the practice table."
    edited = update_practice(reviewed, rows)
    assert practice_rows(edited)[0][3] == rows[0][3]
    assert practice_rows(reviewed)[0][3] != rows[0][3]
    merged = review_moment(reviewed, "E001", "Useful for practice", "It can predict results.", "Try again slowly.", rows)
    assert practice_rows(merged)[0][3:] == rows[0][3:]
    dismissed = review_moment(edited, "E001", "Ordinary pause", "", "")
    assert practice_rows(dismissed) == []
    manual = add_manual_moment(dismissed, "Speaker B", 3.0, 4.0, "thank you")
    assert manual["moments"][-1]["id"] == "M001"
    assert manual["moments"][-1]["decision"] == "Needs review"
    for action in (
        lambda: rename_speakers(session, "Same", "same"),
        lambda: review_moment(session, "not-found", "Useful for practice", "phrase", ""),
        lambda: review_moment(session, "E001", "Useful for practice", "", ""),
        lambda: add_manual_moment(session, "Speaker C", 1, 2, "word"),
        lambda: add_manual_moment(session, "Speaker A", 4, 3, "word"),
        lambda: add_manual_moment(session, "Speaker A", 1, 6, "word"),
        lambda: add_manual_moment(session, "Speaker A", float("nan"), 2, "word"),
        lambda: update_practice(edited, []),
        lambda: update_practice(edited, [["E001", "Wrong student", "predict", "phrase", ""]]),
        lambda: update_practice(edited, [[["E001"], "Aruzhan", "predict", "phrase", ""]]),
        lambda: review_moment(session, "E001", "Useful for practice", None, ""),
        lambda: review_moment(reviewed, "E001", "Useful for practice", "Conflicting form edit.", "", rows),
    ):
        try:
            action()
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid review input must be rejected")
    assert create_session({**analysis, "events": []}, "audio.wav", "Task")["moments"] == []
    with TemporaryDirectory() as directory:
        output = export_report(edited, Path(directory))
        with zipfile.ZipFile(output) as archive:
            assert set(archive.namelist()) == {"class-report.md", "student-a.md", "student-b.md", "session.json"}
            report = archive.read("student-a.md").decode("utf-8")
            assert "Aruzhan" in report and "It can predict future results" in report
            assert "thanks" not in report
            saved = json.loads(archive.read("session.json"))
            assert "audio_path" not in saved
            assert "/private/audio.wav" not in archive.read("session.json").decode("utf-8")
        import gradio as gr
        from demo.classroom_ui import build_classroom_demo

        audio = Path(directory) / "audio.wav"
        with wave.open(str(audio), "wb") as recording:
            recording.setnchannels(1)
            recording.setsampwidth(2)
            recording.setframerate(16000)
            recording.writeframes(b"\0\0" * 80000)

        def fake_analyzer(*args):
            yield ("Starting analysis…", "", "", "", "", [], [], [], [], None)
            yield ("Analysis complete.", "I predict thanks", "Summary", "I predict", "thanks", [], [], [], [], analysis)

        demo = build_classroom_demo(fake_analyzer, {"Auto": None}, {"Automatic": "auto"})
        practice_config = next(component["props"] for component in demo.get_config_file()["components"]
                               if component["props"].get("label") == "Editable practice phrases")
        assert practice_config["static_columns"] == [0, 1, 2]
        callbacks = {function.api_name: function.fn for function in demo.fns.values() if function.api_name}
        updates = list(callbacks["analyze_audio"](str(audio), "Auto", 700, "Automatic", "Two speakers", "Discuss AI"))
        state_component = next(component for component in updates[-1] if isinstance(component, gr.State))
        assert updates[0][state_component] is None
        live = updates[-1][state_component]
        assert live["task"] == "Discuss AI"
        audio_component = next(component for component in updates[-1]
                               if isinstance(component, gr.Audio) and component.label == "Listen around this moment")
        assert updates[-1][audio_component][0] == 16000
        assert len(updates[-1][audio_component][1]) == 56000
        named_update = callbacks["apply_labels"](live, "Aruzhan", "Alex", [], "E001")
        live = named_update[state_component]
        saved_update = callbacks["save_decision"](live, "E001", "Useful for practice", "It can predict results.", "Try again.", [])
        live = saved_update[state_component]
        rows = practice_rows(live)
        rows[0][3] = "A teacher-edited phrase."
        rows[0][4] = "A practice-table note."
        merged_update = callbacks["save_decision"](live, "E001", "Useful for practice", "It can predict results.", "Try again.", rows)
        assert practice_rows(merged_update[state_component])[0][3:] == rows[0][3:]
        download = callbacks["prepare_report"](live, rows, "E001")
        assert practice_rows(download[state_component])[0][3] == "A teacher-edited phrase."
        file_component = next(component for component in download if isinstance(component, gr.File))
        exported = Path(download[file_component])
        assert zipfile.is_zipfile(exported)
        exported.unlink()
        exported.parent.rmdir()
    print("Classroom checks passed (synthetic audio only; no models or GPU).")


if __name__ == "__main__":
    main()
