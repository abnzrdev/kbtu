"""Human-reviewed classroom feedback. Speaker IDs and ASR output stay immutable."""

import html
import json
import math
import re
import zipfile
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

DECISIONS = ["Needs review", "Useful for practice", "Ordinary pause", "Incorrect detection"]
PROMPTS = {"pause": "Let me think for a moment.", "filler": "What I mean is…",
           "language_switch": "The English word I’m looking for is…", "manual": "I’d like to explain…"}


def event_evidence(event: dict) -> str:
    """Describe evidence without declaring a learner mistake."""
    if event["type"] == "pause":
        return f'{event["duration"]:.2f}s gap: {event["previous_word"]} → {event["next_word"]}'
    if event["type"] == "language_switch":
        return (f'{event["from_language"]} → {event["to_language"]}: '
                f'{event["previous_word"]} → {event["next_word"]}')
    return event.get("word", "Manually selected moment")


def _text(value: str, label: str, limit: int, required: bool = False) -> str:
    if value is None:
        value = ""
    if not isinstance(value, str):
        raise ValueError(f"{label} must be text.")
    value = value.strip()
    if len(value) > limit or (required and not value):
        raise ValueError(f"{label} must contain {'1' if required else '0'}–{limit} characters.")
    return value


def get_moment(session: dict, moment_id: str) -> dict:
    """Resolve stable IDs rather than relying on a table's displayed row order."""
    for moment in session["moments"]:
        if moment["id"] == moment_id:
            return moment
    raise ValueError("Choose a moment from the current session.")


def _excerpt(analysis: dict, speaker: str, start: float, end: float, turn=None) -> str:
    return " ".join(word["word"].strip() for word in analysis["words"]
                    if word["speaker"] == speaker and word.get("start") is not None
                    and start - 3 <= word["start"] <= end + 3
                    and (turn is None or word.get("turn") == turn))


def create_session(analysis: dict, audio_path: str, task: str) -> dict:
    """Create independent review state, including the zero-candidate case."""
    session = {"analysis": deepcopy(analysis), "audio_path": str(audio_path),
               "task": _text(task, "Speaking task", 2000) or "Open conversation",
               "created_at": datetime.now(timezone.utc).isoformat(),
               "names": {speaker: f"Student {index + 1}" for index, speaker in enumerate(analysis["speakers"])},
               "moments": []}
    for index, event in enumerate(analysis["events"], 1):
        if event.get("start") is None or event.get("end") is None:
            continue
        session["moments"].append({"id": f"E{index:03d}", "speaker": event["speaker"],
                                   "start": event["start"], "end": event["end"], "type": event["type"],
                                   "evidence": event_evidence(event),
                                   "excerpt": _excerpt(analysis, event["speaker"], event["start"], event["end"], event.get("turn")),
                                   "phrase": event.get("next_word") or event.get("word") or event.get("previous_word", ""),
                                   "english_phrase": PROMPTS.get(event["type"], PROMPTS["manual"]),
                                   "decision": "Needs review", "note": ""})
    return session


def rename_speakers(session: dict, name_a: str, name_b: str) -> dict:
    """Rename display labels without reassigning anyone's speech or evidence."""
    updated = deepcopy(session)
    for speaker, name in zip(("Speaker A", "Speaker B"), (name_a, name_b)):
        if speaker in updated["names"]:
            name = _text(name, "Student name", 60, required=True)
            if "\n" in name or "\r" in name:
                raise ValueError("Student names must fit on one line.")
            updated["names"][speaker] = name
    names = list(updated["names"].values())
    if len({name.casefold() for name in names}) != len(names):
        raise ValueError("Use distinct student names so feedback stays identifiable.")
    return updated


def review_moment(session: dict, moment_id: str, decision: str, english_phrase: str, note: str,
                  rows: list[list] | None = None) -> dict:
    """Merge independent editors without overwriting newer practice edits."""
    if decision not in DECISIONS:
        raise ValueError("Choose a valid review decision.")
    original = get_moment(session, moment_id)
    updated = update_practice(session, rows) if rows is not None else deepcopy(session)
    moment = get_moment(updated, moment_id)
    for key, incoming, label, limit in (("english_phrase", english_phrase, "English practice phrase", 1000),
                                        ("note", note, "Teacher note", 2000)):
        incoming = _text(incoming, label, limit)
        if incoming == original[key]:
            incoming = moment[key]
        elif moment[key] != original[key] and incoming != moment[key]:
            raise ValueError("The same phrase or note was edited in both views. Save practice edits first, then edit the Review form.")
        moment[key] = _text(incoming, label, limit, key == "english_phrase" and decision == "Useful for practice")
    moment["decision"] = decision
    return updated


def add_manual_moment(session: dict, speaker: str, start: float, end: float, phrase: str) -> dict:
    """Capture a missed moment; it still requires human confirmation."""
    if speaker not in session["names"]:
        raise ValueError("Choose a speaker present in this recording.")
    if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in (start, end)):
        raise ValueError("Enter finite start and end times in seconds.")
    if not 0 <= start < end <= session["analysis"]["audio"]["duration"] or end - start > 30:
        raise ValueError("Select a moment inside the recording, with end after start and at most 30 seconds long.")
    phrase = _text(phrase, "Original word or phrase", 1000, required=True)
    updated = deepcopy(session)
    count = sum(moment["type"] == "manual" for moment in updated["moments"]) + 1
    updated["moments"].append({"id": f"M{count:03d}", "speaker": speaker, "start": start, "end": end,
                               "type": "manual", "evidence": "Teacher/student selected this moment",
                               "excerpt": _excerpt(session["analysis"], speaker, start, end),
                               "phrase": phrase, "english_phrase": PROMPTS["manual"],
                               "decision": "Needs review", "note": ""})
    return updated


def practice_rows(session: dict) -> list[list[str]]:
    """Return confirmed phrases with stable moment IDs for safe editing."""
    return [[moment["id"], session["names"][moment["speaker"]], moment["phrase"],
             moment["english_phrase"], moment["note"]]
            for moment in session["moments"] if moment["decision"] == "Useful for practice"]


def update_practice(session: dict, rows: list[list]) -> dict:
    """Accept phrase/note edits; reject reassignment, duplicate IDs or lost rows."""
    expected = {row[0]: row for row in practice_rows(session)}
    rows = rows if rows is not None else []
    if not isinstance(rows, list) or len(rows) != len(expected):
        raise ValueError("Keep all practice rows; change a moment's review decision to remove it.")
    updated = deepcopy(session)
    seen = set()
    for row in rows:
        if (not isinstance(row, (list, tuple)) or len(row) != 5 or not isinstance(row[0], str)
                or row[0] not in expected or row[0] in seen or list(row[:3]) != expected[row[0]][:3]):
            raise ValueError("Only English phrase and teacher note are editable; use Apply names to rename students.")
        seen.add(row[0])
        moment = get_moment(updated, row[0])
        moment["english_phrase"] = _text(row[3], "English practice phrase", 1000, required=True)
        moment["note"] = _text(row[4], "Teacher note", 2000)
    return updated


def _markdown(text: str) -> str:
    return re.sub(r"([\\`*_{}\[\]()#+.!|>~-])", r"\\\1", html.escape(str(text), quote=False)).replace("\n", " ")


def _report(session: dict, speaker: str | None = None) -> str:
    lines = ["# KBTU classroom feedback", "", f"Speaking task: {_markdown(session['task'])}",
             f"Created: {session['created_at']}", "",
             "Candidates are observations for human review, not scores or confirmed learner mistakes.",
             "English suggestions are editable speaking prompts, not automatic translations.", ""]
    for speaker_id, name in session["names"].items():
        if speaker is not None and speaker_id != speaker:
            continue
        lines.extend([f"## {_markdown(name)} ({speaker_id})", "", "### Transcript", "",
                      _markdown(session["analysis"]["speakers"][speaker_id]["transcript"]), "", "### Reviewed moments", ""])
        moments = [moment for moment in session["moments"] if moment["speaker"] == speaker_id]
        if not moments:
            lines.append("No moments selected. This does not establish fluency or absence of difficulty.")
        for moment in moments:
            lines.append(f"- {moment['start']:.2f}s · {_markdown(moment['type'])} · {_markdown(moment['decision'])}: {_markdown(moment['evidence'])}")
            if moment["note"]:
                lines.append(f"  Teacher note: {_markdown(moment['note'])}")
        lines.extend(["", "### Practice phrases", ""])
        useful = [moment for moment in moments if moment["decision"] == "Useful for practice"]
        if not useful:
            lines.append("No confirmed practice phrases yet.")
        for moment in useful:
            lines.append(f"- {_markdown(moment['phrase'])} → {_markdown(moment['english_phrase'])}")
        lines.extend(["", "Say each phrase aloud, then repeat the original speaking task in your own words.", ""])
    return "\n".join(lines)


def export_report(session: dict, directory: Path) -> Path:
    """Write a class report, individual feedback and portable JSON, without audio paths."""
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "kbtu-classroom-report.zip"
    temporary = output.with_suffix(".tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("class-report.md", _report(session))
        for speaker in session["names"]:
            archive.writestr(f"student-{speaker[-1].lower()}.md", _report(session, speaker))
        archive.writestr("session.json", json.dumps({key: value for key, value in session.items() if key != "audio_path"},
                                                    ensure_ascii=False, indent=2))
    temporary.replace(output)
    return output
