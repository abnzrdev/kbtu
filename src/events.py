"""Baseline candidates from ASR words, not confirmed learner difficulties."""

import math
import unicodedata
from typing import Any

FILLERS = {"uh", "um", "umm", "uhh", "hmm"}


def detect_events(
    words: list[dict[str, Any]], pause_threshold: float = 0.7,
) -> list[dict[str, Any]]:
    """Find consecutive-word gaps in seconds and explicit English fillers."""
    if not math.isfinite(pause_threshold) or pause_threshold <= 0:
        raise ValueError("Pause threshold must be a positive finite number of seconds.")
    events = []
    for index, word in enumerate(words):
        start, end = word.get("start"), word.get("end")
        if index:
            previous = words[index - 1]
            previous_end = previous.get("end")
            if start is not None and previous_end is not None:
                gap = start - previous_end
                if gap >= pause_threshold:
                    events.append({"type": "pause", "start": previous_end,
                                   "end": start, "duration": gap,
                                   "previous_word": previous["word"].strip(),
                                   "next_word": word["word"].strip()})
        token = word["word"].strip().casefold()
        token = token.strip("".join(character for character in token
                                   if unicodedata.category(character).startswith("P")))
        if token in FILLERS:
            events.append({"type": "filler", "word": word["word"].strip(),
                           "start": start, "end": end})
    return sorted(events, key=lambda event: event["start"] if event["start"] is not None else math.inf)
