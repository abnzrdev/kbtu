"""Conservative text language labels and English/Kazakh switch candidates."""

from functools import lru_cache


@lru_cache(maxsize=1)
def get_detector():
    """Include Russian so Cyrillic is not automatically classified as Kazakh."""
    from lingua import Language, LanguageDetectorBuilder

    return LanguageDetectorBuilder.from_languages(
        Language.ENGLISH, Language.KAZAKH, Language.RUSSIAN,
    ).build()


def tag_words(words: list[dict]) -> list[dict]:
    """Tag ASR tokens; short/ambiguous tokens remain unknown rather than forced."""
    tagged = []
    detector = get_detector()
    for word in words:
        token = "".join(character for character in word["word"] if character.isalpha())
        language, confidence = None, None
        if len(token) >= 3:
            scores = detector.compute_language_confidence_values(token)
            if scores:
                confidence = scores[0].value
                if confidence >= 0.8 and (len(scores) == 1 or confidence - scores[1].value >= 0.2):
                    language = scores[0].language.iso_code_639_1.name.lower()
        tagged.append({**word, "language": language, "language_confidence": confidence})
    return tagged


def detect_switches(words: list[dict]) -> list[dict]:
    """Find adjacent confidently tagged en/kk changes; do not bridge unknowns."""
    events = []
    for previous, word in zip(words, words[1:]):
        if {previous.get("language"), word.get("language")} == {"en", "kk"}:
            events.append({"type": "language_switch", "start": word["start"], "end": word["end"],
                           "turn": word.get("turn"),
                           "from_language": previous["language"], "to_language": word["language"],
                           "previous_word": previous["word"].strip(), "next_word": word["word"].strip()})
    return events
