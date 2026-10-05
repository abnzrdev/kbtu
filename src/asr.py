"""Reusable CUDA faster-whisper transcription with original audio timestamps."""

from functools import lru_cache
from pathlib import Path
from typing import Any


@lru_cache(maxsize=1)
def get_model(model_name: str = "turbo") -> Any:
    """Load once on CUDA; failed loads remain retryable and never use CPU."""
    import ctranslate2

    if ctranslate2.get_cuda_device_count() < 1:
        raise RuntimeError("CUDA is unavailable. Check nvidia-smi and the active environment.")
    from faster_whisper import WhisperModel

    return WhisperModel(model_name, device="cuda", compute_type="float16")


def transcribe(
    audio_path: str | Path,
    *,
    language: str | None = None,
    vad_filter: bool = True,
    model_name: str = "turbo",
) -> dict[str, Any]:
    """Return transcript, segments and words; evaluation chooses VAD separately."""
    path = Path(audio_path)
    if not path.is_file():
        raise ValueError("Audio file is missing. Upload or record it again.")
    if language not in (None, "en", "kk"):
        raise ValueError("Language must be auto, en or kk.")
    segments, info = get_model(model_name).transcribe(
        str(path), language=language, word_timestamps=True, vad_filter=vad_filter,
        beam_size=5,
    )
    segment_data = []
    words = []
    for segment in segments:
        segment_words = [
            {"word": word.word, "start": word.start, "end": word.end,
             "probability": getattr(word, "probability", None)}
            for word in segment.words or []
        ]
        words.extend(segment_words)
        segment_data.append({"id": segment.id, "start": segment.start,
                             "end": segment.end, "text": segment.text,
                             "words": segment_words})
    return {
        "language": info.language,
        "language_probability": getattr(info, "language_probability", None),
        "duration": getattr(info, "duration", None),
        "transcript": "".join(segment["text"] for segment in segment_data).strip(),
        "segments": segment_data,
        "words": words,
    }
