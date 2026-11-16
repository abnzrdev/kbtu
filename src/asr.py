"""Reusable CUDA faster-whisper transcription with original audio timestamps."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.runtime import baseline_model, compute_type, inference_device

if TYPE_CHECKING:
    import numpy as np


@lru_cache(maxsize=2)
def get_model(model_name: str = "turbo") -> Any:
    """Load on the explicitly selected device; default remains CUDA."""
    import ctranslate2

    device = inference_device()
    if device == "cuda" and ctranslate2.get_cuda_device_count() < 1:
        raise RuntimeError("CUDA is unavailable. Check nvidia-smi and the active environment.")
    from faster_whisper import WhisperModel

    selected = baseline_model() if model_name == "turbo" else model_name
    return WhisperModel(selected, device=device, compute_type=compute_type())


def transcribe(
    audio_path: str | Path | np.ndarray,
    *,
    language: str | None = None,
    vad_filter: bool = True,
    model_name: str = "turbo",
    condition_on_previous_text: bool = True,
    hallucination_silence_threshold: float | None = None,
) -> dict[str, Any]:
    """Return timed transcription; callers choose VAD and hallucination settings."""
    if isinstance(audio_path, (str, Path)):
        path = Path(audio_path)
        if not path.is_file():
            raise ValueError("Audio file is missing. Upload or record it again.")
        audio = str(path)
    else:
        if audio_path.ndim != 1 or not audio_path.size:
            raise ValueError("Audio samples must be nonempty mono audio at 16 kHz.")
        audio = audio_path
    if language not in (None, "en", "kk"):
        raise ValueError("Language must be auto, en or kk.")
    segments, info = get_model(model_name).transcribe(
        audio, language=language, word_timestamps=True, vad_filter=vad_filter,
        beam_size=1 if inference_device() == "cpu" else 5,
        condition_on_previous_text=condition_on_previous_text,
        hallucination_silence_threshold=hallucination_silence_threshold,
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
                             "avg_logprob": getattr(segment, "avg_logprob", None),
                             "no_speech_prob": getattr(segment, "no_speech_prob", None),
                             "compression_ratio": getattr(segment, "compression_ratio", None),
                             "temperature": getattr(segment, "temperature", None),
                             "words": segment_words})
    return {
        "language": info.language,
        "language_probability": getattr(info, "language_probability", None),
        "duration": getattr(info, "duration", None),
        "transcript": "".join(segment["text"] for segment in segment_data).strip(),
        "segments": segment_data,
        "words": words,
    }
