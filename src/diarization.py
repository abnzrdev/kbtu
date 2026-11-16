"""Local pyannote diarization for up to ten voices using exclusive turns."""

import os
from functools import lru_cache
from typing import Any

from src.runtime import inference_device

MODEL = "pyannote/speaker-diarization-community-1"
os.environ.setdefault("PYANNOTE_METRICS_ENABLED", "0")


@lru_cache(maxsize=1)
def get_diarizer() -> Any:
    """Load the agreed gated model on the explicitly selected device."""
    from huggingface_hub import get_token

    token = get_token()
    if not token:
        raise RuntimeError(
            f"Diarization needs Hugging Face access: accept https://huggingface.co/{MODEL}, "
            "then run `hf auth login` in your environment or set HF_TOKEN and restart. "
            "Single speaker mode works without this token."
        )
    import torch
    from pyannote.audio import Pipeline

    device = inference_device()
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable for diarization; CPU fallback is disabled.")
    pipeline = Pipeline.from_pretrained(MODEL, token=token)
    pipeline.segmentation_batch_size = 4
    pipeline.embedding_batch_size = 4
    pipeline.to(torch.device(device))
    return pipeline


def merge_turns(turns: list[dict]) -> list[dict]:
    """Merge uninterrupted same-speaker regions, preserving intervening silence."""
    merged = []
    labels = {}
    for turn in sorted(turns, key=lambda item: item["start"]):
        if turn["end"] <= turn["start"]:
            continue
        label = labels.setdefault(turn["speaker"], f"Speaker {chr(65 + len(labels))}")
        if merged and merged[-1]["speaker"] == label:
            merged[-1]["end"] = max(merged[-1]["end"], turn["end"])
        else:
            merged.append({"speaker": label, "start": float(turn["start"]), "end": float(turn["end"])})
    return merged


def diarize(samples: Any, num_speakers: int | None = None) -> list[dict]:
    """Diarize decoded mono 16 kHz samples; names identify voices, not people."""
    if num_speakers is not None and (type(num_speakers) is not int or not 1 <= num_speakers <= 10):
        raise ValueError("Participant count must be an integer from 1 to 10.")
    import torch

    options = {"num_speakers": num_speakers} if num_speakers is not None else {"min_speakers": 1, "max_speakers": 10}
    try:
        output = get_diarizer()({"waveform": torch.from_numpy(samples.copy()).unsqueeze(0),
                                 "sample_rate": 16000}, **options)
    finally:
        if inference_device() == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
    annotation = output.exclusive_speaker_diarization
    return merge_turns([{"speaker": speaker, "start": turn.start, "end": turn.end}
                        for turn, _, speaker in annotation.itertracks(yield_label=True)])
