"""Explicit local CPU mode while preserving the existing CUDA default."""

import os


def inference_device() -> str:
    device = os.environ.get("KBTU_DEVICE", "cuda").lower()
    if device not in {"cpu", "cuda"}:
        raise ValueError("KBTU_DEVICE must be cpu or cuda.")
    return device


def compute_type() -> str:
    return "int8" if inference_device() == "cpu" else "float16"


def baseline_model() -> str:
    return os.environ.get("KBTU_ASR_MODEL", "turbo")
