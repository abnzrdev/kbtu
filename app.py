"""KBTU local classroom app. On Windows run start_local.ps1."""

import logging
import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("MPLBACKEND", "Agg")

import gradio as gr

from src.classroom import event_evidence
from src.pipeline import analyze_conversation

LANGUAGES = {"Auto": None, "English": "en", "Kazakh": "kk"}
MODELS = {"Automatic — Turbo + Kazakh fine-tune": "auto", "Whisper Turbo": "turbo",
          "Kazakh fine-tuned Turbo": "kazakh"}
if os.environ.get("KBTU_ASR_MODEL", "turbo") != "turbo":
    MODELS = {f"Baseline — {os.environ['KBTU_ASR_MODEL']}": "turbo",
              "Automatic — baseline + Kazakh fine-tune": "auto",
              "Kazakh fine-tuned Turbo": "kazakh"}
LOGGER = logging.getLogger(__name__)


def error_message(error: Exception) -> str:
    detail = str(error).lower()
    if "hugging face access" in detail or "not prepared" in detail:
        return str(error)
    if any(token in detail for token in ("gated", "403", "401", "access to model")):
        return ("Diarization access denied. Accept the community-1 model terms on Hugging Face, "
                "run `hf auth login` in the local environment with a read token, then retry.")
    if "out of memory" in detail or "out_of_memory" in detail:
        return "GPU out of memory. Check nvidia-smi for other jobs; retry on an available GPU."
    if any(token in detail for token in ("cuda", "cudnn", "cublas")):
        return "CUDA failed. Check the active environment and CUDA/cuDNN libraries; see the terminal."
    return ("Analysis failed. Check the server terminal for details. Verify model access, "
            "available disk space and that the audio is a valid WAV, MP3, M4A or FLAC.")


def analyze_audio(audio_path, language_mode, pause_ms, model_choice, speaker_mode, progress=gr.Progress()):
    """Render the reusable conversation pipeline; detailed errors stay in terminal."""
    empty = ("", "", "", "", [], [], [], [], None)
    if not audio_path:
        yield ("Please upload or record audio first.", *empty)
        return
    yield ("Starting analysis… models are cached after first load.", *empty)
    try:
        result = analyze_conversation(
            audio_path, language=LANGUAGES[language_mode], model_mode=MODELS[model_choice],
            pause_threshold=pause_ms / 1000, diarization_enabled=speaker_mode != "Single speaker (ASR only)",
            num_speakers=(2 if speaker_mode == "Two speakers" else
                          int(speaker_mode.split()[0]) if speaker_mode.split()[0].isdigit() else None),
            progress=lambda message: progress(None, desc=message),
        )
        speakers = result["speakers"]
        summary = (f'**{result["audio"]["duration"]:.1f}s audio** · '
                   f'{result["processing_seconds"]:.1f}s processing · '
                   f'{len(speakers)} speaker group(s) · {len(result["words"])} words · '
                   f'**{len(result["events"])} candidates to review**')
        speaker_texts = [speakers.get(name, {}).get("transcript", "No transcript for this speaker.")
                         for name in ("Speaker A", "Speaker B")]
        word_rows = [[word["speaker"], word["word"].strip(), word["start"], word["end"],
                      word["end"] - word["start"] if word["start"] is not None and word["end"] is not None else None,
                      word["probability"], word["language"] or "unknown", word["language_confidence"]]
                     for word in result["words"]]
        event_rows = [[event["speaker"], event["start"], event["type"].replace("_", " ").upper() + " candidate",
                       event_evidence(event)] for event in result["events"]]
        bottleneck_rows = [[item["speaker"], item["time"], item["word"], item["reason"]]
                           for item in result["bottleneck_words"]]
        turn_rows = [[name, turn["start"], turn["end"], turn["language"], turn["language_probability"],
                      turn["language_mode"], "Kazakh fine-tune" if turn["model"] != "turbo" else "Turbo"]
                     for name, group in speakers.items() for turn in group["turns"]]
        turn_rows.sort(key=lambda row: row[1])
        status = "Analysis complete." if result["words"] else "Analysis complete. No speech words detected."
        yield (status, result["transcript"], summary, *speaker_texts,
               word_rows, event_rows, bottleneck_rows, turn_rows, result)
    except Exception as error:
        LOGGER.exception("Conversation analysis failed")
        yield (error_message(error), *empty)


def build_demo() -> gr.Blocks:
    from demo.classroom_ui import build_classroom_demo

    return build_classroom_demo(analyze_audio, LANGUAGES, MODELS)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build_demo().queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1", server_port=7860, share=False, show_error=False,
    )
