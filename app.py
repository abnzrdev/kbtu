"""KBTU local web prototype. Run on the GPU server: python3 app.py."""

import logging
import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("MPLBACKEND", "Agg")

import gradio as gr

from src.pipeline import analyze_conversation

LANGUAGES = {"Auto": None, "English": "en", "Kazakh": "kk"}
MODELS = {"Automatic — Turbo + Kazakh fine-tune": "auto", "Whisper Turbo": "turbo",
          "Kazakh fine-tuned Turbo": "kazakh"}
LOGGER = logging.getLogger(__name__)


def error_message(error: Exception) -> str:
    detail = str(error).lower()
    if "hugging face access" in detail or "not prepared" in detail:
        return str(error)
    if any(token in detail for token in ("gated", "403", "401", "access to model")):
        return ("Diarization access denied. Accept the community-1 model terms on Hugging Face, "
                "run `.venv/bin/hf auth login` with a read token, then retry.")
    if "out of memory" in detail or "out_of_memory" in detail:
        return "GPU out of memory. Check nvidia-smi for other jobs; retry on an available GPU."
    if any(token in detail for token in ("cuda", "cudnn", "cublas")):
        return "CUDA failed. Check the active environment and CUDA/cuDNN libraries; see the terminal."
    return ("Analysis failed. Check the server terminal for details. Verify model access, "
            "available disk space and that the audio is a valid WAV, MP3, M4A or FLAC.")


def event_evidence(event: dict) -> str:
    if event["type"] == "pause":
        return f'{event["duration"]:.2f}s gap: {event["previous_word"]} → {event["next_word"]}'
    if event["type"] == "language_switch":
        return (f'{event["from_language"]} → {event["to_language"]}: '
                f'{event["previous_word"]} → {event["next_word"]}')
    return event["word"]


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
            pause_threshold=pause_ms / 1000, diarization_enabled=speaker_mode == "Two speakers",
            progress=lambda message: progress(None, desc=message),
        )
        speakers = result["speakers"]
        summary = (f'Audio: {result["audio"]["duration"]:.1f}s · '
                   f'Processing: {result["processing_seconds"]:.1f}s · '
                   f'{len(speakers)} speaker groups · {len(result["words"])} words · '
                   f'{len(result["events"])} event candidates')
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
    with gr.Blocks(title="KBTU — Conversation Analysis", delete_cache=(3600, 3600)) as demo:
        gr.Markdown("# KBTU\n### Kazakh–British Translation Utility\n"
                    "Find the moments where an English learner gets stuck.\n\n"
                    "**Conversation prototype** · Two speakers · English / Kazakh\n\n"
                    "Audio → diarization → ASR + word timestamps → pause / filler / language-switch candidates → per-speaker evidence")
        with gr.Row():
            with gr.Column(scale=1):
                audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Conversation audio")
                gr.Markdown("Upload WAV, MP3, M4A or FLAC. Start with a short two-person clip.")
                speaker_mode = gr.Radio(["Two speakers", "Single speaker (ASR only)"],
                                        value="Two speakers", label="Recording")
                model = gr.Dropdown(list(MODELS), value=next(iter(MODELS)), label="ASR model")
                language = gr.Radio(list(LANGUAGES), value="Auto", label="Language mode")
                pause = gr.Slider(250, 2500, value=700, step=50, label="Pause threshold (ms)")
                button = gr.Button("Analyze Audio", variant="primary")
                gr.Markdown("Automatic selects the Kazakh model for Kazakh turns and stock Turbo otherwise. "
                            "Forced language applies to every turn; use Auto for conversations with both languages.")
            with gr.Column(scale=2):
                status = gr.Textbox(value="Ready. Models load on first use.", label="Status", interactive=False)
                summary = gr.Textbox(label="Analysis summary", interactive=False)
                with gr.Tabs():
                    with gr.Tab("Full transcript"):
                        transcript = gr.Textbox(label="Chronological transcript", lines=12, interactive=False)
                    with gr.Tab("Speaker A"):
                        speaker_a = gr.Textbox(label="Speaker A transcript", lines=12, interactive=False)
                    with gr.Tab("Speaker B"):
                        speaker_b = gr.Textbox(label="Speaker B transcript", lines=12, interactive=False)
        gr.Markdown("## Possible bottleneck events\n"
                    "Candidates for human review, not confirmed errors. Speaker letters identify voices, not people. "
                    "Whisper can omit fillers or translate a language switch; text language labels are uncertain, especially on short words.")
        events = gr.Dataframe(headers=["Speaker", "Time (sec)", "Type", "Evidence"],
                              datatype=["str", "number", "str", "str"], interactive=False)
        bottlenecks = gr.Dataframe(headers=["Speaker", "Time (sec)", "Word / evidence", "Reason"],
                                   datatype=["str", "number", "str", "str"], interactive=False,
                                   label="Bottleneck word candidates (surface forms, not ranked)")
        with gr.Accordion("Speaker turns and ASR routing", open=False):
            turns = gr.Dataframe(headers=["Speaker", "Start", "End", "Language", "Probability", "Mode", "ASR model"],
                                 datatype=["str", "number", "number", "str", "number", "str", "str"], interactive=False)
        with gr.Accordion("Word timestamps and text language labels", open=False):
            words = gr.Dataframe(headers=["Speaker", "Word", "Start", "End", "Duration", "Probability", "Language", "LID score"],
                                 datatype=["str", "str", "number", "number", "number", "number", "str", "number"],
                                 interactive=False)
        with gr.Accordion("Raw Analysis JSON", open=False):
            raw = gr.JSON()
        with gr.Accordion("System and model access", open=False):
            gr.Markdown("**CUDA · ASR float16 · localhost only**\n\n"
                        "Two-speaker mode requires accepted access to "
                        "[pyannote community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) "
                        "and a server-side Hugging Face read token (`hf auth login` or `HF_TOKEN`). "
                        "Single speaker mode works without that token. Audio stays on this server.")
        button.click(analyze_audio, [audio, language, pause, model, speaker_mode],
                     [status, transcript, summary, speaker_a, speaker_b, words, events, bottlenecks, turns, raw],
                     concurrency_limit=1)
    return demo


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build_demo().queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1", server_port=7860, share=False, show_error=False,
    )
