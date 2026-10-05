"""Trial 1 browser UI. Run manually on shk: python3 app.py."""

import logging
import os
from time import perf_counter

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr

from src.asr import get_model, transcribe
from src.events import detect_events

LANGUAGES = {"Auto": None, "English": "en", "Kazakh": "kk"}
LOGGER = logging.getLogger(__name__)


def error_message(error: Exception, stage: str) -> str:
    detail = str(error).lower()
    if "out of memory" in detail or "out_of_memory" in detail:
        return "GPU out of memory. Check nvidia-smi for other jobs; retry with a shorter clip."
    if any(token in detail for token in ("cuda", "cudnn", "cublas")):
        return "CUDA inference failed. Check the GPU and CUDA/cuDNN libraries in this environment."
    if stage == "loading":
        return "Model load failed. Check the terminal, model cache, disk space and Hugging Face access."
    return "Audio processing failed. Try a valid WAV, MP3, M4A or FLAC file; see the terminal for details."


def analyze_audio(audio_path: str | None, language_mode: str, pause_ms: float):
    """Stream status updates and render reusable pipeline results."""
    empty = ("", "", [], [], None)
    if not audio_path:
        yield ("Please upload or record audio first.", *empty)
        return
    started = perf_counter()
    stage = "loading"
    yield ("Loading model (cached after the first successful load)...", *empty)
    try:
        get_model()
        stage = "processing"
        yield ("Processing audio on CUDA...", *empty)
        result = transcribe(audio_path, language=LANGUAGES[language_mode], vad_filter=True)
        events = detect_events(result["words"], pause_threshold=pause_ms / 1000)
        elapsed = perf_counter() - started
        probability = result["language_probability"]
        duration = result["duration"]
        language = {"en": "English", "kk": "Kazakh"}.get(result["language"], result["language"])
        metadata = (
            f"Language: {language} | Language probability: "
            f"{f'{probability:.2f}' if probability is not None else 'unavailable'} | "
            f"Audio duration: {f'{duration:.2f} sec' if duration is not None else 'unavailable'} | "
            f"Processing time: {elapsed:.2f} sec (includes first model load)"
        )
        word_rows = []
        for word in result["words"]:
            start, end = word["start"], word["end"]
            word_rows.append([word["word"].strip(), start, end,
                              end - start if start is not None and end is not None else None,
                              word["probability"]])
        event_rows = [
            [event["start"], "PAUSE candidate" if event["type"] == "pause" else "FILLER",
             f'{event["duration"]:.2f} sec gap before "{event["next_word"]}"'
             if event["type"] == "pause" else event["word"]]
            for event in events
        ]
        raw = {**result, "events": events, "audio": {"duration": duration},
               "settings": {"model": "turbo", "device": "cuda", "compute_type": "float16",
                            "language": LANGUAGES[language_mode], "vad_filter": True,
                            "pause_threshold_seconds": pause_ms / 1000},
               "processing_seconds": elapsed}
        status = "Transcription complete." if result["words"] else "Transcription complete. No words detected."
        yield (status, result["transcript"], metadata, word_rows, event_rows, raw)
    except Exception as error:
        LOGGER.exception("Trial analysis failed during %s", stage)
        yield (error_message(error, stage), *empty)


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="KBTU — First Trial", delete_cache=(3600, 3600)) as demo:
        gr.Markdown("# KBTU\n### Kazakh–British Translation Utility\n"
                    "Find the moments where an English learner gets stuck.\n\n"
                    "**FIRST TRIAL** — Speaker diarization and code-switch detection are coming next.\n\n"
                    "Audio → ASR → timestamps → pauses/fillers → later: speaker + language switches")
        with gr.Row():
            with gr.Column():
                audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Audio")
                gr.Markdown("Upload WAV, MP3, M4A or FLAC, or record a short clip.")
                gr.Textbox(value="Whisper Turbo", label="Model", interactive=False)
                language = gr.Radio(list(LANGUAGES), value="Auto", label="Language mode")
                pause = gr.Slider(250, 2500, value=700, step=50, label="Pause threshold (ms)")
                button = gr.Button("Analyze Audio", variant="primary")
            with gr.Column():
                status = gr.Textbox(value="Ready. Model loads on first analysis.", label="Status", interactive=False)
                transcript = gr.Textbox(label="Transcript", lines=8, interactive=False)
                metadata = gr.Textbox(label="Audio and language", interactive=False)
        words = gr.Dataframe(headers=["Word", "Start (sec)", "End (sec)", "Duration (sec)", "Probability"],
                             datatype=["str", "number", "number", "number", "number"], interactive=False,
                             label="Word timestamps")
        gr.Markdown("## Possible Bottleneck Events\nCandidates only: gaps do not confirm difficulty. "
                    "Whisper may omit fillers; only transcribed lexicon matches are reported.")
        events = gr.Dataframe(headers=["Time (sec)", "Type", "Evidence"],
                              datatype=["number", "str", "str"], interactive=False)
        with gr.Accordion("Raw Analysis JSON", open=False):
            raw = gr.JSON()
        with gr.Accordion("System", open=False):
            gr.Markdown("Configured device: **CUDA** | Model: **turbo** | Compute type: **float16**\n\n"
                        "CUDA is checked on first analysis; no CPU fallback.")
        button.click(analyze_audio, [audio, language, pause],
                     [status, transcript, metadata, words, events, raw], concurrency_limit=1)
    return demo


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build_demo().queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1", server_port=7860, share=False, show_error=False,
    )
