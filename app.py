"""KBTU local web prototype. Run on the GPU server: python3 app.py."""

import logging
import os
from pathlib import Path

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
    docs = Path(__file__).resolve().parent / "demo"
    theme = gr.themes.Soft(primary_hue="blue", neutral_hue="slate", font=["system-ui", "sans-serif"])
    css = """
    .gradio-container { max-width: 1280px !important; }
    .kbtu-hero { padding: 28px 32px; border-radius: 18px; background: #132c48; color: #f1f5f9; }
    .kbtu-hero h1 { margin: 4px 0 8px; font-size: 38px; color: #fff; }
    .kbtu-hero p { margin: 6px 0; line-height: 1.6; }
    .kbtu-eyebrow { color: #a5d8ff; font-size: 13px; letter-spacing: .08em; }
    #analyze-button { min-height: 48px; }
    @media (max-width: 640px) { .kbtu-hero { padding: 20px; } .kbtu-hero h1 { font-size: 30px; } }
    """
    with gr.Blocks(title="KBTU — Conversation Analysis", theme=theme, css=css,
                   delete_cache=(3600, 3600)) as demo:
        gr.HTML('<header class="kbtu-hero"><p class="kbtu-eyebrow">ENGLISH + KAZAKH · RESEARCH PROTOTYPE</p>'
                '<h1>KBTU</h1><p>Kazakh–British Translation Utility</p>'
                '<p>Find the moments where an English learner gets stuck.</p></header>')
        with gr.Tabs():
            with gr.Tab("Analyze a recording"):
                with gr.Row():
                    with gr.Column(scale=1, min_width=300, variant="panel"):
                        gr.Markdown("### 1. Add your recording\nUpload a clip or use your microphone. Start with 30–60 seconds.")
                        audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Audio")
                        speaker_mode = gr.Radio(["Two speakers", "Single speaker (ASR only)"],
                                                value="Two speakers", label="Who is speaking?")
                        language = gr.Radio(list(LANGUAGES), value="Auto", label="Language",
                                            info="Keep Auto for English / Kazakh conversations.")
                        with gr.Accordion("Advanced settings", open=False):
                            model = gr.Dropdown(list(MODELS), value=next(iter(MODELS)), label="ASR model")
                            pause = gr.Slider(250, 2500, value=700, step=50, label="Pause threshold (ms)")
                            gr.Markdown("Automatic routes Kazakh turns to the fine-tuned model. "
                                        "Forced language applies to the whole recording.")
                        button = gr.Button("Analyze Audio", variant="primary", elem_id="analyze-button")
                        status = gr.Textbox(value="Ready. Add audio to begin.", label="Status", interactive=False)
                        gr.Markdown("Processing runs on the GPU server. The first analysis can take longer while models load.")
                    with gr.Column(scale=2, min_width=300):
                        gr.Markdown("### 2. Review your results")
                        summary = gr.Markdown("Your transcript and review candidates will appear here after analysis.")
                        with gr.Tabs():
                            with gr.Tab("Transcript"):
                                with gr.Tabs():
                                    with gr.Tab("Everyone"):
                                        transcript = gr.Textbox(label="Full transcript", lines=12, interactive=False,
                                                                placeholder="No recording analyzed yet.")
                                    with gr.Tab("Speaker A"):
                                        speaker_a = gr.Textbox(label="Speaker A", lines=12, interactive=False,
                                                              placeholder="This speaker’s transcript will appear here.")
                                    with gr.Tab("Speaker B"):
                                        speaker_b = gr.Textbox(label="Speaker B", lines=12, interactive=False,
                                                              placeholder="This speaker’s transcript will appear here.")
                                gr.Markdown("Speaker A/B identify voices, not real people.")
                            with gr.Tab("Moments to review"):
                                gr.Markdown("Pauses, spoken fillers and possible English ↔ Kazakh switches. "
                                            "Check each moment against the audio; these are candidates, not confirmed mistakes.")
                                events = gr.Dataframe(headers=["Speaker", "Time (sec)", "Type", "Evidence"],
                                                      datatype=["str", "number", "str", "str"], interactive=False)
                                gr.Markdown("No rows? No candidates were detected. Whisper may omit fillers or language switches.")
                            with gr.Tab("Details"):
                                with gr.Accordion("Word timestamps", open=True):
                                    words = gr.Dataframe(headers=["Speaker", "Word", "Start", "End", "Duration", "Probability", "Language", "LID score"],
                                                         datatype=["str", "str", "number", "number", "number", "number", "str", "number"],
                                                         interactive=False)
                                with gr.Accordion("Speaker turns and model selection", open=False):
                                    turns = gr.Dataframe(headers=["Speaker", "Start", "End", "Language", "Probability", "Mode", "ASR model"],
                                                         datatype=["str", "number", "number", "str", "number", "str", "str"], interactive=False)
                                with gr.Accordion("Bottleneck word evidence", open=False):
                                    bottlenecks = gr.Dataframe(headers=["Speaker", "Time (sec)", "Word / evidence", "Reason"],
                                                               datatype=["str", "number", "str", "str"], interactive=False)
                                with gr.Accordion("Raw Analysis JSON", open=False):
                                    raw = gr.JSON()
            with gr.Tab("What to test"):
                gr.Markdown((docs / "TESTING.md").read_text(encoding="utf-8"))
            with gr.Tab("Setup & recovery"):
                gr.Markdown((docs / "RECOVERY.md").read_text(encoding="utf-8"))
        button.click(analyze_audio, [audio, language, pause, model, speaker_mode],
                     [status, transcript, summary, speaker_a, speaker_b, words, events, bottlenecks, turns, raw],
                     concurrency_limit=1)
    return demo


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build_demo().queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1", server_port=7860, share=False, show_error=False,
    )
