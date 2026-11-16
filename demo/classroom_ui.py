"""Gradio classroom workflow; model inference remains in the reusable pipeline."""

import logging
from pathlib import Path
from uuid import uuid4

import gradio as gr
from faster_whisper.audio import decode_audio
from gradio.utils import get_upload_folder

from src.classroom import (
    DECISIONS, add_manual_moment, create_session, export_report, get_moment,
    practice_rows, rename_speakers, review_moment, update_practice,
)

LOGGER = logging.getLogger(__name__)


def checked(function, *args):
    try:
        return function(*args)
    except ValueError as error:
        raise gr.Error(str(error)) from error


def active_session(session):
    if not session:
        raise gr.Error("Analyze a recording first.")
    return session


def moment_audio(session, moment):
    """Return a short CPU-decoded excerpt; never run ASR again for playback."""
    try:
        samples = decode_audio(session["audio_path"], sampling_rate=16000)
        start = max(0, int((moment["start"] - 1.5) * 16000))
        end = min(len(samples), int((max(moment["end"], moment["start"] + 0.5) + 1.5) * 16000))
        return 16000, samples[start:end]
    except Exception as error:
        LOGGER.exception("Unable to decode review audio")
        raise gr.Error("The review audio is unavailable. Upload the recording again.") from error


def build_classroom_demo(analyzer, languages, models) -> gr.Blocks:
    docs = Path(__file__).resolve().parent
    theme = gr.themes.Soft(primary_hue="blue", neutral_hue="slate", font=["system-ui", "sans-serif"])
    css = """
    .gradio-container { max-width: 1280px !important; }
    .kbtu-hero { padding: 28px 32px; border-radius: 18px; background: #132c48; color: #f1f5f9; }
    .kbtu-hero h1 { margin: 4px 0 8px; font-size: 38px; color: white; }
    .kbtu-hero p { margin: 6px 0; line-height: 1.6; }
    .kbtu-eyebrow { color: #a5d8ff; font-size: 13px; letter-spacing: .08em; }
    #analyze-button { min-height: 48px; }
    @media (max-width: 640px) { .kbtu-hero { padding: 20px; } .kbtu-hero h1 { font-size: 30px; } }
    """
    with gr.Blocks(title="KBTU — English classroom", theme=theme, css=css, delete_cache=(3600, 3600)) as demo:
        session_state = gr.State(None)
        gr.HTML('<header class="kbtu-hero"><p class="kbtu-eyebrow">SPEAK · LISTEN · PRACTISE</p>'
                '<h1>KBTU classroom</h1><p>Kazakh–British Translation Utility</p>'
                '<p>Up to 10 voices. Long pauses. Language switches. All on your PC.</p></header>')
        summary = gr.Markdown("Choose a speaking task, record together, then review and practise selected moments.")
        with gr.Tabs(selected="record") as workflow:
            with gr.Tab("1 · Record", id="record"):
                with gr.Row():
                    with gr.Column(scale=2, min_width=300, variant="panel"):
                        task = gr.Textbox(value="Discuss how artificial intelligence can help students.",
                                          label="Today's speaking task", lines=2)
                        audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Group conversation")
                        speaker_mode = gr.Dropdown(
                            ["Auto (up to 10 speakers)", "Single speaker (ASR only)", "Two speakers"] +
                            [f"{count} speakers" for count in range(3, 11)],
                            value="Auto (up to 10 speakers)", label="Participants",
                            info="Choose the known count for better separation, or let the model estimate it.")
                        language = gr.Radio(list(languages), value="Auto", label="Language",
                                            info="Use Auto for English / Kazakh conversations.")
                        with gr.Accordion("Advanced settings", open=False):
                            model = gr.Dropdown(list(models), value=next((key for key, value in models.items() if value == "turbo"), next(iter(models))), label="ASR model")
                            pause = gr.Slider(250, 2500, value=700, step=50, label="Pause threshold (ms)")
                        analyze = gr.Button("Analyze Audio", variant="primary", elem_id="analyze-button")
                        status = gr.Textbox(value="Ready. Add a recording to begin.", label="Status", interactive=False)
                    with gr.Column(scale=1, min_width=280):
                        gr.Markdown("### A short speaking activity\n"
                                    "1. Choose or edit the teacher's task.\n"
                                    "2. Take turns talking for 2–3 minutes.\n"
                                    "3. Listen to the results and name the voices.\n"
                                    "4. Keep useful practice moments and repeat the task.\n\n"
                                    "**This is feedback, not a grade.** A pause or a Kazakh word alone does not prove difficulty.\n\n"
                                    "Audio is processed locally. Initial model downloads need internet; cached models stay on this PC. "
                                    "CPU analysis can take longer than the recording. Start with a short clip.")
                        with gr.Accordion("First-time speaker model setup", open=False):
                            gr.Markdown(
                                "1. Sign in and accept the conditions at "
                                "[pyannote community-1](https://huggingface.co/pyannote/speaker-diarization-community-1).\n"
                                "2. Create or copy a **read** token at "
                                "[Hugging Face tokens](https://huggingface.co/settings/tokens).\n"
                                "3. In PowerShell, inside this project, run:\n\n"
                                "```powershell\n.\\.venv\\Scripts\\hf.exe auth login\n```\n\n"
                                "Paste the token into the terminal prompt, then retry analysis. "
                                "Single-speaker mode works without this setup.")
            with gr.Tab("2 · Review", id="review"):
                gr.Markdown("### Match the voices, then review the moments\nListen first. Speaker letters identify voices, not people.")
                recording = gr.Audio(label="Listen to the complete recording", type="filepath", interactive=False)
                with gr.Row():
                    name_a = gr.Textbox(value="Student 1", label="Speaker A is…", max_lines=1)
                    name_b = gr.Textbox(value="Student 2", label="Speaker B is…", max_lines=1)
                    apply_names = gr.Button("Apply names")
                extra_names = {}
                with gr.Accordion("More participants (C–J)", open=False):
                    for index in range(2, 10):
                        speaker = f"Speaker {chr(65 + index)}"
                        extra_names[speaker] = gr.Textbox(value=f"Student {index + 1}", label=f"{speaker} is…",
                                                         max_lines=1, visible=False)
                with gr.Accordion("Read the transcripts", open=False):
                    with gr.Tabs():
                        with gr.Tab("Everyone"):
                            transcript = gr.Textbox(label="Full transcript", lines=8, interactive=False)
                        with gr.Tab("Speaker A"):
                            speaker_a = gr.Textbox(label="Student 1 · Speaker A", lines=8, interactive=False)
                        with gr.Tab("Speaker B"):
                            speaker_b = gr.Textbox(label="Student 2 · Speaker B", lines=8, interactive=False)
                        extra_transcripts = {}
                        for speaker in extra_names:
                            with gr.Tab(speaker):
                                extra_transcripts[speaker] = gr.Textbox(label=speaker, lines=8, interactive=False)
                review_summary = gr.Markdown("Analyze a recording to start reviewing.")
                with gr.Row():
                    with gr.Column(scale=2, min_width=300, variant="panel"):
                        selector = gr.Dropdown(choices=[], label="Choose a moment", interactive=True)
                        clip = gr.Audio(label="Listen around this moment", interactive=False)
                        evidence = gr.Textbox(label="Observation", interactive=False)
                        excerpt = gr.Textbox(label="Transcript context", lines=3, interactive=False)
                        decision = gr.Radio(DECISIONS, value="Needs review", label="Your review")
                        english = gr.Textbox(label="English phrase to practise", lines=2,
                                             info="An editable speaking prompt, not an automatic translation.")
                        note = gr.Textbox(label="Teacher / student note", lines=2)
                        save_review = gr.Button("Save review", variant="primary")
                        feedback = gr.Textbox(label="Review status", interactive=False)
                    with gr.Column(scale=1, min_width=280):
                        gr.Markdown("### Keep human judgement in charge\n"
                                    "**Useful for practice:** include it in the practice list.\n\n"
                                    "**Ordinary pause:** natural thinking or turn-taking.\n\n"
                                    "**Incorrect detection:** the model got it wrong.\n\n"
                                    "Unreviewed moments never become practice assignments.")
                        with gr.Accordion("Add a moment the model missed", open=False) as manual_panel:
                            manual_speaker = gr.Dropdown(choices=[], label="Student / voice", interactive=True)
                            with gr.Row():
                                manual_start = gr.Number(value=0, minimum=0, label="Start (seconds)")
                                manual_end = gr.Number(value=3, minimum=0, label="End (seconds)")
                            manual_phrase = gr.Textbox(label="Original word or phrase")
                            add_moment = gr.Button("Add for review")
                            gr.Markdown("Select up to 30 seconds. Manually added moments also need review.")
                with gr.Accordion("All review moments", open=False):
                    moment_table = gr.Dataframe(headers=["ID", "Student", "Time (sec)", "Observation", "Review"],
                                                datatype=["str", "str", "number", "str", "str"], interactive=False)
            with gr.Tab("3 · Practise", id="practice"):
                gr.Markdown("### Your confirmed practice list\n"
                            "Only **Useful for practice** moments appear here. Edit the **English phrase** and **Teacher note** columns, "
                            "then save. Names and original evidence are linked to the review moment.\n\n"
                            "Say each phrase aloud → use it in a new sentence → repeat today's speaking task.")
                practice_task = gr.Textbox(label="Repeat today's task", lines=2, interactive=False)
                practice = gr.Dataframe(headers=["Moment", "Student", "Original phrase", "English phrase", "Teacher note"],
                                        datatype=["str"] * 5, type="array", interactive=True, row_count=(0, "fixed"),
                                        col_count=(5, "fixed"), static_columns=[0, 1, 2], wrap=True,
                                        column_widths=[80, 140, 220, 300, 220], label="Editable practice phrases")
                with gr.Row():
                    save_practice = gr.Button("Save practice edits")
                    download = gr.Button("Prepare class & student reports", variant="primary")
                practice_status = gr.Textbox(label="Practice status", interactive=False)
                report_file = gr.File(label="Download feedback bundle (.zip)", interactive=False)
                gr.Markdown("The bundle contains the class report, one report per student, and reviewed session JSON. "
                            "Download it before leaving: there are no accounts or permanent session history.")
            with gr.Tab("Details & guides", id="details"):
                with gr.Accordion("Word timestamps", open=False):
                    words = gr.Dataframe(headers=["Speaker", "Word", "Start", "End", "Duration", "Probability", "Language", "LID score"],
                                         datatype=["str", "str", "number", "number", "number", "number", "str", "number"], interactive=False)
                with gr.Accordion("Automatic candidate events", open=False):
                    events = gr.Dataframe(headers=["Speaker", "Time (sec)", "Type", "Evidence"],
                                          datatype=["str", "number", "str", "str"], interactive=False)
                with gr.Accordion("Speaker turns and model selection", open=False):
                    turns = gr.Dataframe(headers=["Speaker", "Start", "End", "Language", "Probability", "Mode", "ASR model"],
                                         datatype=["str", "number", "number", "str", "number", "str", "str"], interactive=False)
                with gr.Accordion("Automatic word evidence", open=False):
                    bottlenecks = gr.Dataframe(headers=["Speaker", "Time (sec)", "Word / evidence", "Reason"],
                                               datatype=["str", "number", "str", "str"], interactive=False)
                with gr.Accordion("Raw Analysis JSON", open=False):
                    raw = gr.JSON()
                with gr.Tabs():
                    with gr.Tab("Classroom guide"):
                        gr.Markdown((docs / "CLASSROOM.md").read_text(encoding="utf-8"))
                    with gr.Tab("What to test"):
                        gr.Markdown((docs / "TESTING.md").read_text(encoding="utf-8"))
                    with gr.Tab("Setup & recovery"):
                        gr.Markdown((docs / "RECOVERY.md").read_text(encoding="utf-8"))

        model_outputs = [status, transcript, summary, speaker_a, speaker_b, words, events, bottlenecks, turns, raw]
        review_outputs = [session_state, moment_table, selector, practice, review_summary, recording,
                          manual_speaker, manual_panel, clip, evidence, excerpt, decision, english, note,
                          name_a, name_b, report_file, feedback, speaker_a, speaker_b, practice_task]
        review_outputs += list(extra_names.values()) + list(extra_transcripts.values())

        def refresh(session, selected=None):
            if not session:
                return {session_state: None, moment_table: [], selector: gr.update(choices=[], value=None),
                        practice: [], practice_task: "", review_summary: "Analyze a recording to start reviewing.", recording: None,
                        manual_speaker: gr.update(choices=[], value=None), manual_panel: gr.update(open=False),
                        clip: None, evidence: "", excerpt: "", decision: "Needs review", english: "", note: "",
                        name_a: "Student 1", name_b: "Student 2", report_file: None, feedback: "",
                        speaker_a: gr.update(value="", label="Student 1 · Speaker A"),
                        speaker_b: gr.update(value="", label="Student 2 · Speaker B"),
                        **{component: gr.update(value="", visible=False) for component in extra_names.values()},
                        **{component: "" for component in extra_transcripts.values()}}
            moments = session["moments"]
            selected = selected if any(moment["id"] == selected for moment in moments) else (moments[0]["id"] if moments else None)
            current = get_moment(session, selected) if selected else None
            reviewed = sum(moment["decision"] != "Needs review" for moment in moments)
            confirmed = len(practice_rows(session))
            choices = [(f'{moment["id"]} · {session["names"][moment["speaker"]]} · {moment["start"]:.1f}s · {moment["type"]}',
                        moment["id"]) for moment in moments]
            values = {session_state: session,
                      moment_table: [[moment["id"], session["names"][moment["speaker"]], moment["start"],
                                      moment["evidence"], moment["decision"]] for moment in moments],
                      selector: gr.update(choices=choices, value=selected), practice: practice_rows(session),
                      practice_task: session["task"],
                      review_summary: f"**{reviewed}/{len(moments)} reviewed · {confirmed} practice phrases.** " +
                                      ("Choose a moment and listen before deciding." if moments else
                                       "No automatic candidates. You can still add a moment manually; this is not a fluency score."),
                      recording: session["audio_path"],
                      manual_speaker: gr.update(choices=[(name, speaker) for speaker, name in session["names"].items()],
                                                value=next(iter(session["names"]), None)),
                      manual_panel: gr.update(open=not bool(moments)),
                      clip: moment_audio(session, current) if current else None,
                      evidence: current["evidence"] if current else "", excerpt: current["excerpt"] if current else "",
                      decision: current["decision"] if current else "Needs review",
                      english: current["english_phrase"] if current else "", note: current["note"] if current else "",
                      name_a: session["names"].get("Speaker A", "Student 1"),
                      name_b: session["names"].get("Speaker B", "Student 2"), report_file: None, feedback: ""}
            for speaker, component in (("Speaker A", speaker_a), ("Speaker B", speaker_b)):
                values[component] = gr.update(value=session["analysis"]["speakers"].get(speaker, {}).get("transcript", "No transcript."),
                                               label=f'{session["names"].get(speaker, speaker)} · {speaker}')
            for speaker, component in extra_names.items():
                values[component] = gr.update(value=session["names"].get(speaker, ""), visible=speaker in session["names"])
                values[extra_transcripts[speaker]] = gr.update(
                    value=session["analysis"]["speakers"].get(speaker, {}).get("transcript", "No speech assigned."),
                    label=f'{session["names"].get(speaker, speaker)} · {speaker}')
            return values

        def run_analysis(audio_path, language_mode, pause_ms, model_choice, mode, speaking_task, progress=gr.Progress()):
            if not isinstance(speaking_task, str) or len(speaking_task.strip()) > 2000:
                raise gr.Error("Keep the speaking task within 2000 characters.")
            for outputs in analyzer(audio_path, language_mode, pause_ms, model_choice, mode, progress):
                values = dict(zip(model_outputs, outputs))
                if outputs[-1] is None:
                    values.update(refresh(None))
                else:
                    session = checked(create_session, outputs[-1], audio_path, speaking_task)
                    values.update(refresh(session))
                    values[workflow] = gr.update(selected="review")
                values[practice_status] = "Review moments before preparing your practice list."
                busy = outputs[0].startswith("Starting analysis")
                values.update({component: gr.update(interactive=not busy) for component in controls})
                yield values

        def select_review(session, selected, rows):
            return refresh(checked(update_practice, active_session(session), rows), selected)

        def apply_labels(session, *inputs):
            *names, rows, selected = inputs
            session = checked(update_practice, active_session(session), rows)
            return refresh(checked(rename_speakers, session, *names), selected)

        def save_decision(session, selected, choice, phrase, teacher_note, rows):
            values = refresh(checked(review_moment, active_session(session), selected, choice, phrase, teacher_note, rows), selected)
            values[feedback] = "Review saved. Only useful moments enter the practice list."
            return values

        def add_review(session, speaker, start, end, phrase, rows):
            session = checked(update_practice, active_session(session), rows)
            updated = checked(add_manual_moment, session, speaker, start, end, phrase)
            values = refresh(updated, updated["moments"][-1]["id"])
            values[feedback] = "Manual moment added. Listen and choose a review decision."
            return values

        def save_phrases(session, rows, selected):
            values = refresh(checked(update_practice, active_session(session), rows), selected)
            values[practice_status] = "Practice edits saved. Repeat the speaking task when ready."
            return values

        def prepare_report(session, rows, selected):
            updated = checked(update_practice, active_session(session), rows)
            try:
                output = export_report(updated, Path(get_upload_folder()) / "kbtu-reports" / uuid4().hex)
            except Exception as error:
                LOGGER.exception("Unable to export classroom report")
                raise gr.Error("Could not write the report. Check server disk space and try again.") from error
            current = get_moment(updated, selected) if selected else None
            return {session_state: updated, practice: practice_rows(updated), report_file: str(output),
                    english: current["english_phrase"] if current else "", note: current["note"] if current else "",
                    practice_status: "Report ready. Download the ZIP to keep your class and individual feedback."}

        controls = [audio, task, language, model, pause, speaker_mode, analyze]
        all_outputs = list(dict.fromkeys(model_outputs + review_outputs + [workflow, practice_status] + controls))
        analysis_event = analyze.click(run_analysis, [audio, language, pause, model, speaker_mode, task], all_outputs,
                                       api_name="analyze_audio", concurrency_id="classroom", concurrency_limit=1)
        analysis_event.then(lambda: [gr.update(interactive=True) for component in controls],
                            outputs=controls, queue=False, api_name=False)
        audio.input(lambda: {**refresh(None), raw: None, summary: "New recording. Press Analyze Audio to begin.",
                             words: [], events: [], turns: [], bottlenecks: [], transcript: "", practice_status: ""},
                    outputs=list(dict.fromkeys(review_outputs + [raw, summary, words, events, turns, bottlenecks, transcript, practice_status])),
                    queue=False, api_name=False)
        selector.input(select_review, [session_state, selector, practice], review_outputs, concurrency_id="classroom")
        apply_names.click(apply_labels, [session_state, name_a, name_b, *extra_names.values(), practice, selector], review_outputs,
                          concurrency_id="classroom")
        save_review.click(save_decision, [session_state, selector, decision, english, note, practice], review_outputs,
                          concurrency_id="classroom")
        add_moment.click(add_review, [session_state, manual_speaker, manual_start, manual_end, manual_phrase, practice],
                         review_outputs, concurrency_id="classroom")
        save_practice.click(save_phrases, [session_state, practice, selector], review_outputs + [practice_status],
                            concurrency_id="classroom")
        download.click(prepare_report, [session_state, practice, selector],
                       [session_state, practice, report_file, practice_status, english, note],
                       concurrency_id="classroom")
        practice.input(lambda: (None, "Practice edits changed. Save them or prepare a fresh report."),
                       outputs=[report_file, practice_status], queue=False, api_name=False)
        for component in (decision, english, note):
            component.input(lambda: (None, "Unsaved review changes. Press Save review to apply them."),
                            outputs=[report_file, feedback], queue=False, api_name=False)
        for component in (name_a, name_b, *extra_names.values()):
            component.input(lambda: (None, "Press Apply names to use the edited student names."),
                            outputs=[report_file, feedback], queue=False, api_name=False)
    return demo
