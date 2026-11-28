# KBTU technical documentation

KBTU (Kazakh–British Translation Utility) analyzes recorded English and Kazakh classroom conversations. Teachers listen to candidate moments, decide which are useful, and turn those moments into speaking exercises. The app runs locally through Gradio.

## Run locally

On Windows, open PowerShell in the repository and run:

```powershell
powershell -ExecutionPolicy Bypass -File .\start_local.ps1
```

The launcher uses Python 3.12 and `uv` to prepare the environment, then starts the app at [127.0.0.1:7860](http://127.0.0.1:7860). By default it runs Whisper Small on CPU with INT8 inference. First use can download model weights.

For a group recording, request access to [pyannote Community-1](https://huggingface.co/pyannote/speaker-diarization-community-1), then sign in from the app's environment:

```powershell
.\.venv\Scripts\hf.exe auth login
.\.venv\Scripts\hf.exe auth whoami
```

Restart the app after signing in. The account must have access to the gated model. Use **Single speaker (ASR only)** when speaker separation is unnecessary or access is pending. Keep the token in the Hugging Face credential store or the process environment.

## Audio pipeline

| Stage | Implementation | Output |
| --- | --- | --- |
| Decode | Faster Whisper decodes the recording to 16 kHz audio. | Samples and duration |
| Separate speakers | Pyannote Community-1 returns exclusive speaker turns. Auto mode supports up to ten speakers, and a known participant count can be supplied. | Recording-local labels such as Speaker A |
| Transcribe | Faster Whisper transcribes each turn with voice activity filtering and word timestamps. Timestamps are shifted to the full recording's timeline. | Speaker transcripts, segments, and words |
| Find candidates | The event detector checks gaps within turns. Lingua tags words in English, Kazakh, or Russian, and the pipeline checks for language switches across each speaker's words. | Timestamped evidence for review |
| Review and export | The teacher can play excerpts, assign names, add a missed moment, record decisions, and edit practice phrases. | Class and student reports |

Pause detection runs within a speaker turn so time spent listening to another participant is excluded. Exclusive diarization assigns one speaker at a time, so overlapping speech and very short turns can reduce attribution quality. Speaker labels identify voice groups within one recording. The teacher assigns student names.

### Model selection

The baseline option uses `KBTU_ASR_MODEL`. The Windows launcher defaults to `small`, while a direct launch defaults to `turbo` and CUDA. CPU uses INT8 with beam size 1. CUDA uses FP16 with beam size 5.

Automatic model selection can route Kazakh turns to a separate CTranslate2 checkpoint. Prepare it with [scripts/prepare_models.py](../scripts/prepare_models.py) before selecting that mode. Select the baseline option when the checkpoint is unavailable.

### Repository map

| Path | Responsibility |
| --- | --- |
| [app.py](../app.py) | Gradio launcher, analysis callback, and error handling |
| [demo/classroom_ui.py](../demo/classroom_ui.py) | Recording controls, transcript review, practice, and export |
| [src/pipeline.py](../src/pipeline.py) | Reusable `analyze_conversation()` entry point and model routing |
| [src/asr.py](../src/asr.py), [src/diarization.py](../src/diarization.py) | Transcription and speaker separation |
| [src/events.py](../src/events.py), [src/language.py](../src/language.py) | Pause candidates and word-level language evidence |
| [src/classroom.py](../src/classroom.py) | Review session, practice list, and report generation |

## Review data and exports

The analysis result includes the full transcript, speaker groups, segments, words, candidate events, processing time, and model settings. Start and end times are expressed in seconds from the start of the recording. Candidate events require human review. Only moments marked **Useful for practice** enter the practice list.

The export is a ZIP containing `class-report.md`, a Markdown report for each speaker, and `session.json`. It excludes the audio file and its local path. Reports can still contain assigned names, transcript excerpts, and teacher notes. Handle them as classroom records.

## Evaluation and verification

The saved public baseline covers 20 LibriSpeech English clips and 20 KazNERD_H Kazakh clips. Whisper Small on CPU INT8 measured **4.39% English WER**, **87.85% Kazakh WER**, and **34.11% combined WER**. ASR took 102.28 seconds for 260.91 seconds of audio, excluding model loading and diarization. The separate **6.85% Kazakh WER** in the defense slides is a team-reported result for the project model. The saved benchmark does not reproduce that figure or measure speaker separation.

Run the repository's existing checks and validate the saved benchmark inputs:

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python scripts/check_participants.py
& $python scripts/check_pipeline.py
& $python scripts/check_classroom.py
& $python scripts/check_trial.py
& $python scripts/eval_public.py --check
```

To rerun inference for the public benchmark, use `scripts/eval_public.py` without `--check` and set `KBTU_DEVICE=cpu` and `KBTU_ASR_MODEL=small` in the shell environment first. For an interactive walkthrough, follow the [manual test checklist](../demo/TESTING.md). See the [evaluation report](../output/pdf/kbtu-evaluation.pdf) and [defense slides](../slides/kbtu-defense-slides.pdf) for the corresponding project artifacts.
