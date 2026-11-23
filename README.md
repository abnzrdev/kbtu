# KBTU

## Local Windows demo (up to 10 participants)

Run `powershell -ExecutionPolicy Bypass -File .\start_local.ps1`, then open
http://127.0.0.1:7860. The launcher uses CPU int8 with multilingual Whisper
`small` and greedy decoding for this 16 GB AMD PC. Set `KBTU_ASR_MODEL=base`
before starting if you prefer speed over accuracy. No GPU server is required.

Upload or record a group conversation. Choose automatic counting (1–10 voices)
or the known participant count, then analyze. Review each speaker's transcript,
long-pause candidates and English/Kazakh switch candidates, assign names A–J,
listen to evidence, and export class and individual reports. Names are manual;
voice labels are specific to each recording. Language switches are also checked
across a speaker's turns; another person's speech is never counted as their pause.

Before the first multi-speaker analysis, accept the conditions for
[pyannote community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)
and run `.venv/Scripts/hf.exe auth login`. Never paste a token into the app or
commit one. Initial weight downloads need internet; inference runs on this PC.
Single-speaker mode does not require pyannote access. CPU speed and ten-person
accuracy still require measurement on real recordings; overlapping voices,
short turns and the smaller ASR model can reduce accuracy.

Local validation on the Ryzen 5 5600H: a 7.16-second synthetic English clip
transcribed correctly, produced one speaker and a 2.65-second pause candidate.
Initial direct analysis took 23.56 seconds including model loading; repeat
analysis through the live app took 3.79 seconds. All four offline checks pass.
This is a smoke test, not an accuracy benchmark for ten real participants.

## Public audio evaluation and submission report

- [One-page PDF](output/pdf/kbtu-evaluation.pdf) and [editable HTML](output/report/kbtu-evaluation.html).
- [Per-clip predictions](output/report/public-audio-predictions.csv) and [complete benchmark results](output/report/public-audio-results.json).

The local Whisper small / CPU int8 baseline was evaluated on 40 fixed public
recordings: 20 English clips from [LibriSpeech dev-clean](https://huggingface.co/datasets/openslr/librispeech_asr)
and 20 human-recorded Kazakh clips from [ISSAI KazNERD_H](https://huggingface.co/datasets/issai/KazNERD_H).
The sample contains 601 reference words and 260.91 seconds of audio.
Measured WER is **4.39% English**, **87.85% Kazakh**, and **34.11% combined**.
ASR processing took 102.28 seconds, excluding model loading and diarization.
LibriSpeech is distributed under CC BY 4.0; the KazNERD_H dataset card lists MIT.
The source dataset, revision, row, transcript and audio hash are saved with each result.

The report separately includes **6.85% Kazakh WER as a team-reported result
for the project model**. That figure is user-supplied and is not a measurement
from the saved Whisper-small benchmark. Its reference transcripts and model
checkpoint have not been supplied. No combined score is calculated across
the project result and the local baseline.

To reproduce the baseline in PowerShell after local setup:

```powershell
$env:KBTU_DEVICE = "cpu"
$env:KBTU_ASR_MODEL = "small"
.venv/Scripts/python.exe scripts/eval_public.py --check
.venv/Scripts/python.exe scripts/eval_public.py
```

The script selects clips before inference and saves downloaded audio under
`data/public-eval/`, the selection manifest under `manifests/`, and fresh results
under `results/public-eval.json`. These runtime directories remain outside Git.

Offline checks: `.venv/Scripts/python.exe scripts/check_participants.py`,
`scripts/check_pipeline.py`, `scripts/check_classroom.py`, and `scripts/check_trial.py`
(run each with the same interpreter). The older project notes below describe
the previous two-person GPU setup.

**Kazakh–British Translation Utility.** Group NLP project.

Learners do not fail on every word. In a two-person English-learning conversation, the person who is stuck leaves a **long pause**, a **filler**, or a **switch into Kazakh**. The MVP transcribes the session, splits speakers, and lists those bottlenecks **per speaker**.

The final prototype is tested on a two-person conversation, including recordings that may come from Google Meet.

```
audio
  → speaker diarization (2 speakers)
  → faster-whisper (text + word times + VAD)
  → pause / filler
  → English ↔ Kazakh switch
  → bottlenecks grouped by speaker
```

MVP events only: **speaker**, **long pause**, **filler**, **English ↔ Kazakh switch**. No pronunciation-error detection yet.

Diarization: `pyannote/speaker-diarization-community-1`. ASR: **faster-whisper** on `shk` GPUs. Kazakh ASR may later be adapted on KSC2 Train; compare with WER on Dev; score Test once.

## This machine vs `shk`

| | Laptop | `shk` (`ssh shk`) |
|---|---|---|
| This repo | yes | clone it there too |
| Datasets | no | `/home/abe/datasets` |
| GPUs | no | two NVIDIA A10 |

`shk` is `192.168.124.26`, user `abe`. You have to be on that LAN.

## Data on `shk` (already downloaded)

Week 02 pull finished 2026-09-28. **Do not redownload.**

```
/home/abe/datasets/issai-ksc2/extracted/ISSAI_KSC2/{Train,Dev,Test}   79 GB
/home/abe/datasets/speechocean762                                    615 MB
/home/abe/datasets/l2-arctic                                         7.1 GB (still zip)
/home/abe/datasets/issai-english/ISSAI_CV_330.tar.gz                 30 GB (still tar)
```

| Split / set | Use |
|-------------|-----|
| KSC2 Train | Kazakh ASR training / adaptation |
| KSC2 Dev | Development and WER comparison |
| KSC2 Test | Final eval only, once |
| SpeechOcean762, L2-ARCTIC | Learner-English experiments |
| `classroom/` or `demo/` | Small two-speaker sessions for **end-to-end** tests, not ASR training |

Large-scale classroom annotation is dropped. A few self-recorded two-speaker sessions are still required to test the app.

```bash
ssh shk
cd ~/kbtu
python3 scripts/status.py
```

Download scripts live in `scripts/`. Run them only if a folder is missing.

## Datasets on another machine

The essential backup excludes the large research datasets. Their source pages are:

| Local folder | Dataset source |
| --- | --- |
| `issai-ksc2` | [ISSAI Kazakh Speech Corpus 2](https://huggingface.co/datasets/issai/Kazakh_Speech_Corpus_2) |
| `issai-english` | [ISSAI Multilingual Speech Dataset](https://huggingface.co/datasets/issai/Multilingual_Speech_Dataset) — `ISSAI_CV_330.tar.gz` |
| `speechocean762` | [SpeechOcean762](https://huggingface.co/datasets/mispeech/speechocean762) |
| `l2-arctic` | [L2-ARCTIC v5.0 mirror](https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0) |

You can copy the existing datasets later, or use `scripts/download.py ksc2`
and `scripts/download.py extra` on the replacement machine if the datasets
are missing. The download helpers write to `~/datasets`; do not run them
again on `shk`, where the datasets already exist. Keep the folder layout
shown above and the KSC2 `extracted/ISSAI_KSC2/{Train,Dev,Test}` subfolders.

To use copied datasets in another location:

```bash
export KBTU_DATA="/path/to/datasets"
python3 scripts/status.py
```

The app can analyze uploaded audio without these research corpora.
Follow [the recovery guide](demo/RECOVERY.md) for dependencies, model weights,
Hugging Face access, and GPU setup. Source availability can change; the links
are references for later recovery, not a backup of the data itself.

## Docs

- [Start after cloning](start_here.md) — local Mac setup and first shared test.
- [Presentation script](slides/2026-11-09_class_update.md) — slide content and demo checklist.

- [English-class activity](demo/CLASSROOM.md) — pair recording, named speakers, playable human review, editable practice phrases and downloadable student reports.

- [Manual test checklist](demo/TESTING.md) — English, Kazakh, two speakers, pauses and switch candidates.
- [Server recovery](demo/RECOVERY.md) — launch commands and what Git does / does not preserve.

- [Conversation web prototype](demo/README.md) — localhost Gradio through SSH; two-speaker diarization, Turbo/Kazakh-adapted ASR, timestamps and speaker-grouped event candidates. Pyannote requires accepted Hugging Face access; mixed-language quality still needs manual validation.

- [PLAN.md](PLAN.md) — MVP architecture and remaining weeks
- [DATASETS.md](DATASETS.md) — sources, splits, citations
- `slides/` — class decks

## License

Code in this repo: MIT. The corpora keep their own licenses. KSC2 is CC BY 4.0 — cite the Interspeech 2022 paper if we use it.
