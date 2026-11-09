# Plan

KBTU = Kazakh–British Translation Utility.

A two-speaker English-learning conversation (in person or Google Meet) goes in. The prototype says **who is struggling** and **what the bottleneck was**: a long pause, a filler, or a switch into Kazakh.

Public datasets are already on `shk`. Do not redownload them. The calendar below
is the original schedule, not a record of completed evaluations.

Current implementation: the conversation web prototype now connects two-speaker
pyannote diarization to per-turn ASR, conservative text language-switch candidates,
and speaker-grouped event/word evidence. It can select a downloaded KSC2-adapted
Turbo checkpoint. Real diarization requires accepted model access and a server-side
HF token; speaker and mixed-language quality must be checked on demo conversations.
No ranking, drills, training or final Test evaluation is implemented by this update.

The classroom layer now supports a teacher-provided speaking task, human speaker
naming, playable candidate/manual moments, explicit review decisions, editable
practice phrases and downloadable class/student reports. It does not generate
translations, score students or rank mistakes. Repeated speaking is a guided
activity; recordings are not automatically compared. See `demo/CLASSROOM.md`.

Large-scale classroom annotation is dropped. A **small** self-recorded two-speaker set (`classroom/` or `demo/`) is still required to test the actual application. It is not used to train ASR.

## MVP architecture

```
audio
  → speaker diarization (exactly two speakers)
  → ASR with word timestamps (faster-whisper)
  → pause / filler detection
  → English ↔ Kazakh code-switch detection
  → bottleneck extraction
  → results grouped by speaker
```

Immediate MVP detects only:

1. speaker
2. long pause
3. filler
4. English ↔ Kazakh switch

Do **not** attempt full pronunciation-error detection yet.

## Calendar

### Repository progress review · 9 November 2026

The original weekly labels below are historical scheduling targets. The code
already implements ASR, pause/filler candidates, two-speaker diarization,
language-switch candidates and neighboring surface-word evidence (Weeks 4–7).
The classroom interface also supports human review, editable practice phrases
and report exports. These implementation milestones do not establish accuracy.

The next work is a documented paired-recording dry run, saved error examples,
and KSC2 Dev WER results with recorded settings. Lemmatization, automatic
ranking and translated drills remain unimplemented. Keep final Test evaluation
for the final stage. See [today's class notes](slides/2026-11-09_class_update.md)
and [teammate setup](start_here.md).

### First interactive trial

Before the full pipeline, test one uploaded/recorded clip through Gradio →
CUDA faster-whisper Turbo → word timestamps → pause/filler candidates.
Use a 700 ms default pause threshold in this trial. No diarization or
code-switch detection yet. Keep KSC2 Dev WER separate, with VAD off by
default; application transcription enables VAD. See `demo/README.md`.

| Week | Title | Status |
|------|--------|--------|
| 01 | Scope: pause, Kazakh switch, said badly | Done |
| 02 | Pull public datasets onto `/home/abe/datasets` | **Done. Do not redownload.** |
| 03 | Large-scale classroom labels | **Dropped.** Keep a few two-speaker demo sessions instead. |
| 04 | ASR + WER on public splits | In progress / next code |
| 05 | Pause and filler from word times | Next |
| 06 | Diarization + code-switch + speaker-grouped output | **Current target** |
| 07 | Bottleneck words per speaker (pause / filler / switch neighbors) | After MVP events work |
| 08 | Rank a short practice list | Later |
| 09 | kk–en drills (OPUS / Tatoeba / KazParC) | Later |
| 10 | End-to-end prototype on demo audio | Later |
| 11 | Two-person / Meet dry run | Later |
| 12 | Final numbers: KSC2 **Test** once; qualitative demo | Later |
| 13 | Report and demo | Later |

## Components

### Speaker diarization

First MVP assumes **exactly two speakers**.

Model: [`pyannote/speaker-diarization-community-1`](https://huggingface.co/pyannote/speaker-diarization-community-1).

Output: time ranges labeled Speaker A / Speaker B. Later stages run **per speaker**, not on the mixed file as a whole.

### ASR (faster-whisper)

Use **faster-whisper**, not vanilla Whisper, because the MVP needs:

- word timestamps
- VAD
- GPU inference on `shk`
- multilingual transcription (English and Kazakh in one conversation)

Kazakh quality: start from a multilingual Whisper checkpoint via faster-whisper. If Dev WER is weak, adapt on KSC2 **Train**, compare on **Dev**, score **Test** only once.

English learner experiments: SpeechOcean762 and L2-ARCTIC. These stay **separate** from the two-speaker demo; they do not replace diarization.

### Pause and filler

From word timestamps (and VAD gaps):

- **Long pause:** silence between words above a threshold (start around 300 ms; tune on demo audio).
- **Filler:** small lexicon (`uh`, `um`, `эм`, `ээ`, `мм`, …).

No extra large-scale labels. Spot-check demo sessions by ear.

### Code-switch (English ↔ Kazakh)

Tag tokens as English or Kazakh. A switch is a language change in that speaker’s turn.

KSC2 contains Kazakh–**Russian** mixing. Do not treat that as Kazakh–English. LID sanity-check: KSC2 Dev should tag as Kazakh; SpeechOcean762 as English. Real kk↔en switches are judged on **demo** conversations.

### Bottleneck extraction (after the four events)

A bottleneck word is a lemma next to a pause, filler, or switch for that speaker. Ranking and drills come after the MVP events are reliable.

## Data roles

| Data | Role |
|------|------|
| KSC2 **Train** | Kazakh ASR training / adaptation only |
| KSC2 **Dev** | Development, model comparison, WER |
| KSC2 **Test** | Final evaluation **once** |
| SpeechOcean762 | Learner-English experiments |
| L2-ARCTIC | Learner-English experiments (unpack when needed) |
| `classroom/` or `demo/` | Two-person conversations (including Meet recordings). **End-to-end test only.** Not large-scale ASR training |

KSC2 is already paired (`id.flac` + `id.txt`). Build manifests; do not rebuild the corpus.

## Eval vs application

- **ASR accuracy:** WER against gold text on KSC2 Dev (and Test once). Optional WER on learner-English sets.
- **Application:** run the full pipeline on a two-speaker demo file and inspect speaker-grouped events. There is no large annotated classroom gold set for pause/switch F1.

## Conceptual MVP output

```
Speaker A:
- transcript
- pause events
- filler events
- Kazakh switches
- bottleneck words

Speaker B:
- transcript
- pause events
- filler events
- Kazakh switches
- bottleneck words
```

## Rules

- Do not redownload public datasets.
- Train on KSC2 Train. Tune and compare on Dev. Touch Test once.
- Two speakers in the first MVP. Diarize before ASR.
- faster-whisper for timestamps, VAD, GPU, multilingual decode.
- Demo sessions test the product. Public corpora train and score ASR.
- No pronunciation scoring in this MVP.
- Say in the report that KSC2 mixing is kk–ru, while the app looks for kk–en.
