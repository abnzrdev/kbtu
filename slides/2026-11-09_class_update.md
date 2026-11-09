# KBTU class update · 9 November 2026

Presentation script for approximately 5–7 minutes, followed by a short demo.
This update describes repository implementation. No new GPU run or measured
accuracy result accompanies these notes.

## Slide 1 · KBTU conversation practice prototype

Kazakh–British Translation Utility

Finding moments to review in two-person English-learning conversations

Speaker notes: We focus on pauses, fillers and English–Kazakh switches. The
teacher or learner listens before deciding whether a moment needs practice.

## Slide 2 · The learning problem

- Learners may hesitate or switch languages while searching for a phrase.
- A transcript alone makes these moments difficult to find for each speaker.
- Our prototype groups candidate moments by voice and supports human review.

Speaker notes: A pause can be natural. We treat these signals as candidates,
not proof of a mistake or a measure of someone's language ability.

## Slide 3 · Current implementation

- Pyannote separates a recording into two speaker streams of turns.
- Faster-whisper transcribes turns with word timestamps on the GPU.
- Rules identify pause/filler candidates and neighboring word evidence.
- Text language identification finds conservative English–Kazakh transitions.

Speaker notes: Diarization runs before ASR. We preserve original recording
times and stop pause analysis at speaker boundaries. Russian is a separate
language option in text identification, so Cyrillic alone does not mean Kazakh.
Source: src/diarization.py, src/asr.py, src/pipeline.py, src/events.py, src/language.py.

## Slide 4 · Classroom workflow

1. Record or upload a conversation for a speaking task.
2. Listen, name the speakers and review suggested moments.
3. Add missed moments and edit useful practice phrases.
4. Repeat the speaking activity and download class/student reports.

Speaker notes: The workflow supports human decisions and playable excerpts.
It does not automatically compare repeated recordings or score improvement.
Source: demo/CLASSROOM.md, src/classroom.py, demo/classroom_ui.py.

## Slide 5 · Progress against the weekly plan

| Planned work | Current evidence |
| --- | --- |
| Week 2: datasets | Repo documents completed server downloads |
| Week 4: ASR and WER | ASR and evaluation scripts exist; results still needed |
| Weeks 5–6: events and speakers | Pipeline implemented; real-audio validation remains |
| Week 7: bottleneck words | Neighboring surface words exist; no lemmatization |
| Weeks 8–9: ranking and drills | Editable practice phrases exist; automatic ranking/translation remain |
| Weeks 10–11: prototype and dry run | Classroom workflow exists; documented paired trial remains |

Speaker notes: The original calendar is a plan, not an experiment log. Code
completion and measured quality are different milestones. We did not train
the downloaded Kazakh checkpoint ourselves.
Source: PLAN.md, demo/README.md.

## Slide 6 · Evaluation and limitations

- Compare ASR against reference text on KSC2 Dev using WER.
- Check real paired recordings for speaker consistency and candidate errors.
- Whisper may omit fillers or translate a language switch.
- Overlapping speech and short turns remain difficult.
- Reserve KSC2 Test for the final evaluation, once.

Speaker notes: No project WER or event accuracy figure is established in this
update. The published Kazakh model result does not measure our application.
KSC2 includes Kazakh–Russian mixing, while our demo targets Kazakh–English.

## Slide 7 · Local Mac setup

Both teammates currently lack access to the university GPU server.
The new local mode runs ASR and diarization on CPU. Mac validation is pending.

With Python 3.12 installed, run in the cloned repository:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export KBTU_DEVICE=cpu
export KBTU_ASR_MODEL=small
python app.py
```

Open http://127.0.0.1:7860 on the Mac. No SSH tunnel is required.

Speaker notes: Pull these changes once shared. Start with Single speaker,
English and Baseline — small. First use downloads weights. CPU int8 does not
use Apple's Metal GPU. Smaller models can reduce accuracy. The Mac's chip
and RAM remain unconfirmed. See start_here.md for the full procedure.
Upstream: https://opennmt.net/CTranslate2/installation and
https://github.com/SYSTRAN/faster-whisper.

## Slide 8 · Today's demonstration

Two different speakers discuss machine learning for 30–60 seconds.

- A: “Today I want to explain machine learning.”
- B: “Can you give me an example?”
- A: “It can…” [pause 1–2 seconds] “…predict future results.”
- Add a natural Kazakh phrase, such as “болжау”, within an English turn.

Show the transcript, speaker names, one playable review moment, an edited
practice phrase and the downloaded report.

Speaker notes: First verify a short Single speaker / English clip locally.
For two speakers, accept community-1 terms and run `hf auth login` on the Mac.
Choose Two speakers / Auto language / Baseline — small with the 700 ms default.
CPU diarization may be slow and still needs validation on this Mac. A missing switch candidate should be recorded as a
limitation. If live inference fails, use a previously saved real recording
and report if available. Do not present a fabricated result.

## Slide 9 · Next deliverables

- Save a small paired-recording test log with timestamps of errors.
- Validate local CPU installation and short-clip inference on the Mac.
- Restore KSC2 Dev data before running WER with recorded model/settings.
- Use the evidence to decide whether automatic ranking adds useful practice.

Speaker notes: Our next milestone is a reproducible demonstration with
honest measurements. The friend setup guide now covers local Mac execution.
The clone does not recover datasets or weights held on the revoked server.

## Before class

- Confirm the Mac chip/RAM and complete the local installation.
- Confirm accepted Hugging Face model access for two-speaker mode.
- Verify single-speaker CPU inference before attempting two-speaker processing.
- Keep the recording, exported report and test notes for the presentation.
- Use `start_here.md` for the teammate handoff.
