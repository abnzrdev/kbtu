# What should I test?

For classroom review and report checks, follow [CLASSROOM.md](CLASSROOM.md).
Start with short recordings. Use **1 · Record**, add audio, choose the
number of speakers, and press **Analyze Audio**. Review the transcript first,
then **2 · Review**. Timing and model information live under **Details & guides**.

## 1. English speech and a deliberate pause

**Settings:** Single speaker (ASR only) · English · default advanced settings.

Record this, leaving 1–2 seconds of silence after “umm”:

> Hello. Today I want to explain machine learning. Umm… machine learning can predict different results.

Check:

- The transcript broadly matches your recording.
- A pause candidate appears near the deliberate gap.
- Word timestamps in **Details & guides** match playback approximately.
- A filler appears only if Whisper actually transcribes “umm”. Missing fillers
  are a known limitation, not proof that your recording failed.

## 2. Kazakh model comparison

**Settings:** Single speaker (ASR only) · Kazakh.

Record:

> Сәлем! Бүгін мен машиналық оқыту туралы айтқым келеді. Машиналық оқыту болашақ нәтижелерді болжауға көмектеседі.

Analyze the same file twice: choose **Whisper Turbo**, then **Kazakh fine-tuned
Turbo** under Advanced settings. Save/copy each transcript before the next run.
Compare missing, wrong and invented words. Check the selected model under
**Details & guides → Speaker turns and model selection**. One recording is not a WER benchmark.

## 3. Two people taking turns

**Settings:** Two speakers · English or Auto.

- Person 1: “Today I want to explain machine learning.”
- Person 2: “Can you give me an example?”
- Person 1: “Yes. It can…” **[pause for 1–2 seconds]** “…predict future results.”

Check Speaker A and Speaker B tabs. Each person's words should stay with the
same letter when they return. The pause inside Person 1's final turn should be
a candidate. Person 2's speaking time must not become a pause for Person 1.
Letters are assigned by voice order, not by your names. Use genuinely different
speakers; changing your own voice is not a reliable diarization test.

## 4. English ↔ Kazakh switch candidates

**Settings:** Single speaker for one voice, Two speakers for two voices · Auto.

Record naturally:

> I think machine learning can… болжау… future results.

Check whether the transcript preserves both languages. If it does, look for
switch candidates and inspect word language labels in **Details**. This is an
experimental text detector: short or ambiguous words can remain unknown, and
Whisper may translate or omit the Kazakh word. A missing candidate is useful
feedback; it does not prove that no switch happened. Russian words must not be
automatically treated as Kazakh.

## 5. Silence and hallucinations

Reuse the same 1–2 minute English recording used in Trial 1. Keep its original
language mode and pause threshold; select Single speaker if it has one voice.
Listen to the ending and compare it with the final transcript lines. Note any
unspoken sentences, repetition or missing speech. The decoding settings reduce
some failure modes but do not guarantee hallucination-free output.

## 6. Basic interface checks

- Press Analyze Audio without input: it should ask you to add audio.
- Try a valid WAV, MP3, M4A or FLAC upload and, separately, microphone recording.
- If the microphone is unavailable, record on your laptop and upload the file.
- Open the page on a narrow window: controls and results should stack cleanly.
- Change the pause threshold in Advanced settings and analyze the same clip
  again. Higher thresholds should produce fewer or equal pause candidates.

## Keep a small test log

| Recording | Settings | What worked | Incorrect / missing output | Audio time |
| --- | --- | --- | --- | --- |
| Example: two-speaker-01 | Two speakers, Auto, 700 ms | A/B stayed consistent | Kazakh word translated | 00:18 |

Save your recordings, notes and any copied Raw Analysis JSON on your laptop
before losing server access. Results are replaced by the next analysis and
are not a permanent session history. Test clips are for application checks;
do not use KSC2 Test or run training as part of this checklist.
