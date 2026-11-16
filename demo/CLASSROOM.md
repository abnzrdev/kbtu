# KBTU English-class activity

Use this for a **group-speaking activity with up to 10 participants**. This is not a grade.
The models suggest observations; the teacher and students decide what is useful.

## 1 · Record

Edit **Today's speaking task**, for example:

> Discuss whether artificial intelligence helps students learn. Give one example and respond to your partner.

Students take turns for 2–3 minutes. Choose the known participant count or
**Auto (up to 10 speakers)**, **Auto** language and the default baseline model.
The Windows launcher runs multilingual Whisper small on CPU with int8 weights.
Upload a
recording or use the microphone, then press **Analyze Audio**. Inputs are locked
while analysis runs so a new file cannot be mixed into the current session.

## 2 · Review

The app opens Review when analysis completes:

1. Listen to the recording and check the transcript.
2. Enter the students' names for Speaker A–J and press **Apply names**.
   Expand **More participants (C–J)** for additional names.
   Naming is a human decision, not automatic identification.
3. Select a moment. Its audio excerpt includes about 1.5 seconds of surrounding
   context, and its transcript excerpt stays with the same speaker.
4. Choose **Useful for practice**, **Ordinary pause**, **Incorrect detection**,
   or leave it as **Needs review**. Add a note and edit the English phrase.
5. Press **Save review** before moving on. Only useful moments enter practice.

The initial English phrases are simple speaking scaffolds such as “Let me think
for a moment.” They are **not translations or model-generated corrections**.
The teacher can replace them with an appropriate English alternative.

If no candidates appear, or a model missed a moment, expand **Add a moment the
model missed**. Choose the student, enter original recording start/end times
(up to 30 seconds), and enter the original word or phrase. Add it, listen, and
review it normally. No candidates does not mean fluent or error-free speech.

## 3 · Practise

The practice table contains confirmed items only. Edit its **English phrase**
and **Teacher note** columns; names, original phrases and moment IDs stay linked
to the evidence. Use Apply names in Review for name changes. To remove an item,
change its review decision instead of deleting a practice row.

Practice edits are saved when you press **Save practice edits**, prepare a
report, or perform another review action. Review-form changes need **Save review**;
name edits need **Apply names**. Changing those fields invalidates an older report
download so you can prepare a fresh one.

If the same phrase or note was changed in both views, the app asks you to save
the practice table first rather than silently choosing one edit over the other.

For each student:

1. Say the confirmed English phrase aloud.
2. Use it in a new sentence.
3. Repeat the same speaking task in their own words.

The app does not score improvement or automatically compare repeat recordings.
Save the first report, then analyze the next recording as a new session.

## Download and keep feedback

Press **Prepare class & student reports**, then download the ZIP. It contains:

- `class-report.md`: the task, transcripts, review decisions and practice phrases.
- `student-a.md` through `student-j.md`: individual feedback for the speakers present.
- `session.json`: original analysis plus names, manual moments and human reviews.

Audio and its private local path are excluded. Unicode names and transcripts
are preserved. The ZIP uses fixed filenames, not user-supplied names.

Session state is isolated per browser session and held in memory. There is no
database or permanent history. Download before refreshing or leaving. Generated
reports and playback snippets use Gradio's temporary cache and its hourly cleanup;
keep your own recordings and reports on your laptop. A session's expired audio
must be uploaded again for playback. No credentials or reports are committed.

## Before a class demonstration

- Run `python3 scripts/check_classroom.py` for GPU-free review/report checks.
- Analyze a short group recording and assign the detected student names.
- Add one manual moment even if automatic candidates are absent.
- Confirm it, edit the practice phrase, and download/open the ZIP.
- Mark it Ordinary pause and verify it disappears from practice.
- Start another recording and verify old reviews and report links clear.

Use [TESTING.md](TESTING.md) for ASR and speaker tests, and
[../README.md](../README.md) for local Windows startup. The older
[RECOVERY.md](RECOVERY.md) covers the previous server and SSH setup.
