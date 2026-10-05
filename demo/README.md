# Demo / classroom sessions

Small two-speaker English-learning conversations for **end-to-end MVP tests**.

Not for ASR training. Public corpora (KSC2, SpeechOcean762, L2-ARCTIC) stay on `/home/abe/datasets`.

## What to put here

- Two people talking (in person or a Google Meet export).
- First MVP: **exactly two speakers**.
- Formats: `.wav`, `.mp3`, `.flac`, `.m4a` — audio is gitignored; keep files on `shk` (or a shared disk), not in git.

Suggested layout on `shk`:

```
/home/abe/datasets/demo/
  meet-001.wav
  meet-002.wav
```

or copy a couple of files into this folder locally when testing.

## Pipeline (when implemented)

```
audio → pyannote (2 speakers) → faster-whisper → pause/filler → kk↔en switch → per-speaker bottlenecks
```
