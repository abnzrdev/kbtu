# KBTU conversation web prototype

The app now provides a **Record → Review → Practise** classroom workflow.
Students can be named after listening; review moments have playable excerpts,
human decisions and editable speaking prompts. Missed moments can be added
manually, and a ZIP export contains class and individual student feedback.
See [the classroom guide](CLASSROOM.md) for the complete activity.

- [What to test](TESTING.md) — six short manual checks and expected behavior.
- [Setup and recovery](RECOVERY.md) — reopen the app or restore it on another GPU server.

The test and recovery guides are available under **Details & guides** in the
web app. Advanced model controls stay collapsed on the Record screen.

The current app runs diarization first, transcribes uninterrupted speaker turns,
and shows speaker transcripts, original word timestamps, pause/filler candidates,
conservative English ↔ Kazakh switch candidates and neighboring word evidence.
The interface and audio processing stay on `127.0.0.1:7860`, accessed via SSH.

## Current setup

Python 3.12 is used on the server. Reuse `.venv`:

```bash
cd ~/kbtu
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 scripts/prepare_models.py
```

The preparation script downloads only model weights (not datasets), pins
`shyngys879/kazakh-whisper-large-v3-turbo` to revision
`dafae810c95496f66184605824be5a0a971d3c09`, and converts it to float16
CTranslate2 under ignored `models/`. Source and revision are recorded there.
This is an existing Kazakh fine-tune on KSC2 and other Kazakh corpora, not
training performed by this project. Preparation translates newer tokenizer
metadata into the Transformers 4 format in a temporary directory; original
downloaded weights and tokenizer vocabulary are preserved.
Its published WER is not a measured result for our application.
See the [model card](https://huggingface.co/shyngys879/kazakh-whisper-large-v3-turbo).

For two-speaker mode, first accept the terms at
[pyannote community-1](https://huggingface.co/pyannote/speaker-diarization-community-1),
then authenticate **on the server** with a Hugging Face read token:

```bash
.venv/bin/hf auth login
```

Do not put tokens in Git or chat. Model access must be granted to that account.
Without access, the app gives an explicit error; Single speaker (ASR only)
remains usable. No substitute speaker labels are invented on access failure.

```bash
python3 scripts/check_trial.py
python3 scripts/check_pipeline.py
CUDA_VISIBLE_DEVICES=1 python3 app.py
```

Select an available GPU using `nvidia-smi`; GPU 1 was less occupied during setup.
This installs Python CUDA runtime dependencies for PyTorch within the virtual
environment; it does not modify the server's NVIDIA driver or system CUDA.
If torchcodec warns about missing FFmpeg, audio is still decoded using PyAV and
passed directly to pyannote as a waveform. No torchcodec file decoding is used.

On Windows, keep a separate terminal open:

```powershell
ssh -L 7860:127.0.0.1:7860 shk
```

Open **http://127.0.0.1:7860**. Without the alias, replace `shk` with
`abe@192.168.124.26` on the university network.

## Model choices and limitations

- Automatic: detect the language of each uninterrupted turn with stock Turbo;
  use the Kazakh model for Kazakh turns, Turbo otherwise. Short turns can be
  misclassified. Force English/Kazakh for controlled comparisons.
- Whisper Turbo: the original multilingual baseline.
- Kazakh fine-tuned: always use KSC2 weights; English/mixed accuracy is unverified.
- Diarization uses exactly two speakers and exclusive turns for alignment.
  Overlapping speakers are approximated, not independently transcribed.
  Segmentation and embedding batches are capped at 4. Unused PyTorch GPU cache
  is released after diarization so faster-whisper can load on the same GPU.
- Word timestamps are shifted back to the original recording. A speaker change
  ends pause analysis, so the other speaker's speech is not counted as silence.
- Text language ID uses Lingua with English, Kazakh **and Russian**, so Cyrillic
  does not automatically mean Kazakh. Only adjacent en/kk tokens with sufficient
  scores produce switch candidates. Unknown/short tokens break the chain.
  These scores are not calibrated probabilities; ASR translation or missing
  words can hide switches. Human validation on mixed conversation is required.
- Fillers are unchanged: only tokens actually emitted by Whisper are detected.
  Bottleneck words are surface-form evidence, not lemmas or ranked exercises.
- Trial 1.1 anti-hallucination settings and segment diagnostics remain enabled.
  No phrase deletion or blacklist is applied. KSC2 evaluation remains separate.

For a manual end-to-end test, record two people taking turns in English and
Kazakh, with a deliberate pause inside one turn. Check Speaker A/B, timestamps,
candidate events and the Raw Analysis JSON. Speaker letters identify voices,
not real identities. Do not use KSC2 Test or run a large evaluation for this check.

## Original Trial 1 instructions (historical)

One uploaded or recorded clip → CUDA faster-whisper Turbo → transcript and
word timestamps → pause/filler candidates. Speaker diarization and English ↔
Kazakh code-switch detection come next. The final architecture remains unchanged.

## Environment setup (run manually on the GPU server)

Terminal 1 — Remote GPU server:

```bash
ssh shk
cd ~/kbtu
hostname
python3 --version
nvidia-smi
```

Expected host: `univer-gpu6`, user `abe`, two NVIDIA A10 GPUs. Check available
GPU memory and existing jobs before inference. No project `.venv` was present
in the inspected checkout. Reuse an existing project environment if you have
one; otherwise create it:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m pip check
python3 -c "import gradio, faster_whisper, ctranslate2; print('Gradio:', gradio.__version__); print('CUDA devices:', ctranslate2.get_cuda_device_count()); print('CUDA compute types:', ctranslate2.get_supported_compute_types('cuda'))"
python3 -c "import ctypes; ctypes.CDLL('libcublas.so.12'); ctypes.CDLL('libcudnn.so.9'); print('CUDA libraries load')"
python3 scripts/check_trial.py
```

These checks do not download a model or run transcription. A positive CUDA
device count and `float16` support are required; inference is the final check
that the complete GPU stack works. Current faster-whisper/CTranslate2 requires
CUDA 12 cuBLAS and cuDNN 9: [upstream GPU requirements](https://github.com/SYSTRAN/faster-whisper#gpu).
Do not install drivers or system CUDA packages automatically. If libraries are
missing, ask the server administrator which existing CUDA modules/environment
to use. `nvidia-smi` alone does not prove cuDNN is available.

## Launch and connect

Terminal 1 — Remote GPU server (keep it open):

```bash
cd ~/kbtu
source .venv/bin/activate
python3 app.py
```

Gradio prints `http://127.0.0.1:7860`. It binds only to `127.0.0.1`, with
`share=False`. No public endpoint, firewall rules or SSH configuration changes.
Stop it with Ctrl+C.

Terminal 2 — Local Windows laptop, PowerShell or Windows Terminal:

```powershell
ssh -L 7860:127.0.0.1:7860 shk
```

Keep this terminal open too. If Windows has no `shk` alias, use the address
already documented in the repository (requires the university LAN or an
existing route to it):

```powershell
ssh -L 7860:127.0.0.1:7860 abe@192.168.124.26
```

Browser on the laptop:

```text
http://127.0.0.1:7860
```

Traffic: laptop localhost:7860 → SSH → shk localhost:7860 → Gradio app.
The browser runs on the laptop; the model and audio processing run on `shk`.
Upload WAV, MP3, M4A or FLAC, or allow microphone access to record in the
browser. If microphone permission fails, record locally and upload the file.

The model loads lazily on the first Analyze Audio click and is reused. The
first run may download **Whisper model weights** into the Hugging Face cache;
this is separate from the public datasets, which must not be redownloaded.
Uploads use Gradio's temporary cache (aged files cleaned hourly); no audio is
saved permanently by the pipeline. Generated results/manifests are gitignored.
Processing time includes model loading on the first request.

## First manual test

Choose English and keep the 700 ms pause threshold. Record:

> Hello. Today I want to explain machine learning. Umm... machine learning can predict different results.

Leave a deliberate 1–2 second pause after “umm”. Expect a transcript, language
metadata, a word timestamp table, and ideally a FILLER for “umm” plus a PAUSE
candidate for the gap. Expand Raw Analysis JSON to inspect exact values.
Whisper may normalize or omit hesitation tokens; a filler is reported only
if `uh`, `um`, `umm`, `uhh` or `hmm` actually appears in its word output.
Pauses use consecutive word end/start times, not acoustic silence scoring;
timings are approximate and candidates do not prove learner difficulty.
Forced language mode constrains decoding; its returned probability is not an
independent language assessment. No reliable code-switch detection is claimed.

## Troubleshooting

- No CUDA devices: check `nvidia-smi`, environment and `CUDA_VISIBLE_DEVICES`; there is no CPU fallback.
- cuBLAS/cuDNN load errors: verify the library checks above and the server's module/library paths before starting Python.
- GPU out of memory: inspect other jobs with `nvidia-smi`; try a shorter clip or select an available GPU manually with `CUDA_VISIBLE_DEVICES=1 python3 app.py`.
- Model loading failure: check Hugging Face connectivity, cache permissions and disk space. Detailed errors go to the server terminal.
- Corrupt/unsupported audio: retry with a valid WAV. Gradio may reject invalid media before the analysis callback; backend failures appear in Status.
- Port already in use: close the process/tunnel you own using 7860, then retry. Connection refused usually means the app or tunnel is not running.

## Separate KSC2 Dev evaluation (manual only)

```bash
python3 scripts/make_ksc2_manifest.py
python3 scripts/eval_asr.py --limit 10
```

The manifest pairs existing Dev `.flac`/`.txt` files. Evaluation forces Kazakh,
uses word timestamps and beam size 5, and defaults to **VAD off** independently
of the app. `--vad` enables it explicitly. WER normalizes NFC/case/punctuation
and whitespace; output records these settings and predictions. Ten clips are
a smoke check, not a scientific full-Dev result. Larger runs require an
explicit positive `--limit`; do not run them automatically. Both tools reject
Test entries. Nothing trains or downloads datasets.

## Later demo / classroom sessions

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
