# FIRST KBTU WEB TRIAL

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
