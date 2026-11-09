# Run locally on your friend's Mac

Both teammates currently lack server access. This checkout now includes explicit
CPU mode. Mac installation and actual inference still need validation.

With Python 3.12 installed, run in Terminal inside the cloned repository:

```bash
git status --short
# Preserve local edits first. Pull after these changes are pushed.
git pull --ff-only
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
export KBTU_DEVICE=cpu
export KBTU_ASR_MODEL=small
python app.py
```

Open http://127.0.0.1:7860 on the Mac. Keep Terminal open. No SSH tunnel is
needed. Re-export the variables in each fresh terminal and restart after changing
models. This uses CPU int8, not Apple's Metal GPU. The default remains CUDA
when KBTU_DEVICE is unset.

## First trial

Choose Single speaker (ASR only), English, and Baseline — small in Advanced
settings. Upload 10–20 seconds with a deliberate pause. First use downloads
model weights. If it is too slow or memory is insufficient, stop and restart
with KBTU_ASR_MODEL=base. Smaller models may reduce accuracy, especially Kazakh.

For real two-speaker mode, accept the terms at
https://huggingface.co/pyannote/speaker-diarization-community-1 using your own
account, then run `hf auth login` in the activated environment with a read token.
Keep the token private. Restart, choose Two speakers and Baseline — small.
Pyannote also uses CPU in this mode and may be slow. Try 20–30 seconds first.
Auto language is fine, but keep the baseline model selected. The separate
Automatic model option may request the unprepared Kazakh checkpoint.

## Check and troubleshoot

Record the Mac chip, RAM, macOS version and the first installation error if
setup fails. `uname -m`, `sw_vers`, and `python --version` help identify the
platform. Intel and Apple Silicon package availability can differ. Do not copy
another computer's virtual environment.

The existing offline checks are:

```bash
python scripts/check_trial.py
python scripts/check_pipeline.py
python scripts/check_classroom.py
```

Run them in a separate activated terminal with the KBTU overrides unset:
existing checks intentionally verify the default CUDA configuration. Offline
checks do not establish real Mac inference. In an actual analysis, settings
should show device cpu, compute_type int8 and baseline_model small.

Then name the voices, play one review moment, edit a practice phrase and export
the report. Save the recording and observations separately.

## What must be restored

The clone excludes environments, weights, credentials, datasets, recordings and
results. Initial model downloads need internet. Uploaded-audio analysis does not
need the large research datasets. Data held only on the revoked server remains
unavailable until recovered or restored elsewhere. Dev WER must wait for Dev data.

Upstream CPU/macOS support:
https://opennmt.net/CTranslate2/installation
https://github.com/SYSTRAN/faster-whisper
