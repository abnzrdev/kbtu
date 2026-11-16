# Open the app again

For this Windows PC, run `powershell -ExecutionPolicy Bypass -File .\start_local.ps1`
from the project folder and open http://127.0.0.1:7860. No SSH tunnel is needed.
The launcher selects CPU int8 and multilingual Whisper small. Authenticate once
with `.venv/Scripts/hf.exe auth login` and accept the pyannote community-1 model
conditions before using multiple speakers. See the root README for local setup.

The following instructions describe the previous GPU server setup.

On the GPU server:

```bash
cd ~/kbtu
source .venv/bin/activate
nvidia-smi
CUDA_VISIBLE_DEVICES=1 python3 app.py
```

Choose an available GPU; `1` is an example. If the app is already running,
you only need the SSH tunnel. It listens on **127.0.0.1:7860**, with sharing
disabled. On your Windows laptop, keep this terminal open:

```powershell
ssh -L 7860:127.0.0.1:7860 shk
```

Open **http://127.0.0.1:7860**. Without the alias, use
`abe@192.168.124.26` instead of `shk` on the university network.

Each fresh page shows the upload instructions, with automatic model selection
and a 700 ms pause threshold. Advanced controls and diagnostics are kept out
of the main workflow. Model loading happens on first use; results are not
persisted between browser sessions.

## If access to this server disappears

Code, dependency constraints, the model preparation script and these guides
are kept in [the GitHub repository](https://github.com/abnzrdev/kbtu).
Git does **not** contain datasets, model weights, Hugging Face credentials,
uploaded audio or analysis results. Save any personal recordings and research
results somewhere you control. Do not put credentials or restricted datasets
in Git. Copying the existing datasets to approved storage is a separate task;
do not redownload them on `shk`.

On another compatible Linux GPU machine, with Python 3.12 and a working NVIDIA
driver, restore the application with:

```bash
git clone https://github.com/abnzrdev/kbtu.git
cd kbtu
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/hf auth login
.venv/bin/python scripts/prepare_models.py
.venv/bin/python scripts/check_trial.py
.venv/bin/python scripts/check_pipeline.py
.venv/bin/python scripts/check_classroom.py
CUDA_VISIBLE_DEVICES=0 .venv/bin/python app.py
```

You must have accepted the access terms for
[pyannote community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)
using the account associated with your read token. Login is server-side;
never paste your token into this page, a source file or chat.
The Kazakh conversion uses a pinned source revision, and the original Turbo
and diarization weights are cached on first use. These are model downloads,
not corpus downloads or training. The UI can analyze your uploads without the
public research datasets. GPU/CUDA compatibility still needs checking on the
replacement machine; this guide does not install or alter NVIDIA drivers.

Use the replacement machine's SSH address in your tunnel command. Keep the
app bound to localhost; no firewall or public port changes are required.
