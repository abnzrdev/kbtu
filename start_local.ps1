# Run from any directory: powershell -ExecutionPolicy Bypass -File .\start_local.ps1
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
if (-not (Test-Path -LiteralPath ".venv/Scripts/python.exe")) {
    uv venv --python 3.12 .venv
    if ($LASTEXITCODE -ne 0) { throw "Could not create the Python environment." }
}
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "Could not install dependencies. Run this launcher again to retry." }
if (-not $env:KBTU_DEVICE) { $env:KBTU_DEVICE = "cpu" }
if (-not $env:KBTU_ASR_MODEL) { $env:KBTU_ASR_MODEL = "small" }
& .venv/Scripts/python.exe app.py
