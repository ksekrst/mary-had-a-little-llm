# Mary's Room pilot: environment setup for the Windows GPU machine.
# Run from the folder containing mary_pilot.py:   .\setup_mary.ps1
# If PowerShell blocks scripts:  Set-ExecutionPolicy -Scope Process Bypass

$ErrorActionPreference = "Stop"

python -m venv .venv-mary
.\.venv-mary\Scripts\Activate.ps1

python -m pip install --upgrade pip
# CUDA build of PyTorch. If this index does not match your driver, pick the right one at pytorch.org.
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install transformers accelerate pillow

python -c "import torch; print('CUDA available:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU')"

Write-Host ""
Write-Host "Setup finished. Next:  python mary_pilot.py   (first run downloads about 15 GB of weights)"
