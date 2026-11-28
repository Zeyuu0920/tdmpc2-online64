#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
py=${PYTHON_BIN:-python3.10}
"$py" -c 'import sys; assert sys.version_info[:2] == (3,10), "Use Python 3.10 for the validated package set."'
"$py" -m venv .venv
.venv/bin/python -m pip install --upgrade pip wheel
.venv/bin/python -m pip install torch==2.8.0 --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -c 'import torch; assert torch.cuda.is_available(), "PyTorch cannot access an NVIDIA GPU"; print(torch.__version__, torch.cuda.get_device_name(0))'
