#!/usr/bin/env bash
set -euo pipefail
py="${PYTHON_BIN:?Please select the cloned environment via run.sh install}"
"$py" - <<'PY'
import sys, torch
if sys.version_info[:2] != (3, 10) or torch.__version__ != "2.8.0+cu126":
    raise SystemExit(f"本安装流程面向既有 Python 3.10 / torch 2.8.0+cu126 环境，实际为 {sys.executable}, {torch.__version__}")
PY
# Pin the installed wheel, including its local CUDA version, during resolution.
constraint=$(mktemp)
trap 'rm -f "$constraint"' EXIT
"$py" -c 'import torch; print("torch==" + torch.__version__)' > "$constraint"
"$py" -m pip install --constraint "$constraint" 'setuptools>=68,<81' wheel packaging ninja
DS_BUILD_OPS=0 "$py" -m pip install --no-build-isolation --constraint "$constraint" \
  'transformers==4.51.3' 'accelerate==1.10.1' 'deepspeed==0.17.6' numpy zstandard
"$py" -c 'import torch, transformers, deepspeed, accelerate, numpy, zstandard; from transformers import OlmoeForCausalLM; print("PyTorch", torch.__version__, "Transformers", transformers.__version__, "DeepSpeed", deepspeed.__version__)'
