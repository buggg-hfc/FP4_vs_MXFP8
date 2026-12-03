#!/usr/bin/env bash
# Install OLMoE dependencies in the current CUDA-enabled PyTorch environment.
set -euo pipefail
py=${PYTHON_BIN:-$(command -v python)}
"$py" - <<'PY'
import re
import sys
import torch
version = tuple(map(int, re.match(r"(\d+)\.(\d+)", torch.__version__).groups()))
if sys.version_info < (3, 10) or version < (2, 8) or torch.version.cuda is None:
    sys.exit("请先在当前环境中安装 Python >=3.10 和适配节点的 CUDA PyTorch >=2.8，再执行 install。")
print("Python", sys.executable, "torch", torch.__version__, "CUDA build", torch.version.cuda)
PY
constraint=$(mktemp)
trap 'rm -f "$constraint"' EXIT
"$py" - "$constraint" <<'PY'
from importlib.metadata import PackageNotFoundError, version
import sys
import torch

torch_metadata = version("torch")
try:
    version("wgrad-bias-toolkit")
except PackageNotFoundError:
    accelerate = "1.10.1"
else:
    accelerate = "1.7.0"
print(f"torch imported={torch.__version__}, pip metadata={torch_metadata}; Accelerate {accelerate}")
with open(sys.argv[1], "w", encoding="utf-8") as f:
    print(f"torch=={torch_metadata}", f"accelerate=={accelerate}", sep="\n", file=f)
PY
"$py" -m pip install --constraint "$constraint" 'setuptools>=68,<81' wheel packaging ninja
DS_BUILD_OPS=0 "$py" -m pip install --no-build-isolation --constraint "$constraint" \
  'transformers==4.51.3' accelerate 'deepspeed==0.17.6' numpy zstandard 'openpyxl>=3.1,<4'
"$py" -c 'import torch, deepspeed, transformers; from transformers import OlmoeForCausalLM; print("torch", torch.__version__, "transformers", transformers.__version__, "DeepSpeed", deepspeed.__version__)'
