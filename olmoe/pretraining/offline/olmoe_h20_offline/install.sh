#!/usr/bin/env bash
# Install from verified local wheels into the wgbias interpreter selected below.
set -euo pipefail
cd -- "$(dirname -- "$0")"
py="${PYTHON_BIN:-$(command -v python)}"
[[ -x "$py" ]] || { echo "未找到 $py。请将 PYTHON_BIN 设为 wgbias 环境解释器的绝对路径。" >&2; exit 1; }
sha256sum --check --quiet SHA256SUMS
export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
constraints=$(mktemp)
trap 'rm -f "$constraints"' EXIT
"$py" - "$constraints" <<'PY'
import platform
import sys
from importlib.metadata import distribution, version
import torch

if sys.version_info[:2] != (3, 10) or platform.system() != "Linux":
    sys.exit("本离线包用于 Linux CPython 3.10 的 wgbias 环境。")
print("解释器", sys.executable, platform.python_version(), platform.machine(), flush=True)
print("当前 PyTorch", torch.__version__, torch.__file__, "CUDA 构建", torch.version.cuda, flush=True)
print("pip 发现的 torch", version("torch"), distribution("torch").locate_file(""), flush=True)
protected = ("torch", "transformers", "datasets", "openpyxl", "numpy", "safetensors",
             "tokenizers", "huggingface-hub")
with open(sys.argv[1], "w", encoding="utf-8") as out:
    for name in protected:
        print(f"{name}=={version(name)}", file=out)
PY

PIP_CONFIG_FILE=/dev/null "$py" -m pip --isolated --disable-pip-version-check install \
    --no-index --no-cache-dir --only-binary=:all: --find-links "$PWD/wheels" \
    --constraint "$constraints" 'deepspeed==0.17.6' 'accelerate==1.7.0' nvidia-ml-py

"$py" - <<'PY'
import torch, accelerate, deepspeed
from transformers import OlmoeForCausalLM
from transformers.integrations import HfDeepSpeedConfig
from deepspeed.ops.adam import DeepSpeedCPUAdam
from deepspeed.utils import set_z3_leaf_modules
print(f"PASS 离线安装与导入 | torch {torch.__version__} | CUDA {torch.version.cuda} | "
      f"DeepSpeed {deepspeed.__version__} | Accelerate {accelerate.__version__}")
PY
