#!/usr/bin/env bash
# Add the OLMoE training dependencies to an existing B200 data environment.
set -euo pipefail
cd -- "$(dirname -- "$0")"
work=${OLMOE_WORK:-/mnt/olmoe-b200/$(id -un)/olmoe-work}
prefix=$work/envs/olmoe-b200
py=$prefix/bin/python
[[ -x $py ]] || { echo "无法访问 $py，请检查训练盘和环境路径。"; exit 1; }
export PATH="$prefix/bin:$PATH"
export PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
unset PYTHONPATH PYTHONHOME
sha256sum --check --quiet SHA256SUMS

export TMPDIR="$work/tmp"
mkdir -p -- "$TMPDIR"
constraints=$(mktemp)
trap 'rm -f -- "$constraints"' EXIT
"$py" -I - "$prefix" "$constraints" <<'PY'
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
import platform
import runpy
import sys

prefix = Path(sys.argv[1]).resolve()
if Path(sys.prefix).resolve() != prefix or sys.version_info[:2] != (3, 10):
    sys.exit(f"需要目标环境的 Python 3.10，当前为 {sys.executable} ({sys.version.split()[0]})")
if platform.system() != "Linux" or platform.machine() not in {"aarch64", "x86_64"}:
    sys.exit(f"离线 wheel 所需平台为 Linux x86_64 或 aarch64，当前为 {platform.platform()}")
torch_version_file = Path(distribution("torch").locate_file("torch/version.py")).resolve()
if not torch_version_file.is_relative_to(prefix):
    sys.exit(f"torch 来自目标环境外：{torch_version_file}")
# Read the installed build without importing a still-incomplete torch environment.
build = runpy.run_path(str(torch_version_file))
if build["__version__"].split("+")[0] != "2.8.0" or build["cuda"] != "12.8":
    sys.exit(f"需要已经安装的 torch 2.8.0/cu128，检测到 {build['__version__']} / {build['cuda']}")
print("Python", sys.executable, "| torch", build["__version__"], "| CUDA", build["cuda"], flush=True)
with open(sys.argv[2], "w") as output:
    for name in ("torch", "numpy", "transformers", "huggingface-hub", "safetensors", "tokenizers", "zstandard"):
        try:
            dist = distribution(name)
        except PackageNotFoundError:
            sys.exit(f"数据环境缺少 {name}，请保留此条输出。")
        if name == "transformers" and dist.version != "4.51.3":
            sys.exit(f"预期 transformers 4.51.3，实际为 {dist.version}")
        if name == "torch" and not Path(dist.locate_file("")).resolve().is_relative_to(prefix):
            sys.exit(f"torch 的包元数据来自目标环境外：{dist.locate_file('')}")
        print(f"{name}=={dist.version}", file=output)
PY

PIP_CONFIG_FILE=/dev/null "$py" -I -m pip --isolated --disable-pip-version-check install \
    --no-index --no-cache-dir --only-binary=:all: --find-links="$PWD/wheels" \
    --constraint "$constraints" torch 'sympy>=1.13.3' 'setuptools>=68,<81' wheel ninja \
    'deepspeed==0.17.6' 'accelerate==1.10.1' 'openpyxl==3.1.5' nvidia-ml-py

"$py" -I - <<'PY'
import accelerate
import deepspeed
import mpmath
import openpyxl
import sympy
import torch
import transformers
from deepspeed.utils import set_z3_leaf_modules
from transformers import OlmoeForCausalLM
from transformers.integrations import HfDeepSpeedConfig

print("DeepSpeed", deepspeed.__version__, deepspeed.__file__)
print("SymPy", sympy.__version__, "| mpmath", mpmath.__version__)
print("ENV_PASS | torch", torch.__version__, "| CUDA", torch.version.cuda,
      "| transformers", transformers.__version__, "| accelerate", accelerate.__version__,
      "| openpyxl", openpyxl.__version__, "| OLMoE / ZeRO-3 imports OK", flush=True)
PY
