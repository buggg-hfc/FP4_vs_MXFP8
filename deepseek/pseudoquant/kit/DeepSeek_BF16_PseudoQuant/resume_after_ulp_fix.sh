#!/usr/bin/env bash
# Resume the full eight-V100 run after the real BF16 ULP validation failure.
set -eu
if (( $# > 1 )); then
    echo "用法: bash $0 [数据目录]" >&2
    exit 2
fi
base=$(cd -- "${1:-/data/lz/jia_austin_data}" && pwd -P)
tool=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
source_out="$base/deepseek_bf16_pseudoquant_gpu"
out="$base/deepseek_bf16_pseudoquant_gpu_fast_ulpfix"
log="$base/deepseek_pseudoquant_gpu_fast_ulpfix.log"
runner="$tool/run_pseudoquant.py"
[[ -r "$runner" ]] || { echo "找不到修复版回放程序 $runner" >&2; exit 2; }

input=$(python3 - "$source_out/configuration.json" "$out/.pq.lock" <<'PY'
import fcntl
import json
from pathlib import Path
import sys

lock_path = Path(sys.argv[2])
if lock_path.is_file():
    with lock_path.open('rb') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(0)
config = Path(sys.argv[1])
if not config.is_file():
    sys.exit(f'找不到原始 GPU 回放配置 {config}')
with config.open(encoding='utf-8') as stream:
    source = Path(json.load(stream)['source'])
if not source.is_dir():
    sys.exit(f'找不到原始 GPU 回放的输入目录 {source}')
print(source.resolve())
PY
)
if [[ -z "$input" ]]; then
    echo "修复版结果目录已有任务运行。日志 $log"
    exit 0
fi
nohup python3 -u "$runner" --root "$input" --device cuda --stats-device cuda \
    --gpus 0,1,2,3,4,5,6,7 --workers 8 --blas-threads 6 \
    --profile sft-v2 --carrier fp32 --gpu-tile-mib 128 --gpu-temporal-mib 512 \
    --capture-check-scope 5,5,attn.wq_a --reuse-from "$source_out" --out "$out" </dev/null >> "$log" 2>&1 &
echo "已提交八卡回放，PID=$!。查看验收与进度："
printf 'tail -f %q\n' "$log"
