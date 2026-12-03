#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

export PYTHON_BIN="${PYTHON_BIN:-$(command -v python)}"
export OLMOE_WORK="${OLMOE_WORK:-$HOME/olmoe-work}"
export HF_HOME="${HF_HOME:-$OLMOE_WORK/hf}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$OLMOE_WORK/torch_extensions}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MAX_JOBS="${MAX_JOBS:-4}"
export PYTHONFAULTHANDLER=1
export TOKENIZERS_PARALLELISM=false

seed=${TRAIN_SEED:-42}
save_every=${SAVE_EVERY:-256}
run_name=${RUN_NAME:-olmoe0924_pilot8m}
root="$OLMOE_WORK/runs/$run_name/seed$seed"
data="$OLMOE_WORK/data/pilot8m"
schemes=(bf16 mxfp8_train hif4_thr_3mm nvfp4_dy_ts_ue5m3_3mm nvint4_dy_ts_ue5m3_3mm)
usage() {
  cat <<'HELP'
bash run.sh install                   在已克隆的环境中安装依赖
bash run.sh check                     预编译 CPUAdam，检查八卡通信、磁盘和内存
bash run.sh smoke                     小模型八卡训练、保存、恢复、验证
bash run.sh data [--input ... --tokenizer ...]  准备正式实验的固定数据
bash run.sh accept <scheme>           原版模型，训练到第 32 步并保存
bash run.sh train <scheme>            原版模型，自动续训至第 1024 步
bash run.sh all                       顺序完成五种精度并汇总
bash run.sh stop <scheme>             请求该正式训练在更新边界保存退出
bash run.sh status                    检查步数、训练吞吐、显存与检查点大小
bash run.sh report                    生成验证结果 CSV
HELP
}
action=${1:-help}
if [[ $# -gt 0 ]]; then shift; fi
case "$action" in help|-h|--help) usage; exit 0;; esac
if [[ ! -x "$PYTHON_BIN" ]]; then echo "找不到解释器 $PYTHON_BIN；请先创建 olmoe-v100 环境或显式指定 PYTHON_BIN。" >&2; exit 2; fi

export PATH="$(dirname -- "$PYTHON_BIN"):$PATH"

validate_scheme() {
  local value
  for value in "${schemes[@]}"; do
    if [[ $value == "${1:-}" ]]; then return 0; fi
  done
  echo "请选择一种精度：${schemes[*]}" >&2
  return 2
}
eight_ranks() {
  IFS=',' read -r -a cards <<< "$CUDA_VISIBLE_DEVICES"
  if [[ ${#cards[@]} != 8 ]]; then echo "本配置是单机 8 卡；请为 CUDA_VISIBLE_DEVICES 指定 8 张独占卡。" >&2; return 2; fi
  "$PYTHON_BIN" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=8 "$@"
}
production() {
  local scheme=$1
  shift
  validate_scheme "$scheme"
  if [[ ! -f "$data/manifest.json" ]]; then echo "请先运行 bash run.sh data，或把准备好的数据复制到 $data。" >&2; return 2; fi
  eight_ranks train.py --data "$data" --output "$root/$scheme" --scheme "$scheme" \
    --preset official --backend zero3 --steps 1024 --seq-len 256 --micro-batch 1 --accum 4 \
    --eval-every 256 --eval-batches 64 --save-every "$save_every" --keep-checkpoints 2 --seed "$seed" --resume auto "$@"
}
is_finished() {
  "$PYTHON_BIN" - "$root/$1" <<'PY'
import json, sys
from pathlib import Path
from train import complete_checkpoints, fingerprint
folder = Path(sys.argv[1])
identity = json.loads((folder / "run.json").read_text())
tags = complete_checkpoints(folder / "checkpoints", fingerprint(identity))
sys.exit(0 if tags and tags[0][0] == identity["steps"] else 1)
PY
}
case "$action" in
  install)
    bash setup_env.sh
    ;;
  check)
    mkdir -p "$OLMOE_WORK" "$TORCH_EXTENSIONS_DIR"
    "$PYTHON_BIN" check_env.py --work-dir "$OLMOE_WORK" --cpu-adam
    eight_ranks check_env.py --work-dir "$OLMOE_WORK" --collective
    ;;
  smoke)
    smoke_data="$OLMOE_WORK/data/synthetic"
    smoke_run="$OLMOE_WORK/runs/smoke/seed$seed/hif4_thr_3mm"
    "$PYTHON_BIN" prepare_data.py --output "$smoke_data" --synthetic --train-tokens 2048 --valid-tokens 512
    smoke_args=(train.py --preset tiny --backend zero3 --scheme hif4_thr_3mm --data "$smoke_data" --output "$smoke_run"
                --steps 4 --seq-len 32 --micro-batch 1 --accum 1 --eval-every 4 --eval-batches 1 --save-every 2 --seed "$seed")
    eight_ranks "${smoke_args[@]}" --stop-after 2
    eight_ranks "${smoke_args[@]}" --resume required
    ;;
  data)
    "$PYTHON_BIN" prepare_data.py --train-tokens 8388608 --valid-tokens 131072 --output "$data" "$@"
    ;;
  accept|train|stop)
    if [[ $# != 1 ]]; then usage >&2; exit 2; fi
    validate_scheme "$1"
    case "$action" in
      accept) production "$1" --stop-after 32;;
      train) production "$1";;
      stop)
        if [[ ! -f "$root/$1/run.json" ]] || is_finished "$1"; then
          echo "该方案尚未启动或已完成，未写 STOP。" >&2; exit 2
        fi
        "$PYTHON_BIN" - "$root/$1" <<'PYLOCK'
import fcntl, sys
from pathlib import Path
folder = Path(sys.argv[1])
with (folder / ".train.lock").open("r") as lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        (folder / "STOP").touch()
    else:
        sys.exit("当前没有训练进程持有此方案的锁。")
PYLOCK
        echo "已请求保存退出；请等待当前训练进程自然结束。"
        ;;
    esac
    ;;
  all)
    for scheme in "${schemes[@]}"; do
      production "$scheme"
      if ! is_finished "$scheme"; then echo "$scheme 已暂停；再次运行 all 即可继续。"; exit 0; fi
    done
    "$PYTHON_BIN" report.py --root "$root"
    ;;
  status)
    "$PYTHON_BIN" status.py --root "$root"
    ;;
  report)
    "$PYTHON_BIN" report.py --root "$root"
    ;;
  *) usage >&2; exit 2;;
esac
