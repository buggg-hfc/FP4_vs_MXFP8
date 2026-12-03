#!/usr/bin/env bash
# Full-parameter OLMoE-0924 SFT on the GPUs allocated to this invocation.
set -euo pipefail
cd -- "$(dirname -- "$0")"

usage() {
    cat <<'HELP'
bash run_sft_h20.sh check 6,7                 检查本地基座、GSM8K、两卡 BF16/NCCL/优化器
bash run_sft_h20.sh data                      离线准备或复用 GSM8K 数据，不使用 GPU
bash run_sft_h20.sh smoke 6,7                 tiny 模型：保存后重新启动并续训
bash run_sft_h20.sh all 6,7                   准备数据、依次训练五种格式并生成报告
bash run_sft_h20.sh train hif4_thr_3mm 6,7    单格式自动续训
bash run_sft_h20.sh stop hif4_thr_3mm         在该格式的下一更新边界保存并退出
bash run_sft_h20.sh status                    查看训练进度和磁盘占用
bash run_sft_h20.sh report                    根据已提交的记录生成 XLSX、HTML、CSV

仅补算子指标：使用新 RUN_NAME，SHADOW=1 bash run_sft_h20.sh train bf16 6,7。
BF16 主轨迹会回放四个候选格式，并采集逐层/专家 dW 分段、完整张量 alpha 和正交相对 L2。

若调度器已设置 CUDA_VISIBLE_DEVICES，可以省略 GPU 列表。接受 1–4 张卡。
格式：bf16 mxfp8_train hif4_thr_3mm nvint4_dy_ts_ue5m3_3mm nvfp4_dy_ts_ue5m3_3mm
磁盘：SFT_WORK 控制数据与输出，MODEL_DIR 和 HF_HOME 分别控制本地模型与 HF 缓存。
默认不设运行时限（WINDOW_HOURS=0）。例如 WINDOW_HOURS=2 设置两小时窗口，EXIT_MARGIN_MINUTES=20 预留保存时间。
存档：SAVE_EVERY=20、SAVE_MINUTES=30、KEEP_CHECKPOINTS=2。
HELP
}
fail() { echo "$*" >&2; exit 2; }
action=${1:-help}
if (( $# )); then shift; fi
schemes=(bf16 mxfp8_train hif4_thr_3mm nvint4_dy_ts_ue5m3_3mm nvfp4_dy_ts_ue5m3_3mm)
scheme=
case "$action" in
    help|-h|--help) usage; exit 0 ;;
    train|stop)
        (( $# >= 1 )) || fail "请指定格式；用 help 查看列表"
        scheme=$1; shift
        case "$scheme" in bf16|mxfp8_train|hif4_thr_3mm|nvint4_dy_ts_ue5m3_3mm|nvfp4_dy_ts_ue5m3_3mm) ;; *) fail "未知格式 $scheme";; esac ;;
    check|data|all|smoke|status|report) ;;
    *) usage >&2; exit 2 ;;
esac
gpus=()
case "$action" in
    check|all|train|smoke)
        (( $# <= 1 )) || fail "GPU 列表应为一个逗号分隔的参数，例如 6,7"
        mask=${1:-${CUDA_VISIBLE_DEVICES:-}}
        [[ $mask =~ ^([0-9]+|GPU-[[:xdigit:]-]+)(,([0-9]+|GPU-[[:xdigit:]-]+))*$ ]] ||
            fail "请指定分配的 1–4 个 GPU ID，例如 $0 $action ${scheme:+$scheme }6,7"
        IFS=, read -r -a gpus <<< "$mask"
        (( ${#gpus[@]} <= 4 )) || fail "单个 SFT 作业支持 1–4 张 H20"
        declare -A seen=()
        for id in "${gpus[@]}"; do
            [[ ! -v "seen[$id]" ]] || fail "重复 GPU ID：$id"
            seen[$id]=1
            if [[ -v CUDA_VISIBLE_DEVICES && ,$CUDA_VISIBLE_DEVICES, != *",$id,"* ]]; then
                fail "GPU $id 不在当前 CUDA_VISIBLE_DEVICES 内；省略 GPU 参数可直接使用调度器分配"
            fi
        done
        export CUDA_VISIBLE_DEVICES="$mask"
        ;;
    *) (( $# == 0 )) || fail "此命令不需要额外参数" ;;
esac

base=${WGBIAS_BASE:-/mnt/nvme1n1/wgbias}
work=${SFT_WORK:-$base}
model=${MODEL_DIR:-$base/models/OLMoE-1B-7B-0924}
py=${PYTHON_BIN:-$(command -v python3)}
[[ -x $py ]] || fail "未找到环境解释器 $py；请用 PYTHON_BIN 指定现有 CUDA 环境的 Python 绝对路径"
export PYTHON_BIN="$py" PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false PYTHONFAULTHANDLER=1
export HF_HOME="${HF_HOME:-$base/hf}" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}" HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$work/cache/torch_extensions}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
unset TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
seed=${TRAIN_SEED:-42}
split_seed=${SPLIT_SEED:-1234}
length=${MAX_LENGTH:-512}
data=${DATA_DIR:-$work/data/gsm8k-olmoe-l${length}-split${split_seed}}
root="$work/runs/${RUN_NAME:-olmoe_sft_h20_metrics_v2}/OLMoE-1B-7B-0924/seed$seed"

prepare() {
    "$py" sft_data.py --model-dir "$model" --output "$data" --source "${DATA_SOURCE:-openai/gsm8k}" \
        --max-length "$length" --split-seed "$split_seed"
}
case "$action" in
    data) prepare; exit 0 ;;
    report) [[ -d $root ]] || fail "尚无运行目录 $root"; exec "$py" report.py --root "$root" ;;
    status) exec "$py" status.py --root "$root" ;;
    stop)
        exec "$py" - "$root/$scheme" <<'PY'
import fcntl
import sys
from pathlib import Path
folder = Path(sys.argv[1])
try:
    lock = (folder / ".train.lock").open("r")
except FileNotFoundError:
    sys.exit(f"未找到运行中的任务 {folder}")
with lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        (folder / "STOP").touch()
        print("已请求在更新边界保存并退出", folder)
    else:
        sys.exit(f"当前没有训练进程持有锁 {folder}")
PY
        ;;
esac

export TMPDIR="${SFT_TMPDIR:-$work/tmp/olmoe_sft}" CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$work/cache/cuda}"
mkdir -p -- "$TMPDIR" "$TORCH_EXTENSIONS_DIR" "$CUDA_CACHE_PATH"
world=${#gpus[@]}
offload=${OPTIMIZER_OFFLOAD:-none}
if ((world == 1)) && [[ ! -v OPTIMIZER_OFFLOAD ]]; then offload=cpu; fi
case "$offload" in cpu|none) ;; *) fail "OPTIMIZER_OFFLOAD 可选 cpu 或 none";; esac
window=${WINDOW_HOURS:-0}
margin=${EXIT_MARGIN_MINUTES:-20}
# One deadline covers validation, data, checkpoint rotation and successive schemes.
if [[ $action == all || $action == train ]]; then
    deadline=$("$py" - "$window" "$margin" <<'PY'
import math, os, sys, time
hours, margin = map(float, sys.argv[1:])
if not all(math.isfinite(v) and v >= 0 for v in (hours, margin)):
    sys.exit("WINDOW_HOURS 和 EXIT_MARGIN_MINUTES 必须为有限非负数")
if hours:
    if margin >= hours * 60:
        sys.exit("EXIT_MARGIN_MINUTES 应小于整个 WINDOW_HOURS 窗口")
    print(min(time.time() + hours * 3600, float(os.environ.get("OLMOE_SESSION_DEADLINE") or "inf")))
PY
)
    if [[ -n $deadline ]]; then export OLMOE_SESSION_DEADLINE="$deadline"; fi
fi

"$py" - "$world" <<'PY'
import sys
import torch, deepspeed, datasets, openpyxl, transformers
from transformers import OlmoeForCausalLM
want = int(sys.argv[1])
if torch.cuda.device_count() != want:
    sys.exit(f"请求 {want} 个 GPU，PyTorch 实际看到 {torch.cuda.device_count()} 个")
for i in range(want):
    with torch.cuda.device(i):
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            sys.exit(f"GPU {i} 缺少原生 BF16 支持")
        print(f"cuda:{i}  {torch.cuda.get_device_name(i)}")
print("Python", sys.executable, "torch", torch.__version__, "CUDA", torch.version.cuda,
      "Transformers", transformers.__version__, "DeepSpeed", deepspeed.__version__)
PY

launch() {
    "$py" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node="$world" sft_train.py "$@"
}
if [[ $action == smoke ]]; then
    # Model, optimizer and data fixtures are isolated from the official base trajectory.
    smoke_data="$work/data/olmoe-sft-tiny-smoke"
    smoke_run="$work/runs/olmoe_sft_tiny_smoke_metrics_v2/w$world-$offload/seed$seed/bf16"
    "$py" sft_data.py --tiny-fixture --output "$smoke_data" --max-length 64
    smoke_args=(--tiny --model-dir "$smoke_data" --data "$smoke_data" --output "$smoke_run" --scheme bf16 --backend zero3
        --optimizer-offload "$offload" --seed "$seed" --steps 3 --global-batch 4 --micro-batch 1
        --warmup-steps 1 --diag-every 1 --diag-elements 32 --diag-detailed --shadow --eval-every 3 --kl-snapshots 1
        --kl-positions 4 --kl-weight-samples 128 --save-every 2 --save-minutes 0)
    launch "${smoke_args[@]}" --stop-after 2 --resume auto
    launch "${smoke_args[@]}" --resume required
    exit 0
fi

if [[ $action == check ]]; then
    "$py" sft_model.py --model-dir "$model"
    prepare
    OLMOE_WORK="$work" OPTIMIZER_OFFLOAD="$offload" bash run_native.sh check
    df -h -- "$work"
    exit 0
fi

prepare
steps=${STEPS:-200}
[[ $steps =~ ^[1-9][0-9]*$ ]] || fail "STEPS 应为正整数"
common=(--data "$data" --model-dir "$model" --backend zero3 --optimizer-offload "$offload" --seed "$seed"
        --data-seed "${DATA_SEED:-$seed}" --steps "$steps" --global-batch "${GLOBAL_BATCH:-16}"
        --micro-batch "${MICRO_BATCH:-1}" --lr "${BASE_LR:-1e-5}" --weight-decay "${WEIGHT_DECAY:-0.01}"
        --warmup-steps "${WARMUP_STEPS:-$(((steps*3+99)/100))}" --grad-clip "${GRAD_CLIP:-1}"
        --gradient-checkpointing --eval-every "${EVAL_EVERY:-20}"
        --diag-every "${DIAG_EVERY:-20}" --diag-elements "${DIAG_ELEMENTS:-4096}"
        --diag-layers "${DIAG_LAYERS:-auto}" --diag-experts "${DIAG_EXPERTS:-auto}"
        --kl-snapshots "${KL_SNAPSHOTS:-11}" --kl-positions "${KL_POSITIONS:-16}"
        --kl-weight-samples "${KL_WEIGHT_SAMPLES:-65536}"
        --save-every "${SAVE_EVERY:-20}" --save-minutes "${SAVE_MINUTES:-30}" --keep-checkpoints "${KEEP_CHECKPOINTS:-2}"
        --walltime-hours "$window" --exit-margin-minutes "$margin" --resume auto)
case "${SHADOW:-1}" in
    1) common+=(--shadow) ;;
    0) common+=(--no-shadow) ;;
    *) fail "SHADOW 可选 0 或 1" ;;
esac
case "${DIAG_DETAILED:-1}" in
    1) common+=(--diag-detailed) ;;
    0) common+=(--no-diag-detailed) ;;
    *) fail "DIAG_DETAILED 可选 0 或 1" ;;
esac
common+=(--diag-tensor-chunk-elements "${DIAG_TENSOR_CHUNK_ELEMENTS:-262144}")
if [[ -n ${STOP_AFTER:-} ]]; then
    [[ $action == train ]] || fail "STOP_AFTER 仅用于 train 单格式任务"
    common+=(--stop-after "$STOP_AFTER")
fi
selected=("${schemes[@]}")
if [[ $action == train ]]; then selected=("$scheme"); fi
for scheme in "${selected[@]}"; do
    echo "OLMoE SFT  格式=$scheme  物理卡=$CUDA_VISIBLE_DEVICES  输出=$root/$scheme"
    launch "${common[@]}" --scheme "$scheme" --output "$root/$scheme"
    if [[ $action == all ]]; then
        done_flag=$("$py" -c 'from pathlib import Path; from sft_train import run_finished; import sys; print(int(run_finished(Path(sys.argv[1]))))' "$root/$scheme")
        if [[ $done_flag != 1 ]]; then
            echo "$scheme 已暂停。下一窗口用同一命令继续。"
            exit 0
        fi
    fi
done
if [[ $action == all ]]; then exec "$py" report.py --root "$root"; fi
