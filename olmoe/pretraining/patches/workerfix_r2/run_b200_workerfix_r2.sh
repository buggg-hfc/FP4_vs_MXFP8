#!/usr/bin/env bash
# OLMoE, one node, native BF16 projection inputs on BF16-capable GPUs.
set -euo pipefail
cd -- "$(dirname -- "$0")"
action=${1:-help}
if (( $# )); then shift; fi
usage() {
  cat <<'HELP'
bash run_b200_workerfix_r2.sh install             安装依赖，沿用当前 CUDA PyTorch
bash run_b200_workerfix_r2.sh check               在所有可见卡检查 BF16 GEMM、NCCL 和优化器
bash run_b200_workerfix_r2.sh imports             单进程检查当前训练环境能否导入 DeepSpeed 和 OLMoE
bash run_b200_workerfix_r2.sh data [数据参数]      准备官方 OLMoE-mix-0924 抽样的训练集与验证集
bash run_b200_workerfix_r2.sh smoke [格式]         tiny 模型保存、重新启动并从第 2 步续到第 4 步
bash run_b200_workerfix_r2.sh train <格式>         完整 0924 架构，自动从最新完整一代续训
STOP_AFTER=1 bash run_b200_workerfix_r2.sh train bf16   用正式模型验证第一个更新、显存和分片写盘
bash run_b200_workerfix_r2.sh all                 顺序完成五种格式，默认不设时限
WINDOW_HOURS=6 bash run_b200_workerfix_r2.sh all  给五种格式合计设置六小时窗口
bash run_b200_workerfix_r2.sh stop <格式>          请求在更新边界保存并暂停
bash run_b200_workerfix_r2.sh status | report     进度与同格式验证结果
诊断采样：DIAG_EVERY=64 DIAG_ELEMENTS=4096，使用每个采样更新的第一个 microbatch。
KL_SNAPSHOTS=8 KL_POSITIONS=16；report 会输出中文诊断 XLSX/HTML。
dW 主指标为各 rank、格式、层、专家、投影的逐坐标时间误差和 S；空间均值、极值、RMS 和标准差在 S 上计算。
TEMPORAL_DTYPE 默认 float64。
原训练环境默认位于 /mnt/olmoe-b200/当前用户/olmoe-work/envs/olmoe-b200。
格式：bf16 mxfp8_train hif4_thr_3mm nvint4_dy_ts_ue5m3_3mm nvfp4_dy_ts_ue5m3_3mm
训练卡用 CUDA_VISIBLE_DEVICES 指定，OLMOE_WORK 应指向可跨工作窗口保留的磁盘。
默认 CORPUS=olmoe-mix-0924。单独对照 DCLM 时，为 data、train 等命令设置 CORPUS=dclm-baseline。
默认 SCHEDULE=pilot。SCHEDULE=official_tokens 按累计训练 token 使用官方主训练阶段学习率。
HELP
}
case "$action" in help|--help|-h) usage; exit 0;; esac
export OLMOE_WORK="${OLMOE_WORK:-/mnt/olmoe-b200/$(id -un)/olmoe-work}"
if [[ -z ${PYTHON_BIN:-} && -x "$OLMOE_WORK/envs/olmoe-b200/bin/python" ]]; then
  PYTHON_BIN="$OLMOE_WORK/envs/olmoe-b200/bin/python"
fi
export PYTHON_BIN="${PYTHON_BIN:-$(command -v python)}"
export HF_HOME="${HF_HOME:-$OLMOE_WORK/hf}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$OLMOE_WORK/torch_extensions}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false
export PYTHONFAULTHANDLER=1

fail() { echo "$*" >&2; exit 2; }
positive() { [[ $2 =~ ^[1-9][0-9]*$ ]] || fail "$1 必须为正整数，当前为 $2"; }
schemes=(bf16 mxfp8_train hif4_thr_3mm nvint4_dy_ts_ue5m3_3mm nvfp4_dy_ts_ue5m3_3mm)
validate_scheme() {
  case "$1" in bf16|mxfp8_train|hif4_thr_3mm|nvint4_dy_ts_ue5m3_3mm|nvfp4_dy_ts_ue5m3_3mm) ;;
    *) fail "格式可选 ${schemes[*]}";; esac
}

global_batch=${GLOBAL_BATCH:-8}
micro=${MICRO_BATCH:-1}
steps=${STEPS:-3072}
seq_len=${SEQ_LEN:-4096}
valid_tokens=${VALID_TOKENS:-131072}
positive GLOBAL_BATCH "$global_batch"; positive MICRO_BATCH "$micro"; positive STEPS "$steps"
positive SEQ_LEN "$seq_len"; positive VALID_TOKENS "$valid_tokens"
train_tokens=$((steps * global_batch * seq_len))
seed=${TRAIN_SEED:-6198}
corpus=${CORPUS:-olmoe-mix-0924}
case "$corpus" in
  olmoe-mix-0924) run_corpus=mix;;
  dclm-baseline) run_corpus=dclm;;
  *) fail "CORPUS 可选 olmoe-mix-0924 或 dclm-baseline";;
esac
data=${DATA_DIR:-"$OLMOE_WORK/data/${corpus}-${train_tokens}-${valid_tokens}"}
schedule=${SCHEDULE:-pilot}
case "$schedule" in
  pilot)
    schedule_args=(--schedule pilot --warmup-steps "${WARMUP_STEPS:-$((3 * steps / 100))}")
    schedule_suffix=;;
  official_tokens)
    [[ ! -v WARMUP_STEPS ]] || fail "SCHEDULE=official_tokens 使用固定的 token 预热预算，请取消 WARMUP_STEPS"
    schedule_args=(--schedule official_tokens)
    schedule_suffix=-official-lr;;
  *) fail "SCHEDULE 可选 pilot 或 official_tokens";;
esac
run_name=${RUN_NAME:-"olmoe0924-native-${run_corpus}-${train_tokens}${schedule_suffix}"}
# An existing RUN_NAME from the native training queue still gets an independent result tree.
[[ "$run_name" == *-temporal-v3 ]] || run_name="$run_name-temporal-v3"
root="$OLMOE_WORK/runs/$run_name/seed$seed"
case "$action" in
  install) exec bash setup_native.sh;;
  data)
    exec "$PYTHON_BIN" prepare_data.py "$@" --source "$corpus" --train-tokens "$train_tokens" \
      --valid-tokens "$valid_tokens" --output "$data";;
  status) exec "$PYTHON_BIN" status.py --root "$root";;
  report) exec "$PYTHON_BIN" report.py --root "$root";;
  stop)
    [[ $# = 1 ]] || fail "用法：bash run_b200_workerfix_r2.sh stop <格式>"
    validate_scheme "$1"
    "$PYTHON_BIN" - "$root/$1" <<'PY'
import fcntl, sys
from pathlib import Path
folder = Path(sys.argv[1])
lock_path = folder / ".train.lock"
if not lock_path.is_file():
    sys.exit("未找到该格式的训练锁")
with lock_path.open("r") as lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        (folder / "STOP").touch()
        print("已请求保存退出", folder)
    else:
        sys.exit("该格式当前未运行")
PY
    exit 0;;
  smoke|train|all|check|imports) ;;
  *) usage >&2; exit 2;;
esac

# Select the same project-local dependency before launching the parent and workers.
worker_entry="$PWD/b200_workerfix_r2/worker.py"
compat=$("$PYTHON_BIN" "$worker_entry" paths)
export PYTHONPATH="$compat${PYTHONPATH:+:$PYTHONPATH}"
"$PYTHON_BIN" "$worker_entry" imports
if [[ $action == imports ]]; then exit 0; fi

window=${WINDOW_HOURS:-0}
margin=${EXIT_MARGIN_MINUTES:-20}
if [[ $action == train || $action == all ]]; then
  # Include GPU probe, worker startup, checkpointing and transitions between formats.
  deadline=$("$PYTHON_BIN" - "$window" "$margin" <<'PY'
import math, os, sys, time
hours, margin = map(float, sys.argv[1:])
if not all(math.isfinite(v) and v >= 0 for v in (hours, margin)):
    sys.exit("WINDOW_HOURS 和 EXIT_MARGIN_MINUTES 必须为有限非负数")
if hours:
    if margin >= hours * 60:
        sys.exit("EXIT_MARGIN_MINUTES 应小于 WINDOW_HOURS 指定的窗口")
    print(min(time.time() + hours * 3600, float(os.environ.get("OLMOE_SESSION_DEADLINE") or "inf")))
PY
)
  if [[ -n $deadline ]]; then export OLMOE_SESSION_DEADLINE="$deadline"; fi
fi
world=$("$PYTHON_BIN" -c 'import torch; print(torch.cuda.device_count())')
positive "可见 CUDA GPU 数" "$world"
launch() {
  if [[ ${1:-} == train.py ]]; then
    shift
    set -- "$worker_entry" train "$@"
  fi
  "$PYTHON_BIN" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node="$world" "$@"
}
if [[ -v OPTIMIZER_OFFLOAD ]]; then offload=$OPTIMIZER_OFFLOAD
elif [[ $world == 1 && $action != smoke ]]; then offload=cpu
else offload=none
fi
case "$offload" in cpu|none) ;; *) fail "OPTIMIZER_OFFLOAD 可选 cpu 或 none";; esac
if [[ $action == check ]]; then
  check_code=$(cat <<'PY'
import os
import torch
import torch.distributed as dist
from quant_sim.quant_linear import gemm, SIMULATION_SCHEMES
rank = int(os.environ["LOCAL_RANK"])
device = torch.device("cuda", rank)
torch.cuda.set_device(device)
if not torch.cuda.is_bf16_supported(including_emulation=False):
    raise RuntimeError(f"{device}: 当前设备和 PyTorch wheel 不支持原生 BF16")
dist.init_process_group("nccl", device_id=device)
try:
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    a = torch.ones((32, 32), dtype=torch.bfloat16, device=device)
    for scheme in SIMULATION_SCHEMES:
        out = gemm(a, a.T, scheme, lhs_is_dy=True, backend="native_bf16")
        if out.dtype != torch.float32 or not torch.isfinite(out).all():
            raise RuntimeError(f"{device}: {scheme} 原生 GEMM 检查失败")
        if scheme == "bf16":
            torch.testing.assert_close(out, torch.full_like(out, 32), rtol=0, atol=0)
    v = torch.tensor([rank + 1], device=device)
    dist.all_reduce(v)
    assert v.item() == dist.get_world_size() * (dist.get_world_size() + 1) // 2
    if rank == 0:
        p = torch.nn.Parameter(torch.ones(1, device="cpu" if os.environ["CHECK_OFFLOAD"] == "cpu" else device))
        if os.environ["CHECK_OFFLOAD"] == "cpu":
            from deepspeed.ops.adam import DeepSpeedCPUAdam
            optimizer = DeepSpeedCPUAdam([p], lr=0.01)
        else:
            optimizer = torch.optim.AdamW([p], lr=0.01)
        p.grad = torch.ones_like(p)
        optimizer.step()
        assert .9 < p.item() < 1
        del optimizer
        print("PASS", dist.get_world_size(), "GPU;", torch.cuda.get_device_name(),
              "torch", torch.__version__, "CUDA", torch.version.cuda, "optimizer offload", os.environ["CHECK_OFFLOAD"])
    dist.barrier()
finally:
    dist.destroy_process_group()
PY
)
  export CHECK_OFFLOAD="$offload"
  launch --no-python "$PYTHON_BIN" -c "$check_code"
  exit 0
fi
common=(--backend zero3 --precision-backend native_bf16 --optimizer-offload "$offload" --eval-mode same --seed "$seed")
common+=(--diag-every "${DIAG_EVERY:-64}" --diag-elements "${DIAG_ELEMENTS:-4096}" --diag-detailed --temporal-dtype "${TEMPORAL_DTYPE:-float64}"
         --diag-layers "${DIAG_LAYERS:-auto}" --diag-experts "${DIAG_EXPERTS:-auto}"
         --kl-snapshots "${KL_SNAPSHOTS:-8}" --kl-positions "${KL_POSITIONS:-16}"
         --kl-weight-samples "${KL_WEIGHT_SAMPLES:-65536}")
if [[ $action == smoke ]]; then
  [[ $# -le 1 ]] || fail "用法：bash run_b200_workerfix_r2.sh smoke [格式]"
  scheme=${1:-hif4_thr_3mm}; validate_scheme "$scheme"
  smoke_data="$OLMOE_WORK/data/native-smoke-$world"
  smoke_run="$OLMOE_WORK/runs/native-smoke-$world-$offload-temporal-v3/seed$seed/$scheme"
  "$PYTHON_BIN" prepare_data.py --synthetic --train-tokens "$((128 * world))" \
    --valid-tokens "$((32 * world))" --output "$smoke_data"
  args=(train.py "${common[@]}" --data "$smoke_data" --output "$smoke_run" --scheme "$scheme"
        --diag-every 1 --preset tiny --steps 4 --seq-len 32 --micro-batch 1 --accum 1 --warmup-steps 1
        --eval-every 4 --eval-batches 1 --save-every 2 --save-minutes 0 --keep-checkpoints 2)
  launch "${args[@]}" --stop-after 2 --resume auto
  launch "${args[@]}" --resume required
  exit 0
fi
if [[ $action == all ]]; then
  [[ $# == 0 ]] || fail "用法：bash run_b200_workerfix_r2.sh all"
  selected=("${schemes[@]}")
else
  [[ $# == 1 ]] || fail "用法：bash run_b200_workerfix_r2.sh train <格式>"
  validate_scheme "$1"
  selected=("$1")
fi
per_micro=$((world * micro))
stop_args=()
if [[ -n ${STOP_AFTER:-} ]]; then
  [[ $action == train ]] || fail "STOP_AFTER 仅用于 train 单条轨迹"
  positive STOP_AFTER "$STOP_AFTER"
  (( STOP_AFTER <= steps )) || fail "STOP_AFTER 不能大于 STEPS"
  stop_args=(--stop-after "$STOP_AFTER")
fi
(( global_batch % per_micro == 0 )) || fail "GLOBAL_BATCH=$global_batch 必须能被 GPU数×MICRO_BATCH=$per_micro 整除；可显式设置 GLOBAL_BATCH 后重新准备相应 token 预算。"
eval_batches=${EVAL_BATCHES:-$((valid_tokens / (per_micro * seq_len)))}
positive EVAL_BATCHES "$eval_batches"
[[ -f $data/manifest.json ]] || fail "未找到 $data/manifest.json。请使用同一组参数执行 bash run_b200_workerfix_r2.sh data。"
for scheme in "${selected[@]}"; do
  echo "启动 $scheme，语料 $corpus，GPU=$world 全局 batch=$global_batch，计划 $train_tokens 个预测 token，输出 $root/$scheme"
  launch train.py "${common[@]}" --preset official --corpus "$corpus" --data "$data" --output "$root/$scheme" --scheme "$scheme" \
    --steps "$steps" --seq-len "$seq_len" --micro-batch "$micro" --accum "$((global_batch / per_micro))" \
    --lr "${BASE_LR:-4e-4}" "${schedule_args[@]}" --grad-clip 1 --weight-decay 0.1 \
    --eval-every "${EVAL_EVERY:-256}" --eval-batches "$eval_batches" --save-every "${SAVE_EVERY:-0}" \
    --save-minutes "${SAVE_MINUTES:-30}" --walltime-hours "$window" --exit-margin-minutes "$margin" \
    --keep-checkpoints "${KEEP_CHECKPOINTS:-1}" --resume auto "${stop_args[@]}"
  if [[ $action == all ]]; then
    # A paused scheme may be fully trained while its final evaluation is still pending.
    result=$("$PYTHON_BIN" -c 'from pathlib import Path; import sys; from train import run_finished; print(int(run_finished(Path(sys.argv[1]))))' "$root/$scheme")
    if [[ $result != 1 ]]; then echo "$scheme 已暂停，再次运行 all 自动继续。"; exit 0; fi
  fi
done
if [[ $action == all ]]; then "$PYTHON_BIN" report.py --root "$root"; fi
