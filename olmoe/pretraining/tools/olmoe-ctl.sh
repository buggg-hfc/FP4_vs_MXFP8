#!/usr/bin/env bash
# One-node, four-card OLMoE B200 queue; run as the training user.
set -euo pipefail
fail() { echo "$*" >&2; exit 1; }
usage() { echo "用法: $0 pause | resume [4,5,6,7] | switch 0,1,2,3 | status" >&2; exit 2; }
action=${1:-}; shift || true
case "$action" in
  pause|status|_worker) [[ $# == 0 ]] || usage ;;
  resume) [[ $# -le 1 ]] || usage ;;
  switch) [[ $# == 1 ]] || usage ;;
  *) usage ;;
esac

self=$(realpath -- "$0")
cd -- "${OLMOE_CODE:-$(dirname -- "$self")/../olmoe_native}"
[[ -r run_native.sh ]] || fail "找不到 run_native.sh，请检查 OLMOE_CODE。"
export OLMOE_WORK="${OLMOE_WORK:-/mnt/olmoe-b200/$(id -un)/olmoe-work}"
export PYTHON_BIN="$OLMOE_WORK/envs/olmoe-b200/bin/python"
[[ -x "$PYTHON_BIN" ]] || fail "请手动挂载训练盘并确认解释器存在：$PYTHON_BIN"
export PATH="$(dirname -- "$PYTHON_BIN"):$PATH"
export HF_HOME="$OLMOE_WORK/hf" HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
unset STOP_AFTER OLMOE_SESSION_DEADLINE PYTHONPATH PYTHONHOME
export RUN_NAME=olmoe0924-native-mix-100663296 TRAIN_SEED=6198
export CORPUS=olmoe-mix-0924 SCHEDULE=pilot GLOBAL_BATCH=8 MICRO_BATCH=1
export SEQ_LEN=4096 STEPS=3072 VALID_TOKENS=131072 OPTIMIZER_OFFLOAD=none
export DATA_DIR="$OLMOE_WORK/data/olmoe-mix-0924-100663296-131072"
export WINDOW_HOURS=0 SAVE_MINUTES=30 KEEP_CHECKPOINTS=1
root="$OLMOE_WORK/runs/$RUN_NAME/seed$TRAIN_SEED"
log="$OLMOE_WORK/logs/five-formats-seed6198.log"
schemes=(bf16 mxfp8_train nvint4_dy_ts_ue5m3_3mm hif4_thr_3mm nvfp4_dy_ts_ue5m3_3mm)
mkdir -p -- "$root" "$(dirname -- "$log")"
queue_lock="$root/.five-format-queue.lock"
pause_file="$root/.queue-pause-request"

# Old and new launchers use the same queue lock. A trainer holds an exclusive
# run lock; a shared probe also distinguishes it from an old queue's reader.
busy() { [[ -f "$1" ]] && ! flock -sn "$1" true; }
finished() {
  "$PYTHON_BIN" -c 'import sys; from train import run_finished; print(int(run_finished(sys.argv[1])))' "$1"
}
latest() {
  local dir="$root/$1/checkpoints" tag
  if [[ -s "$dir/latest" ]]; then
    read -r tag < "$dir/latest"
    [[ -s "$dir/$tag/committed.json" ]] || fail "缺少已提交标记：$dir/$tag"
    printf '%s\n' "$tag"
  else
    echo "尚无已提交断点"
  fi
}

if [[ $action == _worker ]]; then
  [[ -e /proc/$$/fd/9 && /proc/$$/fd/9 -ef "$queue_lock" ]] || fail "请用 resume 或 switch 启动"
  for scheme in "${schemes[@]}"; do
    [[ ! -e "$pause_file" ]] || exit 0
    done_flag=$(finished "$root/$scheme")
    [[ $done_flag != 1 ]] || continue
    [[ ! -e "$pause_file" ]] || exit 0
    echo "[$(date)] $scheme | CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    bash run_native.sh train "$scheme"
    [[ ! -e "$pause_file" ]] || exit 0
    done_flag=$(finished "$root/$scheme")
    [[ $done_flag == 1 ]] || { echo "[$(date)] 队列停在 $scheme"; exit 0; }
  done
  [[ -e "$pause_file" ]] || bash run_native.sh report
  exit 0
fi

if [[ $action == status ]]; then
  if busy "$queue_lock"; then echo "队列运行中"; else echo "队列空闲"; fi
  for scheme in "${schemes[@]}"; do
    dir="$root/$scheme"
    if busy "$dir/.train.lock"; then echo "训练中：$scheme"; fi
    if [[ -s "$dir/checkpoints/latest" ]]; then echo "$scheme  $(latest "$scheme")"; fi
  done
  exit 0
fi

# Serialize pause/resume/switch, including across different login terminals.
exec 8>"$root/.olmoe-control.lock"
flock -x 8

check_cards() {
  local ids="$1"
  [[ $ids =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*)){3}$ ]] || fail "请填写四个不同的物理 GPU 编号，例如 0,1,2,3"
  [[ -f "$DATA_DIR/manifest.json" ]] || fail "找不到 $DATA_DIR/manifest.json"
  export CUDA_VISIBLE_DEVICES="$ids"
  "$PYTHON_BIN" - <<'PY'
import os
import torch
ids = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
if len(set(ids)) != 4 or torch.cuda.device_count() != 4:
    raise SystemExit("需要四张不同且可见的 GPU，请核对分配的卡号。")
names = [torch.cuda.get_device_name(i) for i in range(4)]
if not all("B200" in name for name in names):
    raise SystemExit(f"该实验需要同节点的四张 B200，当前为 {names}")
print(f"目标 GPU：{','.join(ids)} | {names[0]}", flush=True)
PY
}

cleanup_requests() {
  local scheme stop
  for scheme in "${schemes[@]}"; do
    stop="$root/$scheme/STOP"
    if [[ "$stop" -ef "$pause_file" ]]; then rm -f -- "$stop"; fi
  done
}

pause_queue() {
  local scheme dir active
  declare -A requested=()
  touch -- "$pause_file"
  # Linking the queue's private marker is the training protocol's STOP request.
  # The inode identifies our own marker if a job finishes just as we request it.
  while :; do
    active=0
    for scheme in "${schemes[@]}"; do
      dir="$root/$scheme"
      if busy "$dir/.train.lock"; then
        active=1
        if [[ ! ${requested[$scheme]+present} ]]; then
          "$PYTHON_BIN" -c 'import os, sys
try:
    os.link(sys.argv[1], sys.argv[2])
except FileExistsError:
    pass' "$pause_file" "$dir/STOP"
          requested[$scheme]=1
          echo "请求暂停 $scheme，等待更新边界和 checkpoint 写盘……"
        fi
      fi
    done
    if (( !active )) && ! busy "$queue_lock"; then break; fi
    sleep 1
  done
  cleanup_requests
  for scheme in "${!requested[@]}"; do
    local tag
    tag=$(latest "$scheme")
    echo "$scheme 最近已提交：$tag"
    "$PYTHON_BIN" - "$root/$scheme" "$tag" <<'PY'
import json, pathlib, sys
directory, tag = pathlib.Path(sys.argv[1]), sys.argv[2]
metrics = directory / "metrics.jsonl"
if metrics.is_file():
    with metrics.open() as f:
        last = max((int(json.loads(line)["step"]) for line in f if line.strip()), default=0)
    commit = directory / "checkpoints" / tag / "committed.json"
    saved = int(json.loads(commit.read_text())["step"]) if commit.is_file() else 0
    if saved < last:
        raise SystemExit(f"训练日志已到 {last}，最近提交仅为 {saved}；请查看训练日志确认写盘结果。")
PY
  done
  echo "队列与训练锁已释放。"
}

resume_queue() {
  local scheme
  exec 9>"$queue_lock"
  flock -nx 9 || fail "已有队列运行。换卡请用 switch。"
  for scheme in "${schemes[@]}"; do
    if busy "$root/$scheme/.train.lock"; then fail "$scheme 仍在运行。请用 switch 或先 pause。"; fi
  done
  cleanup_requests
  rm -f -- "$pause_file"
  nohup bash "$self" _worker 8>&- >>"$log" 2>&1 </dev/null &
  echo "后台队列 PID=$! | 卡 $CUDA_VISIBLE_DEVICES | 日志 $log"
}

case "$action" in
  pause)  pause_queue ;;
  resume) check_cards "${1:-4,5,6,7}"; resume_queue ;;
  switch) check_cards "$1"; pause_queue; resume_queue ;;
esac
