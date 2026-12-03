#!/usr/bin/env bash
set -euo pipefail

tool_dir=$(cd -- "$(dirname -- "$0")" && pwd -P)
action=${1:-help}
if (( $# )); then shift; fi
export OLMOE_WORK="${OLMOE_WORK:-/mnt/olmoe-b200/$(id -un)/olmoe-work}"
code="${OLMOE_CODE:-$tool_dir/../olmoe_native}"
run="${BF_RUN:-$OLMOE_WORK/runs/olmoe0924-native-mix-100663296/seed6198/bf16}"
py="${PYTHON_BIN:-$OLMOE_WORK/envs/olmoe-b200/bin/python}"
seed_dir=$(dirname -- "$run")
reports="${REPORT_DIR:-$OLMOE_WORK/reports/$(basename -- "$(dirname -- "$seed_dir")")/$(basename -- "$seed_dir")}"
export PYTHONDONTWRITEBYTECODE=1

case "$action" in
  help|-h|--help)
    cat <<'HELP'
bash analyze.sh history          CPU 导出 BF16 历史实测分布、训练和验证结果
bash analyze.sh native-report    CPU 生成原项目的各格式配对报告
bash analyze.sh check            CPU 核对终点回放所用数据和 checkpoint
bash analyze.sh replay           用已分配的四张卡做一次终点 shadow 回放
bash analyze.sh plot-replay      生成该终点回放的离线交互图册
可用 BF_RUN、OLMOE_CODE、OLMOE_WORK、PYTHON_BIN、REPORT_DIR、REPLAY_OUT 覆盖路径。
HELP
    exit 0 ;;
esac
if [[ ! -x "$py" ]]; then
  echo "找不到解释器 $py，请将 PYTHON_BIN 设为原训练环境的 Python 绝对路径。" >&2
  exit 2
fi
case "$action" in
  history)
    exec "$py" "$tool_dir/bf16_history.py" --run "$run" --out "$reports/bf16_history.xlsx" "$@" ;;
  native-report)
    exec "$py" "$code/diagnostic_report.py" --root "$seed_dir" --csv "$@" ;;
  check|replay|plot-replay)
    tag=$(cat -- "$run/checkpoints/latest")
    out="${REPLAY_OUT:-$reports/post_update_$tag}"
    if [[ "$action" == plot-replay ]]; then
      exec "$py" "$tool_dir/plot_pretrain.py" "$out/diagnostics.xlsx" --trajectory shadow --by-module --out "$out/plots" "$@"
    fi
    options=(--code "$code" --run "$run" --tag "$tag" --out "$out" --max-elements 4096)
    if [[ "$action" == check ]]; then
      exec "$py" "$tool_dir/replay_final.py" "${options[@]}" --check-only "$@"
    fi
    world=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["world"])' "$run/run.json")
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" HF_HOME="${HF_HOME:-$OLMOE_WORK/hf}"
    export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$OLMOE_WORK/torch_extensions}"
    exec "$py" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node="$world" \
      "$tool_dir/replay_final.py" "${options[@]}" "$@" ;;
  *) echo "未知子命令 $action，可运行 bash analyze.sh help" >&2; exit 2 ;;
esac
