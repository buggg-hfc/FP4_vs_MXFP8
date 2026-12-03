#!/usr/bin/env bash
# Launch in the conda environment used for the original BF16 replay.
set -eu
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
run=${RUN_DIR:-/data/lz/jia_austin_data/deepseek_bf16_pseudoquant_gpu_fast_ulpfix}
action=${1:-full}
if (( $# )); then shift; fi
py=${PYTHON:-python3}
report="$here/report"
[[ -d "$report" ]] || report="$here/DeepSeek_Overall_Errors_v4.pyz"
case "$action" in
  report)
    exec "$py" -u "$report" --run "$run" "$@" ;;
  full)
    if (( $# )); then
      echo '全量运行不接受筛选参数。若需选取位置，请使用 subset。' >&2
      exit 2
    fi
    "$py" -u "$here/run_full_bands.py" --run "$run" --replay-tool "$here/DeepSeek_BF16_PseudoQuant" --device cuda --gpus "${GPUS:-0,1,2,3,4,5,6,7}" --blas-threads "${BLAS_THREADS:-6}"
    exec "$py" -u "$report" --run "$run" ;;
  subset)
    exec "$py" -u "$here/run_full_bands.py" --run "$run" --replay-tool "$here/DeepSeek_BF16_PseudoQuant" --device cuda --gpus "${GPUS:-0}" --blas-threads "${BLAS_THREADS:-6}" "$@" ;;
  *)
    echo '用法 bash run.sh full | report [总体页参数] | subset [补算范围参数]' >&2
    exit 2 ;;
esac
