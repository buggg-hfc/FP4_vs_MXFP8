#!/usr/bin/env bash
set -eu
tool=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
run=${1:?请传入原回放结果目录}
py=${PYTHON:-python3}
gpus=${GPUS:-0,1,2,3,4,5,6,7}
threads=${BLAS_THREADS:-6}
"$py" -u "$tool/kit/run_full_bands.py" --run "$run" --replay-tool "$tool/kit/DeepSeek_BF16_PseudoQuant" --device cuda --gpus "$gpus" --blas-threads "$threads"
"$py" -u "$tool/dy_supplement.py" --run "$run" --device cuda --gpus "$gpus" --blas-threads "$threads"
exec "$py" -u "$tool/export_grouped.py" --run "$run"
