#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")"
base=/data/deepseek
data_root=${DATA_ROOT:-$base/DeepSeekV41_10L_8NPU_BF16_MXFP8_30steps_capture_1_15_30}
result_root=${RESULT_ROOT:-$base/deepseek_numeric_v2_results}
python_exe=${PYTHON:-python3}
mode=${1:---help}
if (( $# )); then shift; fi

case "$mode" in
  smoke)
    filters=(--steps 1 --ranks 2 --layers 0 --components attn.wq_a --progress-every 1)
    ;;
  full)
    filters=()
    ;;
  verify)
    exec "$python_exe" verify_schema2.py --root "$data_root" \
      --out "$result_root/schema2_decode_check.json" --work-dir "$result_root/work" "$@"
    ;;
  temporal)
    # Limit the on-disk FP64 accumulators to one representative module.
    filters=(--steps 1,15,30 --ranks 2 --layers 0 --components attn.wq_a --roles W \
      --phases forward --temporal --progress-every 1)
    ;;
  dw)
    exec "$python_exe" replay_gemm.py --root "$data_root" --out "$result_root/dw" \
      --steps 1,15,30 --rank 2 --layer 0 --component attn.wq_a --temporal \
      --dw-comparison training-trajectories "$@"
    ;;
  simulate)
    exec "$python_exe" simulate.py --report "$result_root/smoke/report" \
      --out "$result_root/simulation" --steps 1 --ranks 2 --layers 0 \
      --components attn.wq_a --roles A --phases forward --method auto "$@"
    ;;
  -h|--help)
    echo '用法：bash run_capture.sh smoke|full|verify|temporal|dw|simulate [附加 Python 参数]'
    echo 'smoke 读两条运行的同一位置；full 分析全部原值与单步误差。'
    echo 'temporal 累计一个前向权重的逐坐标误差；dw 累计两条轨迹的局部重算 dW。'
    echo 'simulate 从 smoke 的两个前向激活分布分别生成仿真数据。'
    echo '可以设置 DATA_ROOT、RESULT_ROOT、PYTHON。'
    exit 0
    ;;
  *)
    echo "未知操作 $mode，请运行 bash run_capture.sh --help" >&2
    exit 1
    ;;
esac

out="$result_root/$mode"
rc=0
"$python_exe" analyze.py analyze --root "$data_root" --out "$out" "${filters[@]}" "$@" || rc=$?
if (( rc == 0 || rc == 3 )) && [[ -f "$out/report/summary.json" ]]; then
  "$python_exe" - "$out" <<'PY'
from pathlib import Path
import sys
import zipfile

out = Path(sys.argv[1])
source = out / 'report'
target = out / 'review.zip'
tmp = target.with_suffix('.zip.partial')
with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
    for name in ('summary.json', 'coverage.csv', 'pairing.csv', 'metrics.csv', 'issues.csv'):
        zf.write(source / name, name)
tmp.replace(target)
print(f'复核表 {target}  离线图册 {source / "index.html"}')
PY
fi
exit "$rc"
