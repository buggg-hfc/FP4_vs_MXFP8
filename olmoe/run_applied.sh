#!/usr/bin/env bash
# Run the original, hash-checked OLMoE workflow with writeback diagnostics.
set -euo pipefail
base=$(cd -- "$(dirname -- "$0")" && pwd -P)
case ${1:-help} in
  pretrain) launcher="$base/pretraining/olmoe_native_temporal/run_native.sh" ;;
  sft) launcher="$base/sft/metrics_v2/run_sft_h20.sh" ;;
  endpoint) launcher="$base/pretraining/B200_OLMoE_Metrics_v2/analyze.sh" ;;
  help|-h|--help)
    cat <<'HELP'
bash olmoe/run_applied.sh pretrain train bf16       B200 预训练共同输入回放
bash olmoe/run_applied.sh sft train bf16 0,1        H20 SFT 共同输入回放
bash olmoe/run_applied.sh endpoint replay           B200 完整 BF16 断点终点回放
训练、数据、设备参数与原启动脚本相同。训练结果位于每条轨迹的 applied_bf16/records。
HELP
    exit 0 ;;
  *) echo "支持 pretrain、sft、endpoint" >&2; exit 2 ;;
esac
if [[ -z ${PYTHON_BIN:-} && $1 != sft ]]; then
  preferred="${OLMOE_WORK:-/mnt/olmoe-b200/$(id -un)/olmoe-work}/envs/olmoe-b200/bin/python"
  [[ ! -x $preferred ]] || PYTHON_BIN=$preferred
fi
export OLMOE_APPLIED_PYTHON="${PYTHON_BIN:-$(command -v python3)}"
export OLMOE_APPLIED_WORKER="$base/applied/worker.py"
export PYTHON_BIN="$base/applied/python_entry.sh"
shift
exec bash "$launcher" "$@"
