#!/usr/bin/env bash
# Forward validation, data preparation and every original trainer option. Only
# torchrun worker entry points for the selected experiment gain the observer.
set -euo pipefail
if [[ ${1:-} == -m && ${2:-} == torch.distributed.run ]]; then
  args=("$@")
  for ((i=2; i<${#args[@]}; i++)); do
    case ${args[i]##*/} in
      sft_train.py|train.py|replay_final.py)
        exec "$OLMOE_APPLIED_PYTHON" "${args[@]:0:i}" "$OLMOE_APPLIED_WORKER" "${args[@]:i}" ;;
    esac
  done
fi
exec "$OLMOE_APPLIED_PYTHON" "$@"
