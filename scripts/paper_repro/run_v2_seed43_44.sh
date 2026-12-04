#!/usr/bin/env bash
# Two independent GPU lanes; each lane runs its models/seeds/tasks sequentially.
set -euo pipefail
if (( $# != 2 )); then
    echo "Usage: bash scripts/paper_repro/run_v2_seed43_44.sh GPU_IMFP GPU_OTHERS" >&2
    exit 2
fi
kit=$(cd "$(dirname "$0")" && pwd)
project=$(cd "$kit/../.." && pwd)
export PAPER_ROOT=${PAPER_ROOT:-"$HOME/wuzhencheng/projects/reproduction"}
export PAPER_DATA=${PAPER_V2_DATA:-"$HOME/wuzhencheng/projects/MFP-Nova/data/therapeutic_2025_v2"}
export PAPER_MODERN=${PAPER_MODERN:-"$HOME/.conda/envs/repro-modern/bin/python"}
export PAPER_IMFP=${PAPER_IMFP:-"$HOME/.conda/envs/repro-imfp/bin/python"}
export PAPER_SA_FEATURE_SOURCE=${PAPER_V2_SA_CACHE:-"$PAPER_ROOT/clustered_runs/traditional5_seed42_20261112_115430/SA-MTP-single/major15"}
export PAPER_OUT=${PAPER_SUPPLEMENT_OUT:-"$project/runs/paper_v2_global_s43_s44_$(date +%Y%m%d_%H%M%S)"}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
export PYTHONPATH="$project/src${PYTHONPATH:+:$PYTHONPATH}"
export PAPER_KIT="$kit"
cd "$project"
"$PAPER_MODERN" - <<'PY'
import os
from mfp_nova.data import PeptideData
for task, expected in (("major15", [39478, 8534, 8187]), ("fine39", [39455, 8529, 8180])):
    data = PeptideData(os.environ["PAPER_DATA"], task)
    counts = [len(data.indices(s)) for s in ("train", "val", "test")]
    if counts != expected:
        raise ValueError(f"Wrong v2 input: {task}: {counts}")
    print(task, counts, flush=True)
PY
mkdir -p "$(dirname "$PAPER_OUT")"
mkdir "$PAPER_OUT"
printf 'lane\tgpu\tpid\tlog\n' > "$PAPER_OUT/jobs.tsv"
launch() {
    local gpu="$1" lane="$2"
    shift 2
    CUDA_VISIBLE_DEVICES="$gpu" nohup bash -c '
        set -euo pipefail
        for model in "$@"; do
            python="$PAPER_MODERN"
            if [[ "$model" == iMFP-LG ]]; then python="$PAPER_IMFP"; fi
            for seed in 43 44; do
                extra=()
                if [[ "$model" == SA-MTP-single ]]; then
                    extra+=(--sa-feature-source "$PAPER_SA_FEATURE_SOURCE")
                fi
                if [[ "$model" == METFAN && "$seed" == 44 ]]; then
                    extra+=(--metfan-feature-source "$PAPER_OUT/seed43/METFAN")
                fi
                echo "START $model seed=$seed $(date -Iseconds) GPU=$CUDA_VISIBLE_DEVICES"
                "$python" -u "$PAPER_KIT/run_clustered.py" "$model" \
                    --paper-root "$PAPER_ROOT" --data-root "$PAPER_DATA" \
                    --output "$PAPER_OUT/seed$seed" --tasks major15 fine39 \
                    --seed "$seed" --metric-suite traditional5 "${extra[@]}"
                echo "DONE $model seed=$seed $(date -Iseconds)"
            done
        done
    ' paper-seed-lane "$@" >"$PAPER_OUT/$lane.log" 2>&1 < /dev/null &
    printf '%s\t%s\t%s\t%s\n' "$lane" "$gpu" "$!" "$PAPER_OUT/$lane.log" | tee -a "$PAPER_OUT/jobs.tsv"
}
launch "$1" imfp iMFP-LG
launch "$2" others METFAN SA-MTP-single AMCL TheraPep-AI
printf '\nRUN=%s\n' "$PAPER_OUT"
printf 'Progress: tail -n 20 -F "%s"/*.log\n' "$PAPER_OUT"
printf 'Export each seed: "%s" "%s/summarize_clustered.py" --output "%s/seed43" --data-root "%s"\n' \
    "$PAPER_MODERN" "$kit" "$PAPER_OUT" "$PAPER_DATA"
