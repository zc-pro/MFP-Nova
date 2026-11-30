#!/usr/bin/env bash
# One independent model per GPU; major15 then fine39 on that GPU.
set -euo pipefail

if (( $# != 4 && $# != 5 )); then
    echo "Usage: bash scripts/paper_repro/run_clustered_v100.sh GPU1 GPU2 GPU3 GPU4 [GPU5]" >&2
    exit 2
fi
gpus=("$@")
kit=$(cd "$(dirname "$0")" && pwd)
project=$(cd "$kit/../.." && pwd)
export PAPER_ROOT=${PAPER_ROOT:-"$HOME/wuzhencheng/projects/reproduction"}
export PAPER_DATA=${PAPER_DATA:-"$project/data/therapeutic_2025_v2"}
export PAPER_MODERN=${PAPER_MODERN:-"$HOME/.conda/envs/repro-modern/bin/python"}
export PAPER_IMFP=${PAPER_IMFP:-"$HOME/.conda/envs/repro-imfp/bin/python"}
export PAPER_SEED=${PAPER_SEED:-42}
export PAPER_OUT=${PAPER_OUT:-"$project/runs/paper_v2_traditional5_s${PAPER_SEED}_$(date +%Y%m%d_%H%M%S)"}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-$OMP_NUM_THREADS}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
export PYTHONPATH="$project/src${PYTHONPATH:+:$PYTHONPATH}"
export PAPER_TASKS=${PAPER_TASKS:-"major15 fine39"}
cd "$project"

# These are the environments and patched repositories used in the completed runs.
for python in "$PAPER_MODERN" "$PAPER_IMFP"; do
    [[ -x "$python" ]] || { echo "Missing interpreter: $python" >&2; exit 1; }
done
for repo in METFAN iMFP-LG AMCL SA-MTP tq-therapep-ai; do
    [[ -d "$PAPER_ROOT/$repo" ]] || { echo "Missing author repository: $PAPER_ROOT/$repo" >&2; exit 1; }
done
mkdir -p "$(dirname "$PAPER_OUT")"
mkdir "$PAPER_OUT"
export PAPER_KIT="$kit"

launch_lane() {
    local gpu="$1" lane="$2"
    shift 2
    CUDA_VISIBLE_DEVICES="$gpu" nohup bash -c '
        set -euo pipefail
        read -r -a tasks <<< "$PAPER_TASKS"
        for model in "$@"; do
            python="$PAPER_MODERN"
            if [[ "$model" == iMFP-LG ]]; then python="$PAPER_IMFP"; fi
            extra=()
            if [[ "$model" == SA-MTP-single && -n "${PAPER_SA_FEATURE_SOURCE:-}" ]]; then
                extra+=(--sa-feature-source "$PAPER_SA_FEATURE_SOURCE")
            fi
            echo "START $model $(date -Iseconds) GPU=$CUDA_VISIBLE_DEVICES"
            "$python" -u "$PAPER_KIT/run_clustered.py" "$model" \
                --paper-root "$PAPER_ROOT" --data-root "$PAPER_DATA" \
                --tasks "${tasks[@]}" --seed "$PAPER_SEED" --output "$PAPER_OUT" "${extra[@]}"
            echo "DONE $model $(date -Iseconds)"
        done
    ' paper-lane "$@" >"$PAPER_OUT/$lane.log" 2>&1 < /dev/null &
    printf '%s\t%s\t%s\t%s\n' "$lane" "$gpu" "$!" "$PAPER_OUT/$lane.log" | tee -a "$PAPER_OUT/jobs.tsv"
}

printf 'lane\tgpu\tpid\tlog\n' > "$PAPER_OUT/jobs.tsv"
launch_lane "${gpus[0]}" imfp iMFP-LG
launch_lane "${gpus[1]}" metfan METFAN
launch_lane "${gpus[2]}" sa SA-MTP-single
if (( ${#gpus[@]} == 5 )); then
    launch_lane "${gpus[3]}" amcl AMCL
    launch_lane "${gpus[4]}" therapep-ai TheraPep-AI
else
    # AMCL is relatively short; the fifth model follows it on the fourth GPU.
    launch_lane "${gpus[3]}" amcl-therapep-ai AMCL TheraPep-AI
fi
printf '\nRUN=%s\n' "$PAPER_OUT"
printf 'Progress: tail -n 25 -F "%s"/*.log\n' "$PAPER_OUT"
printf 'Export: "%s" "%s/summarize_clustered.py" --output "%s" --data-root "%s"\n' \
    "$PAPER_MODERN" "$kit" "$PAPER_OUT" "$PAPER_DATA"
