#!/usr/bin/env bash
# One independent model per GPU; major15 then fine39 on that GPU.
set -euo pipefail

if (( $# < 1 || $# > 5 )); then
    echo "Usage: bash scripts/paper_repro/run_clustered_v100.sh GPU1 [GPU2 ... GPU5]" >&2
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
export PAPER_SUITE=${PAPER_SUITE:-traditional5}
export PAPER_OUT=${PAPER_OUT:-"$project/runs/paper_v2_${PAPER_SUITE}_s${PAPER_SEED}_$(date +%Y%m%d_%H%M%S)"}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-$OMP_NUM_THREADS}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
export PYTHONPATH="$project/src${PYTHONPATH:+:$PYTHONPATH}"
export PAPER_TASKS=${PAPER_TASKS:-"major15 fine39"}
export PAPER_MODELS=${PAPER_MODELS:-"iMFP-LG METFAN SA-MTP-single AMCL TheraPep-AI"}
read -r -a models <<< "$PAPER_MODELS"
cd "$project"

# These are the environments and patched repositories used in the completed runs.
for model in "${models[@]}"; do
    python="$PAPER_MODERN"
    case "$model" in
        iMFP-LG) python="$PAPER_IMFP"; repo=iMFP-LG ;;
        SA-MTP-single) repo=SA-MTP ;;
        TheraPep-AI) repo=tq-therapep-ai ;;
        METFAN|AMCL) repo="$model" ;;
        *) echo "Unknown model: $model" >&2; exit 2 ;;
    esac
    [[ -x "$python" ]] || { echo "Missing interpreter: $python" >&2; exit 1; }
    [[ -d "$PAPER_ROOT/$repo" ]] || { echo "Missing author repository: $PAPER_ROOT/$repo" >&2; exit 1; }
    if [[ "$model" == METFAN && "$PAPER_SUITE" == jaccard ]]; then
        git -C "$PAPER_ROOT/$repo" apply --reverse --check --ignore-space-change \
            "$kit/metfan_jaccard.patch" 2>/dev/null ||
        git -C "$PAPER_ROOT/$repo" apply --ignore-space-change "$kit/metfan_jaccard.patch"
    fi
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
            if [[ -n "${PAPER_EPOCHS:-}" ]]; then extra+=(--epochs "$PAPER_EPOCHS"); fi
            if [[ "$model" == SA-MTP-single && -n "${PAPER_SA_FEATURE_SOURCE:-}" ]]; then
                extra+=(--sa-feature-source "$PAPER_SA_FEATURE_SOURCE")
            fi
            if [[ "$model" == METFAN && -n "${PAPER_METFAN_FEATURE_SOURCE:-}" ]]; then
                extra+=(--metfan-feature-source "$PAPER_METFAN_FEATURE_SOURCE")
            fi
            echo "START $model $(date -Iseconds) GPU=$CUDA_VISIBLE_DEVICES"
            "$python" -u "$PAPER_KIT/run_clustered.py" "$model" \
                --paper-root "$PAPER_ROOT" --data-root "$PAPER_DATA" \
                --tasks "${tasks[@]}" --metric-suite "$PAPER_SUITE" \
                --seed "$PAPER_SEED" --output "$PAPER_OUT" "${extra[@]}"
            echo "DONE $model $(date -Iseconds)"
        done
    ' paper-lane "$@" >"$PAPER_OUT/$lane.log" 2>&1 < /dev/null &
    printf '%s\t%s\t%s\t%s\n' "$lane" "$gpu" "$!" "$PAPER_OUT/$lane.log" | tee -a "$PAPER_OUT/jobs.tsv"
}

printf 'lane\tgpu\tpid\tlog\n' > "$PAPER_OUT/jobs.tsv"
queues=()
for ((i=0; i<${#models[@]}; i++)); do
    slot=$i
    if [[ "${PAPER_QUEUE_MODE:-last}" == round_robin ]]; then
        slot=$((i % ${#gpus[@]}))
    elif (( slot >= ${#gpus[@]} )); then
        slot=$((${#gpus[@]} - 1))
    fi
    queues[$slot]="${queues[$slot]:-} ${models[$i]}"
done
for ((i=0; i<${#queues[@]}; i++)); do
    read -r -a lane_models <<< "${queues[$i]}"
    case "${lane_models[0]}" in
        iMFP-LG) lane=imfp ;;
        METFAN) lane=metfan ;;
        SA-MTP-single) lane=sa ;;
        AMCL) lane=amcl ;;
        TheraPep-AI) lane=therapep-ai ;;
    esac
    if (( ${#lane_models[@]} > 1 )); then lane="$lane-queue"; fi
    launch_lane "${gpus[$i]}" "$lane" "${lane_models[@]}"
done
printf '\nRUN=%s\n' "$PAPER_OUT"
printf 'Progress: tail -n 25 -F "%s"/*.log\n' "$PAPER_OUT"
printf 'Export: "%s" "%s/summarize_clustered.py" --output "%s" --data-root "%s"\n' \
    "$PAPER_MODERN" "$kit" "$PAPER_OUT" "$PAPER_DATA"
