#!/usr/bin/env bash
# Run all five real author models and real PLM/SS2 features on the common tiny cohort.
set -euo pipefail
kit=$(cd "$(dirname "$0")" && pwd)
project=$(cd "$kit/../.." && pwd)
: "${PAPER_DATA:?Set PAPER_DATA to the extracted data/mtp15 smoke input directory}"
export PAPER_MODERN=${PAPER_MODERN:-"$HOME/.conda/envs/repro-modern/bin/python"}
export PAPER_OUT=${PAPER_SMOKE_OUT:-"$project/runs/mtp15_five_smoke_s42_$(date +%Y%m%d_%H%M%S)"}
export PAPER_MODELS="iMFP-LG METFAN SA-MTP-single AMCL TheraPep-AI"
export PAPER_TASKS=mtp15 PAPER_SUITE=jaccard PAPER_SEED=42 PAPER_EPOCHS=2
# Prior v2 caches belong to different rows and must not be inherited by this batch.
unset PAPER_METFAN_FEATURE_SOURCE PAPER_SA_FEATURE_SOURCE
bash "$kit/run_clustered_v100.sh" "$@"
echo "Check: \"$PAPER_MODERN\" \"$kit/check_paper_smoke.py\" --output \"$PAPER_OUT\" --data-root \"$PAPER_DATA\""
