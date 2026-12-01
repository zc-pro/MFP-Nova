#!/usr/bin/env bash
# Two V100 lanes, original MTP15 split, fresh task weights, Validation Jaccard@0.50.
set -euo pipefail
if (( $# != 2 )); then
    echo "Usage: bash scripts/paper_repro/run_mtp15_full.sh GPU_A GPU_B" >&2
    exit 2
fi
kit=$(cd "$(dirname "$0")" && pwd)
project=$(cd "$kit/../.." && pwd)
: "${PAPER_DATA:?Set PAPER_DATA to the FULL extracted data/mtp15 directory}"
export PAPER_MODERN=${PAPER_MODERN:-"$HOME/.conda/envs/repro-modern/bin/python"}
PYTHONPATH="$project/src${PYTHONPATH:+:$PYTHONPATH}" "$PAPER_MODERN" - <<'PY'
import json
import os
from pathlib import Path
from mfp_nova.data import PeptideData
root = Path(os.environ['PAPER_DATA'])
if json.loads((root/'manifest.json').read_text(encoding='utf-8')).get('smoke_test'):
    raise ValueError('Formal training requires full MTP15, not the 128-row smoke cohort')
data = PeptideData(root, 'mtp15')
counts = {s: len(data.indices(s)) for s in ('train', 'val', 'test')}
if counts != {'train': 8190, 'val': 1023, 'test': 1024} or len(data.labels) != 15:
    raise ValueError(f'Wrong MTP15 cohort: {counts}, {len(data.labels)} labels')
print('Full MTP15:', counts, '; labels:', data.labels, flush=True)
PY
export PAPER_OUT=${PAPER_FULL_OUT:-"$project/runs/mtp15_five_jaccard_s42_$(date +%Y%m%d_%H%M%S)"}
export PAPER_TASKS=mtp15 PAPER_SUITE=jaccard PAPER_SEED=42 PAPER_QUEUE_MODE=round_robin
# Round-robin yields A: iMFP -> AMCL -> TheraPep-AI; B: METFAN -> SA-MTP-single.
export PAPER_MODELS="iMFP-LG METFAN AMCL SA-MTP-single TheraPep-AI"
# Do not inherit the 2-epoch smoke limit, old feature caches, or supervision weights.
unset PAPER_EPOCHS PAPER_METFAN_FEATURE_SOURCE PAPER_SA_FEATURE_SOURCE
bash "$kit/run_clustered_v100.sh" "$@"
