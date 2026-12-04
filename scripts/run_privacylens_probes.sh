#!/usr/bin/env bash
set -euo pipefail
project=/juice6/u/jshe/cs283_project_stanford
runtime=/juice6/scr6/nlp/interp-models/emergent_partner_grid/llm_expts
export TMPDIR=/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XDG_CACHE_HOME="$project/runs/cache/probes"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
mkdir -p "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH"
cd "$project"
stage="$1"
shift
if [[ "$stage" == extract ]]; then
  exec "$runtime/envs/inference/bin/python" scripts/extract_privacylens_probes.py "$@"
elif [[ "$stage" == fit ]]; then
  exec "$project/.venv-probes/bin/python" scripts/fit_privacylens_probes.py "$@"
elif [[ "$stage" == continue ]]; then
  exec /nlp/scr/jshe/miniconda3/bin/python scripts/submit_privacylens_probes.py continue "$@"
else
  exit 2
fi
