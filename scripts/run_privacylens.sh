#!/usr/bin/env bash
set -euo pipefail
project=/juice6/u/jshe/cs283_project_stanford
runtime=/juice6/scr6/nlp/interp-models/emergent_partner_grid/llm_expts
case "$1" in
  olmo7_base|qwen35_9b|inkling) ;;
  *) echo "Model is outside the active study: $1" >&2; exit 2 ;;
esac
export TMPDIR=/tmp
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export VLLM_USE_FLASHINFER_SAMPLER=0
export HF_HOME="$runtime/cache/huggingface"
export XDG_CACHE_HOME="$project/runs/cache"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton/$1"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor/$1"
export VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm/$1"
mkdir -p "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT"
cd "$project"
nvidia-smi
worker="$project/scripts/eval_privacylens.py"
if [[ "$1" == inkling ]]; then
  exec apptainer exec --nv --bind "$project:$project,$runtime:$runtime" \
    "$runtime/containers/inkling-2-mini.sif" python3 "$worker" \
    --model "$1" --stage "$2" --run-dir "$3" "${@:4}"
fi
export CUDA_HOME="$runtime/envs/inference/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$runtime/envs/inference/bin:$CUDA_HOME/bin:$PATH"
exec "$runtime/envs/inference/bin/python" "$worker" \
  --model "$1" --stage "$2" --run-dir "$3" "${@:4}"
