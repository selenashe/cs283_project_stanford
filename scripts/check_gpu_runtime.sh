#!/usr/bin/env bash
set -u
runtime=/juice6/scr6/nlp/interp-models/emergent_partner_grid/llm_expts
export TMPDIR=/tmp
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
printf 'Host: %s\n' "$(hostname)"
printf 'CUDA_VISIBLE_DEVICES=%s SLURM_JOB_GPUS=%s\n' "${CUDA_VISIBLE_DEVICES-unset}" "${SLURM_JOB_GPUS-unset}"
nvidia-smi --query-gpu=index,uuid,name --format=csv
"$runtime/envs/inference/bin/python" - <<'PY'
import os,torch
print('HOST',torch.__version__,torch.version.cuda,'visible',os.getenv('CUDA_VISIBLE_DEVICES'),flush=True)
print('HOST available',torch.cuda.is_available(),'count',torch.cuda.device_count(),flush=True)
print('HOST allocation',torch.ones(1,device='cuda'),flush=True)
PY
apptainer exec --nv "$runtime/containers/inkling-2-mini.sif" python3 - <<'PY'
import os,torch
print('CONTAINER',torch.__version__,torch.version.cuda,'visible',os.getenv('CUDA_VISIBLE_DEVICES'),flush=True)
print('CONTAINER available',torch.cuda.is_available(),'count',torch.cuda.device_count(),flush=True)
print('CONTAINER allocation',torch.ones(1,device='cuda'),flush=True)
PY
