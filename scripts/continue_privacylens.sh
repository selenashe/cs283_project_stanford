#!/usr/bin/env bash
set -euo pipefail
export TMPDIR=/tmp
exec /nlp/scr/jshe/miniconda3/bin/python /juice6/u/jshe/cs283_project_stanford/scripts/continue_privacylens.py \
  --run-dir "$1" --model "$2" --after-job "$3"
