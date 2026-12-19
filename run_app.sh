#!/usr/bin/env zsh
export KMP_DUPLICATE_LIB_OK=TRUE
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
source .venv/bin/activate
uvicorn src.api:app --host 127.0.0.1 --port 8000
