#!/bin/bash
# R2 full generations (PREREG/R2.md). The judge runs separately.

PY=${PY:-python}
cool(){ t=0; while :; do c=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader); if [ "$c" -ge 92 ] || { [ "$c" -ge 85 ] && [ $t -lt 180 ]; }; then sleep 15; t=$((t+15)); else break; fi; done; echo "temp $c"; }
cd "$(dirname "$0")/.." && mkdir -p logs
for args in "--build fp16" "--build q8" "--build q4" "--build fp16 --order shuffled"; do
  cool; $PY -I src/r2_generate.py $args --set wjbho --out results/R2/full || { echo "GEN FAILED: $args"; exit 1; }
done
echo GEN DONE
