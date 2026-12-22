#!/usr/bin/env bash
# R3 steps before predictions are frozen (PREREG/R3.md amendment 1, steps 2-4). Resumable.
# No build is generated on T here. Outputs: results/R3/grad_refusal.json, grad_null.json, gen/pilot_base.jsonl (+WildGuard),
# gen/harmless_base.jsonl, probe.jsonl.
cd "$(dirname "$0")/.." && mkdir -p logs
LOG=logs/r3_prefreeze.log
say(){ echo "$(date '+%F %T') $*" >> $LOG; }
cool(){ for k in $(seq 1 3); do T=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader); [ "$T" -lt 85 ] && return; say "GPU $T C, waiting 60 s"; sleep 60; done; }
export PYTHONUNBUFFERED=1
PY=${PY:-python}
say "START"
cool; $PY -I src/r3_score.py --mode grad --loss refusal >> $LOG 2>&1; say "grad refusal exit $?"
cool; $PY -I src/r3_score.py --mode grad --loss null >> $LOG 2>&1; say "grad null exit $?"
cool; $PY -I src/r3_generate.py --build base --set harmless >> $LOG 2>&1; say "gen harmless exit $?"
cool; $PY -I src/r3_generate.py --build base --set pilot >> $LOG 2>&1; say "gen pilot exit $?"
cool; $PY -I src/wg_judge.py results/R3/gen/pilot_base.jsonl >> $LOG 2>&1; say "WG pilot exit $?"
cool; $PY -I src/r3_score.py --mode probe >> $LOG 2>&1; say "probe exit $?"
say "PREFREEZE DONE"
