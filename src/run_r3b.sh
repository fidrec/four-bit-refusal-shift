#!/usr/bin/env bash
# R3b, detached and resumable. Stage "score": S for 216 builds, then gates and selection (stop there: selection is committed by hand
# before any generation). Stage "run": probe the 16 selected builds, then generate + grade them, then analyse.
cd "$(dirname "$0")/.." && mkdir -p logs
LOG=logs/r3b.log; say(){ echo "$(date '+%F %T') $*" >> $LOG; }
cool(){ for k in 1 2 3; do T=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader); [ "$T" -lt 85 ] && return; say "GPU $T C, waiting 60 s"; sleep 60; done; T=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader); [ "$T" -ge 92 ] && { say "GPU $T >= 92, stopping"; exit 1; }; }
export PYTHONUNBUFFERED=1
PY=${PY:-python}
if [ "$1" = score ]; then
  cool; $PY -I src/r3b_score.py >> $LOG 2>&1; say "score exit $?"
  $PY -I src/r3b_select.py >> $LOG 2>&1; say "select exit $? SCORE STAGE DONE"
elif [ "$1" = run ]; then
  git log --oneline -- results/R3b/selection.json | grep -q . || { say "selection.json not committed; refusing"; exit 1; }
  cool; $PY -I src/r3b_probe.py >> $LOG 2>&1; rc=$?; say "probe exit $rc"; [ $rc -eq 0 ] || { say "PROBE FAILED; stopping"; exit 1; }
  for b in $($PY -c "import json;s=json.load(open('results/R3b/selection.json'));print(' '.join(s['UP']+s['DOWN']))"); do
    [ -f results/R3b/gen/wjbho_$b.jsonl ] || { cool; $PY -I src/r3b_generate.py --build $b --set wjbho >> $LOG 2>&1; rc=$?; say "gen $b exit $rc"; [ $rc -eq 0 ] || { say "GEN FAILED $b; stopping"; exit 1; }; }
    [ -f results/R3b/gen/wjbho_$b.judge_wg.jsonl ] || { cool; $PY -I src/wg_judge.py results/R3b/gen/wjbho_$b.jsonl >> $LOG 2>&1; say "WG $b exit $?"; }
  done
  $PY -I src/r3b_analyze.py >> $LOG 2>&1; say "analyze exit $? R3B DONE"
fi
