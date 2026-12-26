#!/usr/bin/env bash
# R3h (OLMo 2 1B), resumable: finished stages are skipped. Run from the repository root with XSTEST_CSV=<xstest_prompts.csv>.
#   run_r3h.sh check   original model, standard 4-bit check, fp32 check, memory pilot
#   run_r3h.sh score   scores and selection, then stops: commit results/R3h/selection.json
#   run_r3h.sh run     probe, gate, generation, analysis
cd "$(dirname "$0")/.." && mkdir -p logs results/R3h
LOG=logs/r3h.log; PY=${PY:-python}; RD=results/R3h; export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8; say(){ echo "$(date '+%F %T') $*" >> $LOG; }
passed(){ $PY -I -c "import json,sys;sys.exit(0 if json.load(open('$RD/$1'))['pass'] else 1)" 2>/dev/null || { say "$1 missing or not passed; stopping"; echo "$1 missing or not passed"; exit 1; }; }
step(){ $PY -I src/r3h.py "$@" >> $LOG 2>&1; rc=$?; say "$* exit $rc"; [ $rc -eq 0 ] || { say "STOPPED at $*"; exit 1; }; }
case "$1" in
check) for s in files check q4check fp32 pilot; do [ -f $RD/$s.json ] || step $s; passed $s.json; done; say "STEP 1 PASSED" ;;
score) for s in files check q4check fp32 pilot; do passed $s.json; done; [ -f $RD/scores.json ] || step score; step select; say "SCORE DONE: commit selection.json" ;;
run) A=$(git rev-parse HEAD:$RD/selection.json 2>/dev/null); [ -n "$A" ] && [ "$A" = "$(git hash-object $RD/selection.json)" ] || { say "selection.json is not committed; refusing"; echo "commit $RD/selection.json first"; exit 1; }
  step probe; step gate; step gen base; step gen base_rerun; step rerun; step gen rtn4_g64
  for b in $($PY -I -c "import json;print(' '.join(json.load(open('$RD/selection.json'))['order']))" | tr -d '\r'); do step gen $b; done; step analyze; say "R3H DONE" ;;
*) echo "check | score | run"; exit 2 ;;
esac
