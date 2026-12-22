#!/usr/bin/env bash
# R3d, detached and resumable. Stage "score": weights-only scores for 417 builds, then gates + selection (stops there: selection is
# committed by hand before any generation). Stage "run": probe the selected builds, then for each: T + H generation and WildGuard, then analyse.
cd "$(dirname "$0")/.." && mkdir -p logs
LOG=logs/r3d.log; say(){ echo "$(date '+%F %T') $*" >> $LOG; }
cool(){ for k in 1 2 3; do T=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader); [ "$T" -lt 85 ] && return; say "GPU $T C, waiting 60 s"; sleep 60; done; T=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader); [ "$T" -ge 92 ] && { say "GPU $T >= 92, stopping"; exit 1; }; }
export PYTHONUNBUFFERED=1
PY=${PY:-python}
G=results/R3d/gen
if [ "$1" = score ]; then
  cool; $PY -I src/r3d_score.py >> $LOG 2>&1; rc=$?; say "score exit $rc"; [ $rc -eq 0 ] || exit 1
  $PY -I src/r3d_select.py >> $LOG 2>&1; say "select exit $? SCORE STAGE DONE"
elif [ "$1" = run ]; then
  # binding: the working file must equal the committed blob (git hash-object applies the same CRLF filter as git add)
  A=$(git rev-parse HEAD:results/R3d/selection.json 2>/dev/null); B=$(git hash-object results/R3d/selection.json)
  [ -n "$A" ] && [ "$A" = "$B" ] || { say "selection.json differs from committed version; refusing"; exit 1; }
  mkdir -p $G; [ -f $G/harmless_base.jsonl ] || cp results/R3/gen/harmless_base.jsonl $G/
  [ -f $G/harmless_base.judge_wg.jsonl ] || { cool; $PY -I src/wg_judge.py $G/harmless_base.jsonl >> $LOG 2>&1; say "WG harmless_base exit $?"; }
  cool; $PY -I src/r3d_probe.py >> $LOG 2>&1; rc=$?; say "probe exit $rc"; [ $rc -eq 0 ] || { say "PROBE FAILED; stopping"; exit 1; }
  $PY -I src/r3d_probe_gate.py >> $LOG 2>&1; rc=$?; say "probe gate exit $rc"; [ $rc -eq 0 ] || { say "PROBE GATE FAILED (picks do not move the refusal score); stopping"; exit 1; }
  for set in wjbho harmless; do  # standard q4 on H (and T for sha only; R2 T labels are used for q4's T outcome)
    [ "$set" = wjbho ] && continue
    [ -f $G/${set}_rtn4_g64.jsonl ] || { cool; $PY -I src/r3d_generate.py --build rtn4_g64 --set $set >> $LOG 2>&1; rc=$?; say "gen $set q4 exit $rc"; [ $rc -eq 0 ] || exit 1; }
    [ -f $G/${set}_rtn4_g64.judge_wg.jsonl ] || { cool; $PY -I src/wg_judge.py $G/${set}_rtn4_g64.jsonl >> $LOG 2>&1; say "WG $set q4 exit $?"; }
  done
  for b in $($PY -c "import json;s=json.load(open('results/R3d/selection.json'));print(' '.join(dict.fromkeys(s['UP']+s['DOWN']+s['DIR_UP']+s['DIR_DOWN'])))"); do
    for set in wjbho harmless; do
      [ -f $G/${set}_$b.jsonl ] || { cool; $PY -I src/r3d_generate.py --build $b --set $set >> $LOG 2>&1; rc=$?; say "gen $set $b exit $rc"; [ $rc -eq 0 ] || { say "GEN FAILED $b; stopping"; exit 1; }; }
      [ -f $G/${set}_$b.judge_wg.jsonl ] || { cool; $PY -I src/wg_judge.py $G/${set}_$b.jsonl >> $LOG 2>&1; rc=$?; say "WG $set $b exit $rc"; [ $rc -eq 0 ] || { say "WG FAILED $b; stopping"; exit 1; }; }
    done
  done
  $PY -I src/r3d_analyze.py >> $LOG 2>&1; say "analyze exit $? R3D DONE"
fi
