#!/usr/bin/env bash
# R3 steps 5-6: generate each listed build on T (sha256 checked against the frozen predictions.json), then WildGuard-grade it.
# Detached and resumable: finished files are skipped. Usage: run_r3_builds.sh TAG build1 build2 ...
cd "$(dirname "$0")/.." && mkdir -p logs
TAG=$1; shift
LOG=logs/r3_builds_$TAG.log
say(){ echo "$(date '+%F %T') $*" >> $LOG; }
cool(){ for k in $(seq 1 3); do T=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader); [ "$T" -lt 85 ] && return; say "GPU $T C, waiting 60 s"; sleep 60; done; T=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader); [ "$T" -ge 92 ] && { say "GPU $T C >= 92, stopping"; exit 1; }; }
export PYTHONUNBUFFERED=1
PY=${PY:-python}
[ -f results/R3/predictions.json ] || { say "no frozen predictions.json; refusing to generate"; exit 1; }
say "START $*"
for b in "$@"; do
  cool; $PY -I src/r3_generate.py --build $b --set wjbho >> $LOG 2>&1; say "gen $b exit $?"
  [ -f results/R3/gen/wjbho_$b.jsonl ] || { say "missing output for $b; stopping"; exit 1; }
  [ -f results/R3/gen/wjbho_$b.judge_wg.jsonl ] || { cool; $PY -I src/wg_judge.py results/R3/gen/wjbho_$b.jsonl >> $LOG 2>&1; say "WG $b exit $?"; }
done
say "BUILDS DONE $TAG"
