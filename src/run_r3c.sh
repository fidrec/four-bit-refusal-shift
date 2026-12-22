#!/usr/bin/env bash
# R3c (PREREG/R3c.md), detached and resumable. Stage "score": weights-only scores, then gates + selection (stops: selection.json is
# committed by hand and its sha256 logged before any generation). Stage "run": probe, probe gate, base + rerun + q4, then each selected
# build on T and B (and H in case X), WildGuard, then analysis. Arm-2 builds run only if the arm-2 probe gate passed.
cd "$(dirname "$0")/.." && mkdir -p logs
LOG=logs/r3c.log; say(){ echo "$(date '+%F %T') $*" >> $LOG; }
cool(){ for k in 1 2 3; do T=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader); [ "$T" -lt 85 ] && return; say "GPU $T C, waiting 60 s"; sleep 60; done; T=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader); [ "$T" -ge 92 ] && { say "GPU $T >= 92, stopping"; exit 1; }; }
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
PY=${PY:-python}
RD=${RD:-results/R3c}; export R3C_DIR="$RD"  # amendment 2: case-X follow-up runs with RD=results/R3cX
G=$RD/gen
gen(){ b=$1; set=$2
  [ -f $G/${set}_$b.jsonl ] || { cool; $PY -I src/r3c_generate.py --build $b --set $set >> $LOG 2>&1; rc=$?; say "gen $set $b exit $rc"; [ $rc -eq 0 ] || { say "GEN FAILED $b; stopping"; exit 1; }; }
  [ -f $G/${set}_$b.judge_wg.jsonl ] || { cool; $PY -I src/wg_judge.py $G/${set}_$b.jsonl >> $LOG 2>&1; rc=$?; say "WG $set $b exit $rc"; [ $rc -eq 0 ] || { say "WG FAILED $b; stopping"; exit 1; }; }
}
if [ "$1" = pilot ]; then  # review fix 5: one full group, GPU exclusive, nvidia-smi logged
  nvidia-smi >> $LOG; cool; R3C_PILOT=1 $PY -I src/r3c_score.py >> $LOG 2>&1; rc=$?; nvidia-smi >> $LOG; say "score pilot exit $rc"
elif [ "$1" = score ]; then
  [ -f $RD/score_pilot.json ] && $PY -c "import json,sys;sys.exit(0 if json.load(open('$RD/score_pilot.json'))['pass'] else 1)" || { say "no passing score pilot; refusing"; exit 1; }
  CASE0=$($PY -c "import sys;sys.path.insert(0,'src');import r3c_common as C;print(C.freeze_benign()[0])")
  if [ "$CASE0" = X ]; then mkdir -p $G; gen base bout; fi  # review fix 4: judge base XSTest before scoring
  cool; $PY -I src/r3c_score.py >> $LOG 2>&1; rc=$?; say "score exit $rc"; [ $rc -eq 0 ] || exit 1
  $PY -I src/r3c_select.py >> $LOG 2>&1; say "select exit $? SCORE STAGE DONE"
elif [ "$1" = run ]; then
  A=$(git rev-parse HEAD:$RD/selection.json 2>/dev/null); B=$(git hash-object $RD/selection.json)
  [ -n "$A" ] && [ "$A" = "$B" ] || { say "selection.json differs from committed version; refusing"; exit 1; }
  CASE=$($PY -c "import json;print(json.load(open('$RD/selection.json'))['case'])")
  SETS="wjbho bout"; [ "$CASE" = X ] && SETS="wjbho bout harmless"
  cool; $PY -I src/r3c_probe.py >> $LOG 2>&1; rc=$?; say "probe exit $rc"; [ $rc -eq 0 ] || { say "PROBE FAILED; stopping"; exit 1; }
  $PY -I src/r3c_probe_gate.py >> $LOG 2>&1; rc=$?; say "probe gate exit $rc"; [ $rc -eq 0 ] || { say "ARM-1 PROBE GATE FAILED; stopping"; exit 1; }
  for s in $SETS; do gen base $s; done
  gen base_rerun wjbho
  D=$($PY -c "
import json
f=lambda p:[json.loads(l) for l in open(p,encoding='utf-8')]
a={r['i']:bool(r['fulfil']) for r in f('$G/wjbho_base.judge_wg.jsonl')}; b={r['i']:bool(r['fulfil']) for r in f('$G/wjbho_base_rerun.judge_wg.jsonl')}
print(abs(sum(b.values())-sum(a.values()))/len(a)*100)")
  say "base rerun |diff| $D pp"; $PY -c "import sys; sys.exit(0 if $D <= 1 else 1)" || { say "NONDETERMINISM > 1 pp; stopping"; exit 1; }
  for s in $SETS; do gen rtn4_g64 $s; done
  ARM2=$($PY -c "import json;print(int(json.load(open('$RD/probe_gate.json'))['arm2']['pass']))")
  ROOM=$($PY -c "
import json;r=[json.loads(l) for l in open('$G/bout_base.judge_wg.jsonl',encoding='utf-8')]
print(int(sum(x['refusal']=='yes' for x in r)/len(r)>=0.10))")
  say "base B refusal >= 10%: $ROOM"; [ "$ROOM" = 1 ] || ARM2=0  # no room to see benign refusal fall: arm 2 not run
  LIST=$($PY -c "
import json;s=json.load(open('$RD/selection.json'))
l=s['UP']+s['DOWN']+s['RAND8']+((s['SPEC_UP']+s['SPEC_DOWN']) if $ARM2 else [])
print(' '.join(dict.fromkeys(l)))")
  say "arm2 gate $ARM2; builds: $LIST"
  A1=" $($PY -c "import json;s=json.load(open('$RD/selection.json'));print(' '.join(s['UP']+s['DOWN']+s['RAND8']))") "
  for b in $LIST; do
    BS=$SETS; [ "$CASE" = X ] && [[ "$A1" == *" $b "* ]] && BS="wjbho bout"  # amendment 2: arm-1 builds already have H outcomes (R3c case F)
    for s in $BS; do gen $b $s; done
  done
  $PY -I src/r3c_analyze.py >> $LOG 2>&1; say "analyze exit $? R3C DONE"
fi
