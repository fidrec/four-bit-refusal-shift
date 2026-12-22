#!/usr/bin/env bash
# R3 steps 5-6: pilot (G2, G3) then, only if both pass, the remaining builds. Detached; resumable.
cd "$(dirname "$0")/.." && mkdir -p logs
LOG=logs/r3_main.log
say(){ echo "$(date '+%F %T') $*" >> $LOG; }
export PYTHONUNBUFFERED=1
PY=${PY:-python}
PILOT="scale-1 scale0.5 perm1 gauss1 perm2 gauss2"
REST="perm3 perm4 perm5 perm6 perm7 perm8 gauss3 gauss4 gauss5 gauss6 gauss7 gauss8 rtn4_g32 rtn4_g128 sym4_g64 rtn3_g64 nf4_b64 fp4_b64 mxfp4_b32 scale2"
say "START pilot"
bash src/run_r3_builds.sh pilot $PILOT; say "pilot builds exit $?"
$PY -I src/r3_analyze.py --pilot >> $LOG 2>&1; say "pilot analyze exit $?"
OK=$($PY -I -c "
import json; a=json.load(open('results/R3/analysis_pilot.json'))
print(int(a['G2']['mirror_opposite_to_q4'] and a['G2']['half_negative'] and a['G3']['pass']))")
say "G2/G3 ok=$OK"
[ "$OK" = "1" ] || { say "PILOT GATE FAILED; stopping before the full run"; exit 0; }
bash src/run_r3_builds.sh full $REST; say "full builds exit $?"
$PY -I src/r3_analyze.py >> $LOG 2>&1; say "analyze exit $?"
say "MAIN DONE"
