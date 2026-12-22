#!/usr/bin/env bash
# R3 full run per amendment 2: 12 randoms, primary verdict, then 8 secondary builds, then full analysis.
cd "$(dirname "$0")/.." && mkdir -p logs
LOG=logs/r3_full.log; say(){ echo "$(date '+%F %T') $*" >> $LOG; }
export PYTHONUNBUFFERED=1
bash src/run_r3_builds.sh randoms perm3 perm4 perm5 perm6 perm7 perm8 gauss3 gauss4 gauss5 gauss6 gauss7 gauss8; say "randoms exit $?"
${PY:-python} -I src/r3_analyze.py >> logs/r3_primary.log 2>&1; say "primary analyze exit $?"
cp results/R3/analysis.json results/R3/analysis_primary_only.json 2>/dev/null
bash src/run_r3_builds.sh secondary rtn4_g32 rtn4_g128 sym4_g64 rtn3_g64 nf4_b64 fp4_b64 mxfp4_b32 scale2; say "secondary exit $?"
${PY:-python} -I src/r3_analyze.py >> $LOG 2>&1; say "analyze exit $?"
say "FULL DONE"
