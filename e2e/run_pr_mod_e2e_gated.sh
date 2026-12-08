#!/bin/bash
# NPU end-to-end A/B of the final head: the base tree (main e94eab7ab) against the same tree with
# the pull request's indexed_modulation.py, each started with start_xy4_prmod_gated.sh on 4 dies
# (TP4). Every 5th of the 136 cases (28) runs after 3 uncounted warm-up requests. HBM use is
# sampled every 2 s.
set -u
W=/home/linchaoying6/omni-npu
R=$W/results/pr_mod_e2e_gated
PY=$W/venv/bin/python
cd "$W" || exit 1
mkdir -p "$R/inputs" "$W/logs"
say() { echo "[pr_mod_e2e_gated $(date '+%F %T')] $*"; }
CASES=$("$PY" -I -c "import json; c=json.load(open('$W/h3_cases_full.json')); print(' '.join(x['caseId'] for x in c[::5]))")
WARM=$("$PY" -I -c "import json; c=json.load(open('$W/h3_cases_full.json')); print(' '.join(x['caseId'] for x in c[:3]))")
echo "cases: $CASES" > "$R/cases.txt"
"$PY" -I - "$W" "$R" <<'PYEOF'
import json, pathlib, shutil, sys
work, results = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
selected = json.load(open(work / "h3_cases_full.json"))[::5]
for case in selected:
    source = pathlib.Path("/tmp/h3_case_imgs") / case["caseId"]
    if source.is_dir():
        shutil.copytree(source, results / "inputs" / case["caseId"], dirs_exist_ok=True)
keys = ("caseId", "prompt", "width", "height", "seed")
json.dump([{k: c[k] for k in keys} for c in selected], open(results / "inputs" / "cases.json", "w"), ensure_ascii=False, indent=1)
PYEOF

run_cases() {   # label, output dir, case ids
  echo "[PrStage] marker run=$1" >> "$R/stages.log"
  H3_OUT_DIR="$2" "$PY" run_h3_cases.py $3 > "$W/logs/pr_mod_e2e_gated_$1.log" 2>&1
  say "$1: $(tail -1 "$W/logs/pr_mod_e2e_gated_$1.log")"
}

for side in before after; do
  mkdir -p "$R/$side"
  say "== $side: starting the server"
  PR_TREE=$side bash pr_mod_gated_e2e/supervise_xy4_prmod_gated.sh 10
  if [ "$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:18089/health)" != "200" ]; then
    say "FATAL: the $side service did not become ready"
    exit 1
  fi
  say "$side service READY: $(grep -E 'launched|READY' logs/prmod_gated_supervisor.log | tail -2 | tr '\n' ' ')"
  ( while true; do echo "TS $(date +%s)"; npu-smi info 2>/dev/null | grep -E '^\|[[:space:]]*[0-9]+[[:space:]]+[0-9]+[[:space:]]+\|'; sleep 2; done ) > "$R/$side/hbm_samples.txt" 2>&1 &
  SAMPLER=$!
  echo "$SAMPLER" > "$R/$side/hbm_sampler.pid"
  run_cases "${side}_warmup" "$R/$side/warmup" "$WARM"
  run_cases "$side" "$R/$side/main" "$CASES"
  kill "$SAMPLER" 2>/dev/null
  cp logs/prmod_gated_serve.log "$R/$side/serve.log"
  "$PY" hbm_summary.py "$R/$side/hbm_samples.txt" > "$R/$side/hbm_summary.txt" 2>&1
  python3 kill_serve.py pr_mod_gated_e2e/start_xy4_prmod_gated.sh > "$R/$side/kill_dry_run.txt" 2>&1
  python3 kill_serve.py pr_mod_gated_e2e/start_xy4_prmod_gated.sh --kill >> "$R/$side/kill_dry_run.txt" 2>&1
  sleep 5
  say "$side done"
done
say "DONE"
