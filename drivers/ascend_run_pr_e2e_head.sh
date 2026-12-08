#!/bin/bash
# NPU end-to-end check of the encoder pull request on its complete code: one server started
# from the pull request's vllm_omni package (pr_1207/head), the NPU default configuration
# (no --enforce-eager) with pin_memory=false. Every 5th of the 136 cases (28) runs three
# times in this server after 3 uncounted warm-up requests: the default; the released path
# forced through the instrumentation (3-D convolution, one tile per forward, no overlap);
# and the pull request's encoder without the text-input overlap. HBM use is sampled.
set -u
W=/home/linchaoying6/omni-npu
R=$W/results/pr_e2e_head
PY=$W/venv/bin/python
cd "$W" || exit 1
mkdir -p "$R/inputs" "$W/logs"
say() { echo "[pr_e2e_head $(date '+%F %T')] $*"; }
CASES=$("$PY" -I -c "import json; c=json.load(open('$W/h3_cases_full.json')); print(' '.join(x['caseId'] for x in c[::5]))")
WARM=$("$PY" -I -c "import json; c=json.load(open('$W/h3_cases_full.json')); print(' '.join(x['caseId'] for x in c[:3]))")
STAGES=$R/stages.log
rm -f /tmp/prstage_mode
: > "$STAGES"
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
  echo "[PrStage] marker run=$1" >> "$STAGES"
  H3_OUT_DIR="$2" "$PY" run_h3_cases.py $3 > "$W/logs/pr_e2e_head_$1.log" 2>&1
  say "$1: $(tail -1 "$W/logs/pr_e2e_head_$1.log")"
}

say "== server from the pull request's complete code"
PRSTAGE_LOG="$STAGES" PR_TREE=head bash supervise_xy4_pr.sh 10
if [ "$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:18089/health)" != "200" ]; then
  say "FATAL: the service did not become ready"
  exit 1
fi
say "service READY: $(grep -E "launched|READY" logs/pr_supervisor.log | tail -2 | tr '\n' ' ')"
( while true; do echo "TS $(date +%s)"; npu-smi info 2>/dev/null | grep -E '^\|[[:space:]]*[0-9]+[[:space:]]+[0-9]+[[:space:]]+\|'; sleep 2; done ) > "$R/hbm_samples.txt" 2>&1 &
SAMPLER=$!
echo "$SAMPLER" > "$R/hbm_sampler.pid"
say "hbm sampler pid $SAMPLER"

run_cases warmup "$R/warmup" "$WARM"
echo default > /tmp/prstage_mode
run_cases default "$R/default" "$CASES"
echo released > /tmp/prstage_mode
run_cases released "$R/released" "$CASES"
echo no-overlap > /tmp/prstage_mode
run_cases no_overlap "$R/no_overlap" "$CASES"
rm -f /tmp/prstage_mode
kill "$SAMPLER" 2>/dev/null
cp logs/pr_serve.log "$R/serve.log"
"$PY" hbm_summary.py "$R/hbm_samples.txt" > "$R/hbm_summary.txt" 2>&1
python3 kill_serve.py start_xy4_pr.sh --kill >> "$W/logs/pr_e2e_kill.log" 2>&1
sleep 5
say "DONE"
