#!/bin/bash
# Summarize the end-to-end A/B of the tiled modulation kernel pull request.
set -u
W=/home/linchaoying6/omni-npu
R=$W/results/pr_mod_e2e
PY=$W/venv/bin/python
cd "$W" || exit 1
mkdir -p "$R/_table"
ln -sfn "$R/before/main" "$R/_table/before"
ln -sfn "$R/after/main" "$R/_table/after"
"$PY" image_diff.py "$R/before/main" "$R/after/main" > "$R/image_diff.txt" 2>&1
if grep -q "\[PrStage\] pid=" "$R/stages.log" 2>/dev/null; then
  "$PY" e2e_stage_table.py --npu "$R/_table" "$R/stages.log" before after --out "$R/stage_table.md" > "$R/stage_table.log" 2>&1
else
  echo "no stage instrumentation in this run" > "$R/stage_table.log"
fi
"$PY" - "$R" <<'PYEOF'
import json, pathlib, statistics as st, sys
R = pathlib.Path(sys.argv[1])
out = {}
for side in ("before", "after"):
    rows = [json.loads(l) for l in (R / side / "main" / "records.jsonl").read_text().splitlines() if l.strip()]
    lats = sorted(r["latencyS"] for r in rows if r.get("status") == "ok")
    out[side] = {"requests": len(rows), "ok": len(lats), "mean_s": round(st.mean(lats), 3),
                 "p50_s": round(st.median(lats), 3), "p100_s": round(lats[-1], 3), "min_s": round(lats[0], 3)}
(R / "latency_summary.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
PYEOF
{ echo "== before =="; cat "$R/before/hbm_summary.txt"; echo; echo "== after =="; cat "$R/after/hbm_summary.txt"; } > "$R/hbm_summary_both.txt" 2>&1
echo "--- image_diff ---"; cat "$R/image_diff.txt"
echo "--- stage table ---"; cat "$R/stage_table.md" 2>/dev/null || cat "$R/stage_table.log"
echo "--- hbm ---"; cat "$R/hbm_summary_both.txt"
