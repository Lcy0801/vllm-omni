#!/bin/bash
# Summarize the end-to-end A/B of the final head.
set -u
W=/home/linchaoying6/omni-npu
R=$W/results/pr_mod_e2e_gated
PY=$W/venv/bin/python
cd "$W" || exit 1
mkdir -p "$R/_table"
ln -sfn "$R/before/main" "$R/_table/before"
ln -sfn "$R/after/main" "$R/_table/after"
"$PY" image_diff.py "$R/before/main" "$R/after/main" > "$R/image_diff.txt" 2>&1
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
"$PY" - "$R" <<'PYEOF'
import hashlib, json, pathlib, sys
R = pathlib.Path(sys.argv[1])
before, after = R / "before" / "main", R / "after" / "main"
lines, identical = [], 0
for png in sorted(after.glob("*.png")):
    other = before / png.name
    if not other.exists():
        continue
    a, b = hashlib.md5(other.read_bytes()).hexdigest(), hashlib.md5(png.read_bytes()).hexdigest()
    identical += a == b
    lines.append("%s  %s  %s" % (a, b, png.stem))
(R / "image_md5.txt").write_text("\n".join(lines) + "\npairs: %d identical: %d\n" % (len(lines), identical))
print("pairs:", len(lines), "identical:", identical)
PYEOF
{ echo "=== tree diff before/after ==="; diff -rq pr_mod_gated_e2e/before/vllm_omni pr_mod_gated_e2e/after/vllm_omni | head -5; echo "=== deployed md5 ==="; md5sum pr_mod_gated_e2e/before/vllm_omni/diffusion/layers/indexed_modulation.py pr_mod_gated_e2e/after/vllm_omni/diffusion/layers/indexed_modulation.py pr_mod/pytest_tree_gated/vllm_omni/diffusion/layers/indexed_modulation.py pr_mod/pytest_tree_gated/tests/diffusion/layers/test_indexed_modulation_npu.py pr_kernel_ab/pr_final/indexed_modulation.py pr_kernel_ab/upstream/indexed_modulation.py; } > "$R/tree_and_md5.txt" 2>&1
echo "--- image_diff ---"; cat "$R/image_diff.txt"
echo "--- hbm ---"; cat "$R/hbm_summary_both.txt"
echo "--- tree and md5 ---"; cat "$R/tree_and_md5.txt"
