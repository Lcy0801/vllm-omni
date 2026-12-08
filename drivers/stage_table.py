"""Stage-attribution table of an end-to-end run: means, P50 and P100 per stage.

usage: e2e_stage_table.py <records.json> <gpu_memory_samples.txt> [--out file]

The records come from e2e_pr_gpu.py (H200) or from a records.jsonl plus stages.log
(NPU, see --npu). Every column is one configuration; rows are the stages.
"""

import json
import statistics as st
import sys
from pathlib import Path

args = [a for a in sys.argv[1:] if not a.startswith("--")]
out = None
if "--out" in sys.argv:
    out = sys.argv[sys.argv.index("--out") + 1]
    args = [a for a in args if a != out]


def stats(values):
    values = sorted(values)
    return {"n": len(values), "mean": st.mean(values), "p50": st.median(values), "p100": values[-1]}


def table(columns, rows, title):
    lines = [title, "", "| Stage | " + " | ".join(c[0] for c in columns) + " |", "| --- | " + " | ".join("---:" for _ in columns) + " |"]
    for key, label in rows:
        cells = []
        for _, records in columns:
            values = [r[key] for r in records if key in r]
            if not values:
                cells.append("—")
            elif key.endswith("_n") or key.endswith("_steps"):
                cells.append(str(values[0]))
            else:
                s = stats(values)
                cells.append("%.2f / %.2f / %.2f" % (s["mean"], s["p50"], s["p100"]))
        lines.append("| %s | " % label + " | ".join(cells) + " |")
    return lines


if "--npu" in sys.argv:
    results = Path(args[0])
    stages_file = Path(args[1])
    runs = [a for a in args[2:] if a != stages_file and a != results]
    per_run, current = {}, None
    for line in stages_file.read_text().splitlines():
        if " marker run=" in line:
            current = line.split("marker run=")[1].strip()
        elif line.startswith("[PrStage]") and "pid=" in line:
            per_run.setdefault(current, []).append(dict(p.split("=", 1) for p in line.split()[1:]))
    columns = []
    for run in runs:
        rows = [json.loads(l) for l in (results / run / "records.jsonl").read_text().splitlines() if l.strip()]
        ok = [r for r in rows if r.get("status") == "ok"]
        fields = per_run.get(run, [])
        counts = {}
        for f in fields:
            if f["stage"] == "pipeline":
                counts[f["pid"]] = counts.get(f["pid"], 0) + 1
        pid = max(counts, key=counts.get)
        requests, pending = [], {}
        for f in fields:
            if f["pid"] != pid:
                continue
            stage, seconds = f["stage"], float(f["seconds"])
            if stage == "vae_encode":
                pending["vae_encode"] = pending.get("vae_encode", 0.0) + seconds
            elif stage == "pipeline":
                pending["pipeline"] = seconds
                requests.append(pending)
                pending = {}
            else:
                pending[stage] = seconds
        tail = requests[-len(ok):]
        records = []
        for case, q in zip(ok, tail, strict=True):
            records.append({
                "e2e": case["latencyS"], "pipeline": q.get("pipeline", float("nan")), "vae_encode": q.get("vae_encode", float("nan")),
                "text_encode": q.get("text_encode", float("nan")), "encode_stage": q.get("encode_stage", float("nan")),
                "denoise": q.get("denoise", float("nan")),
                "rest": q.get("pipeline", 0.0) - q.get("encode_stage", 0.0) - q.get("denoise", 0.0),
                "transport": case["latencyS"] - q.get("pipeline", 0.0),
            })
        columns.append((run, records))
    rows = [("e2e", "total e2e (client)"), ("encode_stage", "encoding stage (reference encode to text-encoder end)"),
            ("vae_encode", "  VAE reference encode"), ("text_encode", "  text-encoder forward"),
            ("denoise", "denoise, 6 steps"), ("rest", "decode and postprocess inside the pipeline"),
            ("transport", "response encoding and transport (e2e − pipeline)")]
    lines = table(columns, rows, "NPU, mean / P50 / P100 in seconds over %d requests per configuration" % len(columns[0][1]))
else:
    records = json.loads(Path(args[0]).read_text())
    by = {}
    for r in records:
        if r["label"] == "warmup":
            continue
        name = r["label"].split("_s")[0]
        row = {"e2e": r["wall_s"], "pipeline": r.get("pipeline_s", r["wall_s"] - r.get("other_s", 0.0)), "vae_encode": r.get("vae_encode_s", float("nan")),
               "text_encode": r.get("text_encode_s", float("nan")), "encode_stage": r.get("encode_stage_s", float("nan")),
               "denoise": r.get("denoise_s", float("nan")), "vae_decode": r.get("vae_decode_s", float("nan")),
               "rest": r["wall_s"] - r.get("encode_stage_s", 0.0) - r.get("denoise_s", 0.0) - r.get("vae_decode_s", 0.0)}
        by.setdefault(name, []).append(row)
    columns = [(name, by[name]) for name in ("released", "encoder", "overlap", "default", "batched") if name in by]
    rows = [("e2e", "total e2e (client)"), ("encode_stage", "encoding stage (reference encode to text-encoder end)"),
            ("vae_encode", "  VAE reference encode"), ("text_encode", "  text-encoder forward"),
            ("denoise", "denoise, 6 steps"), ("vae_decode", "VAE decode"),
            ("rest", "other (noise draws, postprocess, response encoding, transport)")]
    lines = table(columns, rows, "H200, mean / P50 / P100 in seconds over %d seeds per configuration" % len(columns[0][1]))
text = "\n".join(lines)
samples = Path(args[1]) if (args[1:] and Path(args[1]).name.startswith("gpu_memory")) else None
if samples and samples.exists():
    used = [int(line) for line in samples.read_text().splitlines() if line.strip() and not line.startswith("TS")]
    if used:
        text += "\n\nGPU memory in use sampled every 2 s during the run: peak %d MiB, minimum %d MiB, %d samples." % (max(used), min(used), len(used))
print(text)
if out:
    Path(out).write_text(text + "\n")
