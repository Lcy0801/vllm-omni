"""Summarize the HBM samples written by run_final136.sh (``npu-smi info`` every 2 s).

usage: hbm_summary.py <hbm_samples.txt>
"""

import re
import sys
from collections import defaultdict

# one line per die: | NPU  Chip | Bus-Id | AICore(%)  Memory-Usage  HBM-Used / HBM-Total |
DIE = re.compile(r"^\|\s*(\d+)\s+(\d+)\s+\|\s*([0-9A-F:.]+)\s*\|\s*(\d+)\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*(\d+)\s*\|")

samples = defaultdict(list)  # bus id -> [(HBM used MB, AICore %)]
totals = {}  # bus id -> HBM total MB
ts = []
for line in open(sys.argv[1]):
    if line.startswith("TS "):
        ts.append(int(line.split()[1]))
        continue
    m = DIE.match(line)
    if m:
        samples[m.group(3)].append((int(m.group(5)), int(m.group(4))))
        totals[m.group(3)] = int(m.group(6))
if not samples:
    sys.exit("no die samples found")
span = (ts[-1] - ts[0]) / 60.0 if len(ts) > 1 else 0.0
print(f"samples: {len(ts)} over {span:.1f} min")
peak_sum = 0
for bus in sorted(samples):
    hbm = [h for h, _ in samples[bus]]
    core = [c for _, c in samples[bus]]
    peak_sum += max(hbm)
    total = totals[bus]
    print(
        f"  die {bus}: HBM min {min(hbm) / 1024:5.1f} GB, max {max(hbm) / 1024:5.1f} GB "
        f"of {total / 1024:.0f} GB; AICore max {max(core)}%"
    )
print(f"  sum of the per-die HBM peaks: {peak_sum / 1024:.1f} GB")
