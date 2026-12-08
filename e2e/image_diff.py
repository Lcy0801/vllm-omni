"""Pixel comparison of two run directories over their common cases (same seeds).

For every case present in both directories: the mean absolute pixel difference (0-255 scale)
and whether the two PNGs are pixel-identical.

usage: image_diff.py <dir A> <dir B>   (run with the venv python, which has PIL)
"""

import json
import sys
from pathlib import Path

from PIL import Image, ImageChops, ImageStat


def ok_ids(d):
    p = Path(d) / "records.jsonl"
    return {json.loads(line)["caseId"] for line in open(p) if line.strip() and json.loads(line).get("status") == "ok"}


a_dir, b_dir = Path(sys.argv[1]), Path(sys.argv[2])
common = sorted(ok_ids(a_dir) & ok_ids(b_dir) & {p.stem for p in a_dir.glob("*.png")} & {p.stem for p in b_dir.glob("*.png")})
diffs = []
for cid in common:
    with Image.open(a_dir / f"{cid}.png") as a, Image.open(b_dir / f"{cid}.png") as b:
        if a.size != b.size:
            diffs.append((255.0, cid))
            continue
        stat = ImageStat.Stat(ImageChops.difference(a.convert("RGB"), b.convert("RGB")))
        diffs.append((sum(stat.mean) / 3.0, cid))
if not diffs:
    sys.exit("no common cases")
diffs.sort()
values = [d for d, _ in diffs]
identical = sum(1 for v in values if v == 0.0)
print(f"common cases: {len(diffs)}")
print(f"pixel-identical: {identical}")
print(f"mean abs pixel diff: min {values[0]:.3f}, median {values[len(values) // 2]:.3f}, max {values[-1]:.3f} (0-255)")
print(f"cases with diff > 1.0: {sum(1 for v in values if v > 1.0)}; largest: {diffs[-1]}")
