"""Build the paired-output images of a run for publication.

usage: build_artifacts.py <results dir> <out dir> <ascend|h200>

Writes JPEG thumbnails of the reference inputs, one side-by-side image per
request with the released path on the left and the new path on the right, and a
CSV with the latencies and the pixel difference of each pair. The inputs'
prompts are not copied.
"""

import csv
import json
import sys
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageStat

R, O, KIND = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
HEIGHT = 900
FONT = ImageFont.load_default(size=28)


def jpeg(src, dst, long_side, quality=88):
    with Image.open(src) as im:
        im = im.convert("RGB")
        scale = min(1.0, long_side / max(im.size))
        if scale < 1.0:
            im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
        dst.parent.mkdir(parents=True, exist_ok=True)
        im.save(dst, "JPEG", quality=quality)


def panel(src, label):
    with Image.open(src) as im:
        im = im.convert("RGB")
        scale = HEIGHT / im.height
        im = im.resize((round(im.width * scale), HEIGHT), Image.LANCZOS)
    out = Image.new("RGB", (im.width, HEIGHT + 44), "white")
    out.paste(im, (0, 44))
    ImageDraw.Draw(out).text((10, 6), label, fill="black", font=FONT)
    return out


def pair(left, right, left_label, right_label, dst):
    a, b = panel(left, left_label), panel(right, right_label)
    sheet = Image.new("RGB", (a.width + b.width + 12, HEIGHT + 44), "white")
    sheet.paste(a, (0, 0))
    sheet.paste(b, (a.width + 12, 0))
    dst.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(dst, "JPEG", quality=88)
    with Image.open(left) as ia, Image.open(right) as ib:
        stat = ImageStat.Stat(ImageChops.difference(ia.convert("RGB"), ib.convert("RGB")))
    return sum(stat.mean) / 3


rows = []
if KIND == "ascend":
    def load(run):
        rows_ = [json.loads(line) for line in (R / run / "records.jsonl").read_text().splitlines() if line.strip()]
        return {r["caseId"]: r for r in rows_ if r.get("status") == "ok"}

    cases = json.loads((R / "inputs" / "cases.json").read_text())
    default, released = load("default"), load("released")
    for case in cases:
        cid = case["caseId"]
        if cid not in default or cid not in released:
            continue
        for image in sorted((R / "inputs" / cid).glob("img*")):
            if image.suffix.lower() in (".png", ".jpg", ".jpeg"):
                jpeg(image, O / "inputs" / cid / (image.stem + ".jpg"), 1024)
        diff = pair(R / "released" / (cid + ".png"), R / "default" / (cid + ".png"),
                    "conv3d (released path)", "default (conv2d_batched)", O / "pairs" / (cid + ".jpg"))
        rows.append([cid, case["seed"], case["width"], case["height"], released[cid]["latencyS"],
                     default[cid]["latencyS"], round(diff, 4)])
    header = ["caseId", "seed", "width", "height", "latency_s_conv3d", "latency_s_default", "mean_abs_pixel_diff_0_255"]
else:
    for image in sorted((R / "inputs").glob("row*.png")):
        jpeg(image, O / "inputs" / (image.stem + ".jpg"), 1024)
    records = [r for r in json.loads((R / "records.json").read_text()) if r["label"] != "warmup"]
    by = {(r["label"].split("_s")[0], r["seed"]): r for r in records}
    for seed in sorted({r["seed"] for r in records}):
        for name, label in (("default", "conv2d, overlap (default)"), ("batched", "conv2d_batched, overlap")):
            diff = pair(R / ("released_s%d.png" % seed), R / ("%s_s%d.png" % (name, seed)),
                        "conv3d, overlap", label, O / "pairs" / ("seed%d_conv3d_vs_%s.jpg" % (seed, name)))
            rows.append([seed, name, by[("overlap", seed)]["wall_s"], by[(name, seed)]["wall_s"], round(diff, 4)])
    header = ["seed", "configuration", "latency_s_conv3d_overlap", "latency_s_configuration", "mean_abs_pixel_diff_0_255"]

(O / "inputs").mkdir(parents=True, exist_ok=True)
with open(O / "pairs.csv", "w", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(header)
    writer.writerows(rows)
print("pairs:", len(rows), "| mean pixel diff: min %.3f, max %.3f" % (min(r[-1] for r in rows), max(r[-1] for r in rows)))
