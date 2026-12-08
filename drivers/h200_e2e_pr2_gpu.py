"""End-to-end MiniMax-H3-Image edit requests on one CUDA GPU, stage by stage.

usage: e2e_pr2_gpu.py --model DIR --image PATH [--image PATH ...] --out DIR [--seeds 1,2]

The engine is started with ``minimax_h3_image_vae_encoder`` set, so the option is
checked on the live VAE. Each request then runs in five configurations inside the
one engine process, selected through the pipeline's own options:

- ``released``: ``conv3d`` and no overlap (the path of the earlier code);
- ``encoder``: ``conv2d`` and no overlap;
- ``overlap``: ``conv3d`` with the overlap;
- ``default``: the platform default (``conv2d`` on CUDA) with the overlap;
- ``batched``: ``conv2d_batched`` with the overlap.

Stage times are wall times with the device synchronized around the calls. The
encoding stage runs from the start of the text-input preparation to the end of
the text-encoder forward.
"""

import argparse
import gc
import hashlib
import json
import os
import time

import torch
from PIL import Image

from vllm_omni.diffusion.models.minimax_h3.image_vae import MiniMaxH3ImageVAE
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image import MiniMaxH3ImagePipeline
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--image", action="append", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--height", type=int, default=1760)
parser.add_argument("--width", type=int, default=2368)
parser.add_argument("--seeds", default="1,2,3,4")
parser.add_argument("--prompt", default="将参考图中的主体合成到一张新的产品海报中，保持主体外观一致")
args = parser.parse_args()
os.makedirs(args.out, exist_ok=True)

TIMES = {}
STATE = {"encoder_mode": None, "overlap": True}


def timed(name, fn, *call_args, **kwargs):
    torch.cuda.synchronize()
    start = time.perf_counter()
    try:
        return fn(*call_args, **kwargs)
    finally:
        torch.cuda.synchronize()
        entry = TIMES.setdefault(name, [0, 0.0])
        entry[0] += 1
        entry[1] += time.perf_counter() - start
        if name == "text_prep_start":
            STATE["stage_start"] = start
        elif name == "text_encode":
            TIMES["encode_stage"] = [1, time.perf_counter() - STATE["stage_start"]]


_released_encode = MiniMaxH3ImageVAE.encode_image_latent


def encode_image_latent(self, image, *, generator, group=None):
    previous, self.encoder_mode = self.encoder_mode, STATE["encoder_mode"]
    try:
        return timed("vae_encode", _released_encode, self, image, generator=generator, group=group)
    finally:
        self.encoder_mode = previous


_released_decode = MiniMaxH3ImageVAE.decode_latent
MiniMaxH3ImageVAE.encode_image_latent = encode_image_latent
MiniMaxH3ImageVAE.decode_latent = (
    lambda self, latent, *, group=None, use_cuda_graph=False: timed(
        "vae_decode", _released_decode, self, latent, group=group, use_cuda_graph=use_cuda_graph
    )
)
_released_forward = MiniMaxH3ImagePipeline.forward
MiniMaxH3ImagePipeline.forward = lambda self, *a, **k: timed("pipeline", _released_forward, self, *a, **k)
_released_start = MiniMaxH3ImagePipeline._start_text_inputs
MiniMaxH3ImagePipeline._start_text_inputs = lambda self, *a, **k: timed(
    "text_prep_start", _released_start, self, *a, **k
)
_released_text = MiniMaxH3ImagePipeline._encode_text
MiniMaxH3ImagePipeline._encode_text = lambda self, *a, **k: timed("text_encode", _released_text, self, *a, **k)
_released_denoise = MiniMaxH3ImagePipeline._denoise
MiniMaxH3ImagePipeline._denoise = lambda self, *a, **k: timed("denoise", _released_denoise, self, *a, **k)

images = [Image.open(path).convert("RGB") for path in args.image]
print("references:", [im.size for im in images], "output %dx%d" % (args.height, args.width), flush=True)
print("package:", __import__("vllm_omni.diffusion.models.minimax_h3.image_vae", fromlist=["x"]).__file__, flush=True)

start = time.perf_counter()
omni = Omni(model=args.model, init_timeout=1800, additional_config={"minimax_h3_image_vae_encoder": "conv2d_batched"})
vaes = [obj for obj in gc.get_objects() if isinstance(obj, MiniMaxH3ImageVAE)]
PIPELINES = [obj for obj in gc.get_objects() if isinstance(obj, MiniMaxH3ImagePipeline)]
print(
    "VAE instances:", len(vaes), "| encoder_mode set through additional_config:", [v.encoder_mode for v in vaes],
    "| pipelines:", len(PIPELINES), "| text prep overlap default:", [p._text_prep_overlap for p in PIPELINES],
    flush=True,
)
print("engine ready in %.1f s" % (time.perf_counter() - start), flush=True)


def run(label, seed):
    TIMES.clear()
    for pipeline in PIPELINES:
        pipeline._text_prep_overlap = STATE["overlap"]
    sampling = OmniDiffusionSamplingParams(
        height=args.height, width=args.width, num_inference_steps=6, num_outputs_per_prompt=1,
        guidance_scale=1.0, seed=seed, generator_device="cpu", extra_args={"min_generation_area": 4194304},
    )
    request = {"prompt": args.prompt, "multi_modal_data": {"image": images}}
    torch.cuda.synchronize()
    start = time.perf_counter()
    outputs = omni.generate(request, sampling)
    torch.cuda.synchronize()
    wall = time.perf_counter() - start
    output = outputs[0] if isinstance(outputs, list) else outputs
    pil = list(getattr(output, "images", None) or [])
    if not pil:
        pil = list((getattr(output, "multimodal_output", None) or {}).get("image", []))
    if not pil:
        raise RuntimeError("no image in the output: %r" % (type(output),))
    pil[0].save(os.path.join(args.out, "%s.png" % label))
    record = {
        "label": label, "seed": seed, "encoder_mode": STATE["encoder_mode"], "overlap": STATE["overlap"],
        "wall_s": wall, "output_size": list(pil[0].size),
        "sha256": hashlib.sha256(pil[0].convert("RGB").tobytes()).hexdigest()[:16],
    }
    for name, (_, total) in sorted(TIMES.items()):
        record[name + "_s"] = total
    record["other_s"] = wall - sum(total for name, (_, total) in TIMES.items() if name != "text_prep_start")
    print(json.dumps(record), flush=True)
    return record


SEEDS = [int(value) for value in args.seeds.split(",")]
MODES = [
    ("released", "conv3d", False),
    ("encoder", "conv2d", False),
    ("overlap", "conv3d", True),
    ("default", None, True),
    ("batched", "conv2d_batched", True),
]
records = [run("warmup", SEEDS[0])]
for seed in SEEDS:
    for name, mode, overlap in MODES:
        STATE["encoder_mode"], STATE["overlap"] = mode, overlap
        records.append(run("%s_s%d" % (name, seed), seed))
json.dump(records, open(os.path.join(args.out, "records.json"), "w"), indent=1)

print("\n%-9s %-13s %8s %11s %10s" % ("path", "encoder_mode", "wall s", "encode st s", "denoise s"), flush=True)
for name, mode, _ in MODES:
    rows = [r for r in records if r["label"].startswith(name + "_s")]
    average = lambda key: sum(r[key] for r in rows) / len(rows)  # noqa: E731
    print(
        "%-9s %-13s %8.2f %11.3f %10.3f" % (name, mode or "platform", average("wall_s"), average("encode_stage_s"), average("denoise_s")),
        flush=True,
    )
omni.close()
