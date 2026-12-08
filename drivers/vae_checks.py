"""Encoder checks of image_vae.py on the local accelerator, with the output kept as a record.

usage: final_vae_checks.py <image_vae.py> <vae weight dir> <cuda|npu> <out file>

For a 1024x1024 and a 1760x2048 image: the moments of ``conv3d`` (the released
path) against ``conv2d`` and ``conv2d_batched``, with TF32 at its default and
disabled (CUDA only); the peak device memory allocated during the reference
encode above the VAE weights; and the time of one ``encode_image_latent`` call.
"""

import contextlib
import importlib.util
import sys
import time
import types

import numpy as np
import torch
from PIL import Image

DEVICE = sys.argv[3]


@contextlib.contextmanager
def _set_default_torch_dtype(dtype):
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


class _Platform:
    device_type = DEVICE

    def is_cuda(self):
        return DEVICE == "cuda"

    def is_npu(self):
        return DEVICE == "npu"

    def is_cuda_alike(self):
        return DEVICE == "cuda"


_vllm = types.ModuleType("vllm")
_utils = types.ModuleType("vllm.utils")
_torch_utils = types.ModuleType("vllm.utils.torch_utils")
_torch_utils.set_default_torch_dtype = _set_default_torch_dtype
_vllm.utils = _utils
_platforms = types.ModuleType("vllm_omni.platforms")
_platforms.current_omni_platform = _Platform()
sys.modules.update({
    "vllm": _vllm, "vllm.utils": _utils, "vllm.utils.torch_utils": _torch_utils,
    "vllm_omni": types.ModuleType("vllm_omni"), "vllm_omni.platforms": _platforms,
})
spec = importlib.util.spec_from_file_location("branch_image_vae", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

device = getattr(torch, DEVICE)
OUT = open(sys.argv[4], "w")
vae = mod.MiniMaxH3ImageVAE.from_pretrained(sys.argv[2]).to(DEVICE).eval()
weights = device.max_memory_allocated()


def say(text):
    print(text, flush=True)
    OUT.write(text + "\n")
    OUT.flush()


say("device: %s | torch %s | torch_%s %s" % (torch.cuda.get_device_name(0) if DEVICE == "cuda" else "Ascend NPU", torch.__version__, DEVICE, getattr(torch, DEVICE).version.__dict__ if hasattr(device, "version") else ""))


def cudnn_tf32():
    return torch.backends.cudnn.allow_tf32 if DEVICE == "cuda" else None



PATHS = ("conv3d", "conv2d", "conv2d_batched")


def set_path(name):
    vae.encoder_mode = name


say("default on this platform: encoder mode %s" % vae.encoder_mode)


def pixels_of(height, width):
    g = torch.Generator().manual_seed(height)
    image = Image.fromarray((torch.rand(height, width, 3, generator=g) * 255).to(torch.uint8).numpy())
    array = torch.from_numpy(np.array(image)).to(DEVICE)[None].permute(0, 3, 1, 2).to(torch.float32).div_(255.0)
    return image, ((array - vae.pixel_mean) / vae.pixel_std).unsqueeze(2)


def moments(pixels):
    with torch.inference_mode():
        return vae._tiled(pixels, vae._tile_encoder(), latent_in=False, group=None)


def encode(image):
    vae.encode_image_latent(image, generator=torch.Generator().manual_seed(0))
    device.synchronize()
    device.reset_peak_memory_stats()
    start = time.perf_counter()
    vae.encode_image_latent(image, generator=torch.Generator().manual_seed(0))
    device.synchronize()
    peak = (device.max_memory_allocated() - weights) / 2**30
    return time.perf_counter() - start, peak


for height, width in ((1024, 1024), (1760, 2048)):
    image, pixels = pixels_of(height, width)
    for tf32 in ((True, False) if DEVICE == "cuda" else (True,)):
        if DEVICE == "cuda":
            torch.backends.cudnn.allow_tf32 = tf32
        results = {}
        for name in PATHS:
            set_path(name)
            results[name] = moments(pixels)
        line = "%4dx%-4d TF32 %-5s |" % (height, width, cudnn_tf32())
        for name in PATHS[1:]:
            same = torch.equal(results[name], results["conv3d"])
            d = (results[name].float() - results["conv3d"].float()).abs()
            rel = float(d.pow(2).mean().sqrt() / results["conv3d"].float().pow(2).mean().sqrt())
            line += " %s vs conv3d: identical %s, rel RMS %.1e, max |diff| %.3g |" % (name, same, rel, float(d.max()))
        say(line)
    if DEVICE == "cuda":
        torch.backends.cudnn.allow_tf32 = True
    for name in PATHS:
        set_path(name)
        times, peaks = [], []
        for _ in range(4):
            seconds, peak = encode(image)
            times.append(seconds)
            peaks.append(peak)
        say("%4dx%-4d encode_image_latent %-24s | min %.3f s, median %.3f s | peak memory above weights %.2f GiB"
            % (height, width, name, min(times), sorted(times)[1], max(peaks)))
OUT.close()
