"""Time and memory of the batched reference encode per batch size.

usage: vae_batch_sweep.py <image_vae.py> <vae weight dir> <cuda|npu> <out file>

``encode_image_latent`` of one 1760x2048 image with 8, 16 and 32 tiles per
forward through ``_BatchedEncoder``; the peak device memory allocated above
the VAE weights during the call.
"""

import contextlib
import importlib.util
import statistics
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
vae = mod.MiniMaxH3ImageVAE.from_pretrained(sys.argv[2]).to(DEVICE).eval()
weights = device.max_memory_allocated()
g = torch.Generator().manual_seed(7)
image = Image.fromarray((torch.rand(1760, 2048, 3, generator=g) * 255).to(torch.uint8).numpy())
lines = []
for batch in (8, 16, 32):
    vae.encoder_mode = "conv2d_batched"
    original = vae._encode_moments
    vae._encode_moments = original
    vae.encoder_mode = "conv2d_batched"
    encoder = mod._BatchedEncoder(original, batch)
    vae._encode_moments = original
    tiles_encoder = encoder
    # patch the tile encoder for this batch size
    vae._tile_encoder = lambda: tiles_encoder  # type: ignore[method-assign]
    vae.encode_image_latent(image, generator=torch.Generator().manual_seed(0))
    device.synchronize()
    device.reset_peak_memory_stats()
    start = time.perf_counter()
    vae.encode_image_latent(image, generator=torch.Generator().manual_seed(0))
    device.synchronize()
    seconds = time.perf_counter() - start
    peak = (device.max_memory_allocated() - weights) / 2**30
    lines.append("batch of %2d tiles: encode_image_latent %.3f s, peak memory above weights %.2f GiB" % (batch, seconds, peak))
text = "\n".join(lines)
print(text)
open(sys.argv[4], "w").write(text + "\n")
