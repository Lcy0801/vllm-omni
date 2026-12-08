"""Benchmark-only stage timing of the MiniMax-H3-Image pipeline, loaded through PYTHONPATH.

Not part of the pull request. Every timed call appends one ``[PrStage]`` line to the
file named by ``PRSTAGE_LOG``. When ``/tmp/prstage_mode`` exists, each request first
selects a configuration through the pipeline's own options: ``released`` sets
``encoder_mode = "conv3d"`` and turns the text-input overlap off, ``no-overlap`` keeps
the platform-default encoder and turns the overlap off, anything else is the default.
"""

import importlib.abc
import importlib.util
import os
import sys
import time

MODE_FILE = "/tmp/prstage_mode"
STATE = {"stage_start": 0.0, "switch": None}

try:
    import torch
except ImportError:  # interpreters without torch (helper scripts) need no timing
    torch = None


def _log(stage, seconds):
    line = "[PrStage] pid=%d stage=%s seconds=%.4f\n" % (os.getpid(), stage, seconds)
    path = os.environ.get("PRSTAGE_LOG")
    if path:
        with open(path, "a") as handle:
            handle.write(line)


def _timed(stage, fn, *args, **kwargs):
    torch.npu.synchronize()
    start = time.perf_counter()
    try:
        return fn(*args, **kwargs)
    finally:
        torch.npu.synchronize()
        _log(stage, time.perf_counter() - start)


def _mode():
    try:
        with open(MODE_FILE) as handle:
            return handle.read().strip()
    except OSError:
        return "default"


def _hook_image_vae(module):
    original = module.MiniMaxH3ImageVAE.encode_image_latent

    def encode_image_latent(self, image, *, generator, group=None):
        return _timed("vae_encode", original, self, image, generator=generator, group=group)

    module.MiniMaxH3ImageVAE.encode_image_latent = encode_image_latent


def _hook_pipeline(module):
    cls = module.MiniMaxH3ImagePipeline
    original_forward = cls.forward
    original_start = cls._start_text_inputs
    original_encode_text = cls._encode_text
    original_denoise = cls._denoise

    def forward(self, *args, **kwargs):
        mode = _mode()
        if mode == "released":
            encoder_mode, overlap = "conv3d", False
        elif mode == "no-overlap":
            encoder_mode, overlap = None, False
        else:
            encoder_mode, overlap = None, True
        self.vae.encoder_mode = encoder_mode
        self._text_prep_overlap = overlap
        return _timed("pipeline", original_forward, self, *args, **kwargs)

    def _start_text_inputs(self, *args, **kwargs):
        torch.npu.synchronize()
        STATE["stage_start"] = time.perf_counter()
        return original_start(self, *args, **kwargs)

    def _encode_text(self, *args, **kwargs):
        result = _timed("text_encode", original_encode_text, self, *args, **kwargs)
        _log("encode_stage", time.perf_counter() - STATE["stage_start"])
        return result

    cls.forward = forward
    cls._start_text_inputs = _start_text_inputs
    cls._encode_text = _encode_text
    cls._denoise = lambda self, *args, **kwargs: _timed("denoise", original_denoise, self, *args, **kwargs)


HOOKS = {
    "vllm_omni.diffusion.models.minimax_h3.image_vae": _hook_image_vae,
    "vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image": _hook_pipeline,
}


class _Loader:
    def __init__(self, loader, exec_module):
        self._loader = loader
        self._exec_module = exec_module

    def __getattr__(self, name):
        return getattr(self._loader, name)

    def exec_module(self, module):
        self._exec_module(module)


class _Finder(importlib.abc.MetaPathFinder):
    """Runs the hook of a module right after the module is first imported."""

    def find_spec(self, fullname, path=None, target=None):
        hook = HOOKS.get(fullname)
        if hook is None:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return None
        original = spec.loader.exec_module

        def exec_module(module):
            original(module)
            hook(module)

        spec.loader = _Loader(spec.loader, exec_module)
        return spec


if torch is not None:
    sys.meta_path.insert(0, _Finder())
