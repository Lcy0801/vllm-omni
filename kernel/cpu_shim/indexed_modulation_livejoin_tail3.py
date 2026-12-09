# SPDX-License-Identifier: Apache-2.0
"""The live kernel with the variance source jointail3 and num_warps 4."""

from __future__ import annotations

import importlib.util
import pathlib

_PATH = pathlib.Path(__file__).resolve().parent / "indexed_modulation_live.py"
_SPEC = importlib.util.spec_from_file_location("indexed_modulation_live_base", _PATH)
_BASE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_BASE)
_BASE.set_variance_source("jointail3")
_BASE.set_num_warps(4)

_indexed_gate_rms_norm_scale_shift_impl = _BASE._indexed_gate_rms_norm_scale_shift_impl
supports = _BASE.supports

__all__ = ["_indexed_gate_rms_norm_scale_shift_impl", "supports"]
