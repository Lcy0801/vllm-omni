# SPDX-License-Identifier: Apache-2.0
"""Correctness check of the SoC-gated kernel file on one NPU die, without vllm.

usage: hc_parity_check.py <base indexed_modulation.py> <gated indexed_modulation.py>

The kernel modules import three vllm names that are stubbed here; the Triton kernels themselves
run on the device. No timing is taken: this checks the outputs and the SoC gate only.
"""

import importlib.util
import logging
import sys
import types
from unittest.mock import patch

import torch
import torch_npu  # noqa: F401  (registers torch.npu)
import triton
import triton.language as tl

EPS = 1e-5

_triton_utils = types.ModuleType("vllm.triton_utils")
_triton_utils.tl = tl
_triton_utils.triton = triton
_torch_utils = types.ModuleType("vllm.utils.torch_utils")
_torch_utils.direct_register_custom_op = lambda **kwargs: None
_logger_module = types.ModuleType("vllm.logger")
_logger_module.init_logger = lambda name: logging.getLogger(name)
sys.modules.update(
    {
        "vllm": types.ModuleType("vllm"),
        "vllm.utils": types.ModuleType("vllm.utils"),
        "vllm.utils.torch_utils": _torch_utils,
        "vllm.triton_utils": _triton_utils,
        "vllm.logger": _logger_module,
    }
)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


base = load(sys.argv[1], "indexed_modulation_base")
head = load(sys.argv[2], "indexed_modulation_gated")
device = torch.device("npu:0")
print("device:", torch.npu.get_device_name(device), flush=True)
print("torch:", torch.__version__, "torch_npu:", torch_npu.__version__, "triton:", triton.__version__, flush=True)


def inputs(rows, hidden):
    torch.manual_seed(0)
    residual = torch.randn(rows, hidden, device="npu", dtype=torch.bfloat16)
    branch = torch.randn(rows, hidden, device="npu", dtype=torch.bfloat16)
    tables = (0.3 * torch.randn(6, 3 * hidden, device="npu")).to(torch.bfloat16)
    gate, shift, scale = tables[:, :hidden], tables[:, hidden : 2 * hidden], tables[:, 2 * hidden :]
    weight = (1 + 0.1 * torch.randn(hidden, device="npu")).to(torch.bfloat16)
    indices = torch.randint(0, 6, (rows,), device="npu")
    return residual, branch, gate, shift, scale, weight, indices


def op(module, args):
    residual, branch, gate, shift, scale, weight, indices = args
    out = module._indexed_gate_rms_norm_scale_shift_impl(residual, gate, branch, weight, shift, scale, indices, EPS)
    torch.npu.synchronize()
    return out


def tiled(module, args):
    residual, branch, gate, shift, scale, weight, indices = args
    residual_out, modulated_out = torch.empty_like(residual), torch.empty_like(residual)
    rows, hidden = residual.shape
    module._launch_row_chunks(
        module._indexed_gate_rms_norm_scale_shift_npu_kernel,
        rows,
        residual.device.type,
        residual_out,
        modulated_out,
        residual,
        gate,
        branch,
        weight,
        shift,
        scale,
        indices,
        hidden,
        EPS,
        residual.stride(0),
        gate.stride(0),
        branch.stride(0),
        shift.stride(0),
        scale.stride(0),
        indices.stride(0),
        block_n=triton.next_power_of_2(hidden),
        tile=module._NPU_TILED_BLOCK,
        num_warps=4,
        num_stages=1,
    )
    torch.npu.synchronize()
    return residual_out, modulated_out


assert head._npu_tiled_soc_verified(device), "the device part must be a measured part"
print("gate: real device part is verified", flush=True)
for name in ("Ascend910_9382", "Ascend910C"):
    head._NPU_TILED_SOC_VERIFIED.clear()
    with patch.object(torch.npu, "get_device_name", return_value=name):
        assert head._npu_tiled_soc_verified(device), name
for name in ("Ascend910B3", "Ascend310P3", ""):
    head._NPU_TILED_SOC_VERIFIED.clear()
    with patch.object(torch.npu, "get_device_name", return_value=name):
        assert not head._npu_tiled_soc_verified(device), name
print("gate: measured names accepted, other names rejected", flush=True)

head._NPU_TILED_SOC_VERIFIED.clear()
reads = []


def counting_name(index):
    reads.append(index)
    return "Ascend910_9382"


with patch.object(torch.npu, "get_device_name", side_effect=counting_name):
    assert head._npu_tiled_soc_verified(device)
    assert head._npu_tiled_soc_verified(device)
assert reads == [0], reads
print("gate: the part is read once per device", flush=True)

head._NPU_TILED_SOC_VERIFIED.clear()
with patch.object(torch.npu, "get_device_name", side_effect=RuntimeError("no device")):
    assert not head._npu_tiled_soc_verified(device)
assert not head._NPU_TILED_SOC_VERIFIED, "a failed read must not be cached"
print("gate: an unreadable part keeps the whole-row kernel and is not cached", flush=True)

for rows in (1, 777, 3000):
    args = inputs(rows, 3 * head._NPU_TILED_BLOCK)
    expected = op(base, args)
    got = op(head, args)
    assert torch.equal(got[0], expected[0]), rows
    assert torch.equal(got[1], expected[1]), rows
    direct = tiled(head, args)
    assert torch.equal(direct[0], expected[0]), rows
    assert torch.equal(direct[1], expected[1]), rows
    print("rows", rows, "op and direct tiled launch bit-identical to the whole-row kernel", flush=True)

args = inputs(37, 1536)
expected = op(base, args)
got = op(head, args)
assert torch.equal(got[0], expected[0])
assert torch.equal(got[1], expected[1])
print("hidden 1536 keeps the whole-row kernel and matches it", flush=True)
print("HC PARITY CHECK PASSED", flush=True)
