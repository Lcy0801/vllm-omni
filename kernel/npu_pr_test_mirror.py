# SPDX-License-Identifier: Apache-2.0
"""Mirror of tests/diffusion/layers/test_indexed_modulation_npu.py for a module file on one NPU die.

usage: npu_pr_test_mirror.py <indexed_modulation.py>
"""

import importlib.util
import sys
from unittest.mock import MagicMock

import torch
import torch_npu
from vllm.triton_utils import triton

path = sys.argv[1]
spec = importlib.util.spec_from_file_location("pr_indexed_modulation", path)
im = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = im
spec.loader.exec_module(im)

_EPS = 1e-5
_TILED_HIDDEN = 3 * im._NPU_TILED_BLOCK


def _inputs(rows, hidden):
    torch.manual_seed(0)
    residual = torch.randn(rows, hidden, device="npu", dtype=torch.bfloat16)
    branch = torch.randn(rows, hidden, device="npu", dtype=torch.bfloat16)
    tables = (0.3 * torch.randn(6, 3 * hidden, device="npu")).to(torch.bfloat16)
    gate, shift, scale = tables[:, :hidden], tables[:, hidden : 2 * hidden], tables[:, 2 * hidden :]
    weight = (1 + 0.1 * torch.randn(hidden, device="npu")).to(torch.bfloat16)
    indices = torch.randint(0, 6, (rows,), device="npu")
    return residual, branch, gate, shift, scale, weight, indices


def _launch(kernel, inputs, num_warps, *, block_n=None, tile=None):
    residual, branch, gate, shift, scale, weight, indices = inputs
    residual_out, modulated_out = torch.empty_like(residual), torch.empty_like(residual)
    rows, hidden = residual.shape
    kernel[(rows,)](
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
        _EPS,
        residual.stride(0),
        gate.stride(0),
        branch.stride(0),
        shift.stride(0),
        scale.stride(0),
        indices.stride(0),
        0,
        num_warps=num_warps,
        **({"block_n": block_n} if block_n is not None else {}),
        **({"tile": tile} if tile is not None else {}),
    )
    torch_npu.npu.synchronize()
    return residual_out, modulated_out


def _whole_row(inputs):
    block_n = triton.next_power_of_2(inputs[0].shape[1])
    return _launch(im._indexed_gate_rms_norm_scale_shift_kernel, inputs, 8, block_n=block_n)


def _tiled(inputs):
    block_n = triton.next_power_of_2(inputs[0].shape[1])
    return _launch(
        im._indexed_gate_rms_norm_scale_shift_npu_kernel, inputs, 4, block_n=block_n, tile=im._NPU_TILED_BLOCK
    )


def _op(inputs):
    residual, branch, gate, shift, scale, weight, indices = inputs
    return im.indexed_gate_rms_norm_scale_shift(residual, gate, branch, weight, shift, scale, indices, _EPS)


for rows in (1, 777, 3000):
    inputs = _inputs(rows, _TILED_HIDDEN)
    expected_residual, expected_modulated = _whole_row(inputs)
    residual_out, modulated_out = _tiled(inputs)
    assert torch.equal(residual_out, expected_residual), rows
    assert torch.equal(modulated_out, expected_modulated), rows
    print("rows", rows, "tiled kernel bit-identical to the whole-row kernel", flush=True)

inputs = _inputs(777, _TILED_HIDDEN)
expected_residual, expected_modulated = _whole_row(inputs)
residual_out, modulated_out = _op(inputs)
torch_npu.npu.synchronize()
assert torch.equal(residual_out, expected_residual)
assert torch.equal(modulated_out, expected_modulated)
print("op at the tiled hidden size matches the whole-row kernel", flush=True)

im._MAX_1D_GRID_SIZE = 4
inputs = _inputs(10, _TILED_HIDDEN)
expected_residual, expected_modulated = _whole_row(inputs)
residual_out, modulated_out = _op(inputs)
torch_npu.npu.synchronize()
assert torch.equal(residual_out, expected_residual)
assert torch.equal(modulated_out, expected_modulated)
im._MAX_1D_GRID_SIZE = 65535
print("op across row chunks matches the whole-row kernel", flush=True)

inputs = _inputs(37, 1536)
expected_residual, expected_modulated = _whole_row(inputs)
residual_out, modulated_out = _op(inputs)
torch_npu.npu.synchronize()
assert torch.equal(residual_out, expected_residual)
assert torch.equal(modulated_out, expected_modulated)
print("hidden 1536 keeps the whole-row kernel and matches it", flush=True)

for hidden, tiled_calls, whole_row_calls in ((_TILED_HIDDEN, 1, 0), (2 * im._NPU_TILED_BLOCK, 0, 1), (1536, 0, 1)):
    whole_row = MagicMock()
    tiled = MagicMock()
    im._indexed_gate_rms_norm_scale_shift_kernel = whole_row
    im._indexed_gate_rms_norm_scale_shift_npu_kernel = tiled
    _op(_inputs(37, hidden))
    assert tiled.__getitem__.call_count == tiled_calls, (hidden, tiled.__getitem__.call_count)
    assert whole_row.__getitem__.call_count == whole_row_calls, (hidden, whole_row.__getitem__.call_count)
    print("dispatch hidden", hidden, "tiled", tiled_calls, "whole-row", whole_row_calls, flush=True)

print("MIRROR PASSED", flush=True)
