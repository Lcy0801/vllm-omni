# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exact NPU kernel for ``indexed_gate_rms_norm_scale_shift`` on a two-dimensional tile.

The whole-row kernel reduces ``next_power_of_2(hidden_size)`` lanes whose last lanes are
zero. Measured on the device, that reduction is the adjacent-pair tree of every 64-lane block
followed by a fold-halves tree over the block sums. This kernel holds the row as one
``[pad_blocks, 64]`` tile whose rows past ``hidden_size // 64`` are zero, takes the block sums
from the gated residual in registers and writes the fold-halves tree out, so the row is never
read again for the variance.
"""

from __future__ import annotations

import os

import torch

try:
    from vllm.triton_utils import tl, triton
except ImportError:
    import triton
    import triton.language as tl

# Ascend CANN limits the launch coreDim to uint16.
_MAX_1D_GRID_SIZE = 65535
_LANES = 64
_tile2d_num_warps = int(os.environ.get("TILE2D_NUM_WARPS", "4"))


def supports(hidden_size: int) -> bool:
    """Whether the two-dimensional kernel covers ``hidden_size``."""
    return hidden_size % _LANES == 0 and 64 < hidden_size // _LANES <= 128


def _iter_row_chunks(rows: int):
    for row_offset in range(0, rows, _MAX_1D_GRID_SIZE):
        yield row_offset, min(rows - row_offset, _MAX_1D_GRID_SIZE)


def _launch_row_chunks(kernel, rows: int, device_type: str, *args, **kwargs) -> None:
    if device_type != "npu":
        kernel[(rows,)](*args, 0, **kwargs)
        return
    for row_offset, chunk_rows in _iter_row_chunks(rows):
        kernel[(chunk_rows,)](*args, row_offset, **kwargs)


@triton.jit
def _fold_halves(v, width: tl.constexpr):
    """Add the upper half of ``v`` to its lower half, lane by lane."""
    return tl.sum(tl.reshape(v, [width, 2]), axis=1)


@triton.jit
def _indexed_gate_rms_norm_scale_shift_tile2d_kernel(
    residual_out_ptr,
    modulated_out_ptr,
    residual_ptr,
    gate_ptr,
    branch_ptr,
    weight_ptr,
    shift_ptr,
    scale_ptr,
    indices_ptr,
    hidden_size: tl.constexpr,
    eps: tl.constexpr,
    stride_residual_row,
    stride_gate_row,
    stride_branch_row,
    stride_shift_row,
    stride_scale_row,
    stride_indices,
    row_offset,
    lanes: tl.constexpr,
    blocks: tl.constexpr,
    pad_blocks: tl.constexpr,
):
    """Same result as the whole-row kernel for ``hidden_size`` a multiple of ``lanes``."""
    row = tl.program_id(0) + row_offset
    index = tl.load(indices_ptr + row * stride_indices)
    b = tl.arange(0, pad_blocks)[:, None]
    c = tl.arange(0, lanes)[None, :]
    columns = b * lanes + c
    mask = b < blocks
    residual = tl.load(residual_ptr + row * stride_residual_row + columns, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + index * stride_gate_row + columns, mask=mask, other=0.0).to(tl.float32)
    branch = tl.load(branch_ptr + row * stride_branch_row + columns, mask=mask, other=0.0).to(tl.float32)
    # Match the BF16 residual value consumed by the unfused RMSNorm path.
    updated = (residual + gate * branch).to(tl.bfloat16).to(tl.float32)
    tl.store(residual_out_ptr + row * hidden_size + columns, updated, mask=mask)
    sums = tl.sum(updated * updated, axis=1)
    sums = _fold_halves(sums, pad_blocks // 2)
    sums = _fold_halves(sums, pad_blocks // 4)
    sums = _fold_halves(sums, pad_blocks // 8)
    sums = _fold_halves(sums, pad_blocks // 16)
    sums = _fold_halves(sums, pad_blocks // 32)
    sums = _fold_halves(sums, pad_blocks // 64)
    sums = _fold_halves(sums, pad_blocks // 128)
    variance = tl.sum(sums, axis=0) / hidden_size
    inv = tl.rsqrt(variance + eps)
    weight = tl.load(weight_ptr + columns, mask=mask, other=0.0).to(tl.float32)
    shift = tl.load(shift_ptr + index * stride_shift_row + columns, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr + index * stride_scale_row + columns, mask=mask, other=0.0).to(tl.float32)
    normalized = updated * inv * weight
    output = normalized * (1.0 + scale) + shift
    tl.store(modulated_out_ptr + row * hidden_size + columns, output, mask=mask)


def _indexed_gate_rms_norm_scale_shift_impl(
    residual: torch.Tensor,
    gate: torch.Tensor,
    branch: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse gated residual, the following RMSNorm, and AdaLN affine on a two-dimensional tile."""
    rows, hidden_size = residual.shape
    if not supports(hidden_size):
        raise ValueError(f"The two-dimensional kernel does not cover hidden_size {hidden_size}")
    residual_out = torch.empty_like(residual)
    modulated_out = torch.empty_like(residual)
    if rows:
        blocks = hidden_size // _LANES
        pad_blocks = triton.next_power_of_2(blocks)
        _launch_row_chunks(
            _indexed_gate_rms_norm_scale_shift_tile2d_kernel,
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
            hidden_size,
            eps,
            residual.stride(0),
            gate.stride(0),
            branch.stride(0),
            shift.stride(0),
            scale.stride(0),
            indices.stride(0),
            lanes=_LANES,
            blocks=blocks,
            pad_blocks=pad_blocks,
            num_warps=_tile2d_num_warps,
        )
    return residual_out, modulated_out


__all__ = ["_indexed_gate_rms_norm_scale_shift_impl", "supports"]
