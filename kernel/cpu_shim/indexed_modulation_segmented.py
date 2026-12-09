# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Segmented single-pass NPU kernel for ``indexed_gate_rms_norm_scale_shift`` (experiment).

The whole-row kernel of ``indexed_modulation.py`` reduces the variance over
``next_power_of_2(hidden_size)`` masked lanes. This kernel returns the same tensors by reducing
maskless segments whose lengths are the powers of two of ``hidden_size``, combined right to
left, so no lane is padded and the row is read once. ``test_segmented_cpu.py`` in this
directory checks on the CPU that both kernels agree bit for bit under the reduction tree the
Ascend vector unit is documented to use.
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
_MAX_SEGMENTS = 3
_segmented_num_warps = int(os.environ.get("SEGMENTED_NUM_WARPS", "4"))


def set_segmented_num_warps(num_warps: int) -> None:
    """Set ``num_warps`` of the segmented kernel launch in this process."""
    global _segmented_num_warps
    _segmented_num_warps = int(num_warps)


def segments_of(hidden_size: int) -> list[int]:
    """Return the powers of two of ``hidden_size`` in descending order."""
    if hidden_size <= 0:
        return []
    segments = []
    bit = 1 << (hidden_size.bit_length() - 1)
    while bit:
        if hidden_size & bit:
            segments.append(bit)
        bit >>= 1
    return segments


def supports(hidden_size: int) -> bool:
    """Whether the segmented kernel covers ``hidden_size``."""
    segments = segments_of(hidden_size)
    return 1 <= len(segments) <= _MAX_SEGMENTS and hidden_size % 64 == 0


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
def _gated_residual_segment(
    residual_out_ptr,
    residual_ptr,
    gate_ptr,
    branch_ptr,
    columns,
    row,
    index,
    hidden_size: tl.constexpr,
    stride_residual_row,
    stride_gate_row,
    stride_branch_row,
):
    """Return the gated residual of ``columns`` and the sum of its squares."""
    residual = tl.load(residual_ptr + row * stride_residual_row + columns).to(tl.float32)
    gate = tl.load(gate_ptr + index * stride_gate_row + columns).to(tl.float32)
    branch = tl.load(branch_ptr + row * stride_branch_row + columns).to(tl.float32)
    # Match the BF16 residual value consumed by the unfused RMSNorm path.
    updated = (residual + gate * branch).to(tl.bfloat16).to(tl.float32)
    tl.store(residual_out_ptr + row * hidden_size + columns, updated)
    return updated, tl.sum(updated * updated, axis=0)


@triton.jit
def _affine_segment(
    modulated_out_ptr,
    updated,
    weight_ptr,
    shift_ptr,
    scale_ptr,
    columns,
    row,
    index,
    inv,
    hidden_size: tl.constexpr,
    stride_shift_row,
    stride_scale_row,
):
    """Normalize ``updated`` of ``columns`` and apply the indexed affine."""
    weight = tl.load(weight_ptr + columns).to(tl.float32)
    shift = tl.load(shift_ptr + index * stride_shift_row + columns).to(tl.float32)
    scale = tl.load(scale_ptr + index * stride_scale_row + columns).to(tl.float32)
    normalized = updated * inv * weight
    output = normalized * (1.0 + scale) + shift
    tl.store(modulated_out_ptr + row * hidden_size + columns, output)


@triton.jit
def _indexed_gate_rms_norm_scale_shift_segmented_kernel(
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
    seg0: tl.constexpr,
    seg1: tl.constexpr,
    seg2: tl.constexpr,
):
    """Same result as the whole-row kernel for ``hidden_size`` a multiple of 64.

    ``seg0``, ``seg1`` and ``seg2`` are the powers of two of ``hidden_size`` in descending
    order; an unused segment is 0. The whole-row kernel sums the squares of one row over
    ``next_power_of_2(hidden_size)`` lanes padded with zeros, which is the sum of the same
    tree over each segment, added from the last segment to the first. Every lane here is a
    real element, so the loads and stores carry no mask.
    """
    row = tl.program_id(0) + row_offset
    index = tl.load(indices_ptr + row * stride_indices)

    columns0 = tl.arange(0, seg0)
    updated0, sum0 = _gated_residual_segment(
        residual_out_ptr,
        residual_ptr,
        gate_ptr,
        branch_ptr,
        columns0,
        row,
        index,
        hidden_size,
        stride_residual_row,
        stride_gate_row,
        stride_branch_row,
    )
    total = sum0
    if seg1 > 0:
        columns1 = seg0 + tl.arange(0, seg1)
        updated1, sum1 = _gated_residual_segment(
            residual_out_ptr,
            residual_ptr,
            gate_ptr,
            branch_ptr,
            columns1,
            row,
            index,
            hidden_size,
            stride_residual_row,
            stride_gate_row,
            stride_branch_row,
        )
        tail = sum1
        if seg2 > 0:
            columns2 = seg0 + seg1 + tl.arange(0, seg2)
            updated2, sum2 = _gated_residual_segment(
                residual_out_ptr,
                residual_ptr,
                gate_ptr,
                branch_ptr,
                columns2,
                row,
                index,
                hidden_size,
                stride_residual_row,
                stride_gate_row,
                stride_branch_row,
            )
            tail = sum1 + sum2
        total = sum0 + tail
    variance = total / hidden_size
    inv = tl.rsqrt(variance + eps)

    _affine_segment(
        modulated_out_ptr,
        updated0,
        weight_ptr,
        shift_ptr,
        scale_ptr,
        columns0,
        row,
        index,
        inv,
        hidden_size,
        stride_shift_row,
        stride_scale_row,
    )
    if seg1 > 0:
        _affine_segment(
            modulated_out_ptr,
            updated1,
            weight_ptr,
            shift_ptr,
            scale_ptr,
            columns1,
            row,
            index,
            inv,
            hidden_size,
            stride_shift_row,
            stride_scale_row,
        )
        if seg2 > 0:
            _affine_segment(
                modulated_out_ptr,
                updated2,
                weight_ptr,
                shift_ptr,
                scale_ptr,
                columns2,
                row,
                index,
                inv,
                hidden_size,
                stride_shift_row,
                stride_scale_row,
            )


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
    """Fuse gated residual, the following RMSNorm, and AdaLN affine with the segmented kernel."""
    rows, hidden_size = residual.shape
    if not supports(hidden_size):
        raise ValueError(f"The segmented kernel does not cover hidden_size {hidden_size}")
    residual_out = torch.empty_like(residual)
    modulated_out = torch.empty_like(residual)
    if rows:
        seg0, seg1, seg2 = (segments_of(hidden_size) + [0, 0])[:3]
        _launch_row_chunks(
            _indexed_gate_rms_norm_scale_shift_segmented_kernel,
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
            seg0=seg0,
            seg1=seg1,
            seg2=seg2,
            num_warps=_segmented_num_warps,
        )
    return residual_out, modulated_out


__all__ = ["_indexed_gate_rms_norm_scale_shift_impl", "segments_of", "set_segmented_num_warps", "supports"]
