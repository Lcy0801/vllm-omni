# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exact NPU kernels for ``indexed_gate_rms_norm_scale_shift`` that keep the gated residual live.

The whole-row kernel reduces the variance over ``next_power_of_2(hidden_size)`` masked lanes.
The tiled exact kernel takes that reduction from a reload of the stored row and then reloads
the row a second time to normalize it. Both kernels here normalize from the gated residual
they still hold in registers. The ``reload`` kernel takes the variance from the stored row,
reloaded once with the mask of the whole-row kernel. The ``join`` kernel takes it from the
gated residual itself: the row is cut into equal tiles, the last one padded with zeros, and
the tiles are joined in order into one ``next_power_of_2(hidden_size)``-lane vector, so no
row is read for the variance at all.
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
_LIVE_TILE = 1792
_JOIN_TILE = 1024
_JOIN_TILE2048 = 2048
_JOIN_TILE4096 = 4096
_JOIN_TAIL_TILE = 4096
_JOIN_TAIL_QUARTER = 1024
_JOIN_TAIL_SIXTEENTH = 256
_JOIN_TAIL3_HALF = 2048
_JOIN_TAIL3_QUARTER = 1024
_JOIN_TAIL3_SIXTEENTH = 256
_live_num_warps = int(os.environ.get("LIVE_NUM_WARPS", "4"))
_live_variance = os.environ.get("LIVE_VARIANCE", "reload")
_live_num_stages = int(os.environ.get("LIVE_NUM_STAGES", "0"))
_SOURCES = ("reload", "join", "join2048", "join4096", "jointail", "jointail3")


def set_variance_source(source: str) -> None:
    """Select where the live kernel takes the variance from: ``"reload"`` or ``"join"``."""
    global _live_variance
    if source not in _SOURCES:
        raise ValueError(f"The variance source must be one of {', '.join(_SOURCES)}, got {source!r}")
    _live_variance = source


def set_num_warps(num_warps: int) -> None:
    """Set ``num_warps`` of the live kernel launch in this process."""
    global _live_num_warps
    _live_num_warps = int(num_warps)


def set_num_stages(num_stages: int) -> None:
    """Set ``num_stages`` of the live kernel launch in this process; 0 leaves it to the compiler."""
    global _live_num_stages
    _live_num_stages = int(num_stages)


def supports(hidden_size: int) -> bool:
    """Whether the live kernels cover ``hidden_size``."""
    return (
        hidden_size
        == 3 * _LIVE_TILE
        == 5 * _JOIN_TILE + _JOIN_TILE // 4
        == 2 * _JOIN_TILE2048 + 5 * _JOIN_TILE2048 // 8
        == _JOIN_TILE4096 + 5 * _JOIN_TILE4096 // 16
        == _JOIN_TAIL_TILE + _JOIN_TAIL_QUARTER + _JOIN_TAIL_SIXTEENTH
        == 2 * _JOIN_TAIL3_HALF + _JOIN_TAIL3_QUARTER + _JOIN_TAIL3_SIXTEENTH
    )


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
def _gated_tile(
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
    """Return the gated residual of ``columns`` and store it."""
    residual = tl.load(residual_ptr + row * stride_residual_row + columns).to(tl.float32)
    gate = tl.load(gate_ptr + index * stride_gate_row + columns).to(tl.float32)
    branch = tl.load(branch_ptr + row * stride_branch_row + columns).to(tl.float32)
    # Match the BF16 residual value consumed by the unfused RMSNorm path.
    updated = (residual + gate * branch).to(tl.bfloat16).to(tl.float32)
    tl.store(residual_out_ptr + row * hidden_size + columns, updated)
    return updated


@triton.jit
def _gated_tile_masked(
    residual_out_ptr,
    residual_ptr,
    gate_ptr,
    branch_ptr,
    columns,
    mask,
    row,
    index,
    hidden_size: tl.constexpr,
    stride_residual_row,
    stride_gate_row,
    stride_branch_row,
):
    """Return the gated residual of ``columns``, zero outside ``mask``, and store it."""
    residual = tl.load(residual_ptr + row * stride_residual_row + columns, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + index * stride_gate_row + columns, mask=mask, other=0.0).to(tl.float32)
    branch = tl.load(branch_ptr + row * stride_branch_row + columns, mask=mask, other=0.0).to(tl.float32)
    updated = (residual + gate * branch).to(tl.bfloat16).to(tl.float32)
    tl.store(residual_out_ptr + row * hidden_size + columns, updated, mask=mask)
    return updated


@triton.jit
def _affine_tile(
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
def _affine_tile_masked(
    modulated_out_ptr,
    updated,
    weight_ptr,
    shift_ptr,
    scale_ptr,
    columns,
    mask,
    row,
    index,
    inv,
    hidden_size: tl.constexpr,
    stride_shift_row,
    stride_scale_row,
):
    """Normalize ``updated`` of ``columns`` and apply the indexed affine, inside ``mask``."""
    weight = tl.load(weight_ptr + columns, mask=mask, other=0.0).to(tl.float32)
    shift = tl.load(shift_ptr + index * stride_shift_row + columns, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr + index * stride_scale_row + columns, mask=mask, other=0.0).to(tl.float32)
    normalized = updated * inv * weight
    output = normalized * (1.0 + scale) + shift
    tl.store(modulated_out_ptr + row * hidden_size + columns, output, mask=mask)


@triton.jit
def _concat2(a, b, length: tl.constexpr):
    """Return ``a`` followed by ``b``; both are one-dimensional with the same length."""
    return tl.reshape(tl.join(a, b), [length])


@triton.jit
def _indexed_gate_rms_norm_scale_shift_live_kernel(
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
    block_n: tl.constexpr,
    tile: tl.constexpr,
):
    """Same result as the whole-row kernel for ``hidden_size`` three times ``tile``.

    The variance is the whole-row reduction of the stored row, reloaded with the same mask as
    the whole-row kernel, so it has the same bits. The three gated residual tiles stay live
    from the first pass and are normalized in place of a second reload.
    """
    row = tl.program_id(0) + row_offset
    index = tl.load(indices_ptr + row * stride_indices)
    c = tl.arange(0, tile)
    updated0 = _gated_tile(
        residual_out_ptr,
        residual_ptr,
        gate_ptr,
        branch_ptr,
        c,
        row,
        index,
        hidden_size,
        stride_residual_row,
        stride_gate_row,
        stride_branch_row,
    )
    updated1 = _gated_tile(
        residual_out_ptr,
        residual_ptr,
        gate_ptr,
        branch_ptr,
        tile + c,
        row,
        index,
        hidden_size,
        stride_residual_row,
        stride_gate_row,
        stride_branch_row,
    )
    updated2 = _gated_tile(
        residual_out_ptr,
        residual_ptr,
        gate_ptr,
        branch_ptr,
        2 * tile + c,
        row,
        index,
        hidden_size,
        stride_residual_row,
        stride_gate_row,
        stride_branch_row,
    )
    columns = tl.arange(0, block_n)
    mask = columns < hidden_size
    whole = tl.load(residual_out_ptr + row * hidden_size + columns, mask=mask, other=0.0).to(tl.float32)
    variance = tl.sum(whole * whole, axis=0) / hidden_size
    inv = tl.rsqrt(variance + eps)
    _affine_tile(
        modulated_out_ptr,
        updated0,
        weight_ptr,
        shift_ptr,
        scale_ptr,
        c,
        row,
        index,
        inv,
        hidden_size,
        stride_shift_row,
        stride_scale_row,
    )
    _affine_tile(
        modulated_out_ptr,
        updated1,
        weight_ptr,
        shift_ptr,
        scale_ptr,
        tile + c,
        row,
        index,
        inv,
        hidden_size,
        stride_shift_row,
        stride_scale_row,
    )
    _affine_tile(
        modulated_out_ptr,
        updated2,
        weight_ptr,
        shift_ptr,
        scale_ptr,
        2 * tile + c,
        row,
        index,
        inv,
        hidden_size,
        stride_shift_row,
        stride_scale_row,
    )


@triton.jit
def _indexed_gate_rms_norm_scale_shift_livejoin_kernel(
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
    block_n: tl.constexpr,
    tile: tl.constexpr,
):
    """Same result as the whole-row kernel for ``hidden_size`` five tiles and a quarter.

    Five tiles hold the first ``5 * tile`` lanes. The sixth tile holds the remaining quarter
    and zeros, and two more zero tiles follow, so the eight tiles are the ``block_n`` lanes of
    the whole-row kernel in order. The variance is the whole-row reduction of that vector,
    taken from the gated residual without reading the row again.
    """
    row = tl.program_id(0) + row_offset
    index = tl.load(indices_ptr + row * stride_indices)
    c = tl.arange(0, tile)
    updated0 = _gated_tile(
        residual_out_ptr,
        residual_ptr,
        gate_ptr,
        branch_ptr,
        c,
        row,
        index,
        hidden_size,
        stride_residual_row,
        stride_gate_row,
        stride_branch_row,
    )
    updated1 = _gated_tile(
        residual_out_ptr,
        residual_ptr,
        gate_ptr,
        branch_ptr,
        tile + c,
        row,
        index,
        hidden_size,
        stride_residual_row,
        stride_gate_row,
        stride_branch_row,
    )
    updated2 = _gated_tile(
        residual_out_ptr,
        residual_ptr,
        gate_ptr,
        branch_ptr,
        2 * tile + c,
        row,
        index,
        hidden_size,
        stride_residual_row,
        stride_gate_row,
        stride_branch_row,
    )
    updated3 = _gated_tile(
        residual_out_ptr,
        residual_ptr,
        gate_ptr,
        branch_ptr,
        3 * tile + c,
        row,
        index,
        hidden_size,
        stride_residual_row,
        stride_gate_row,
        stride_branch_row,
    )
    updated4 = _gated_tile(
        residual_out_ptr,
        residual_ptr,
        gate_ptr,
        branch_ptr,
        4 * tile + c,
        row,
        index,
        hidden_size,
        stride_residual_row,
        stride_gate_row,
        stride_branch_row,
    )
    tail_columns = 5 * tile + c
    tail_mask = tail_columns < hidden_size
    updated5 = _gated_tile_masked(
        residual_out_ptr,
        residual_ptr,
        gate_ptr,
        branch_ptr,
        tail_columns,
        tail_mask,
        row,
        index,
        hidden_size,
        stride_residual_row,
        stride_gate_row,
        stride_branch_row,
    )
    zeros = tl.zeros([tile], tl.float32)
    pair01 = _concat2(updated0, updated1, 2 * tile)
    pair23 = _concat2(updated2, updated3, 2 * tile)
    pair45 = _concat2(updated4, updated5, 2 * tile)
    pair67 = _concat2(zeros, zeros, 2 * tile)
    half0 = _concat2(pair01, pair23, 4 * tile)
    half1 = _concat2(pair45, pair67, 4 * tile)
    whole = _concat2(half0, half1, block_n)
    variance = tl.sum(whole * whole, axis=0) / hidden_size
    inv = tl.rsqrt(variance + eps)
    _affine_tile(
        modulated_out_ptr,
        updated0,
        weight_ptr,
        shift_ptr,
        scale_ptr,
        c,
        row,
        index,
        inv,
        hidden_size,
        stride_shift_row,
        stride_scale_row,
    )
    _affine_tile(
        modulated_out_ptr,
        updated1,
        weight_ptr,
        shift_ptr,
        scale_ptr,
        tile + c,
        row,
        index,
        inv,
        hidden_size,
        stride_shift_row,
        stride_scale_row,
    )
    _affine_tile(
        modulated_out_ptr,
        updated2,
        weight_ptr,
        shift_ptr,
        scale_ptr,
        2 * tile + c,
        row,
        index,
        inv,
        hidden_size,
        stride_shift_row,
        stride_scale_row,
    )
    _affine_tile(
        modulated_out_ptr,
        updated3,
        weight_ptr,
        shift_ptr,
        scale_ptr,
        3 * tile + c,
        row,
        index,
        inv,
        hidden_size,
        stride_shift_row,
        stride_scale_row,
    )
    _affine_tile(
        modulated_out_ptr,
        updated4,
        weight_ptr,
        shift_ptr,
        scale_ptr,
        4 * tile + c,
        row,
        index,
        inv,
        hidden_size,
        stride_shift_row,
        stride_scale_row,
    )
    _affine_tile_masked(
        modulated_out_ptr,
        updated5,
        weight_ptr,
        shift_ptr,
        scale_ptr,
        tail_columns,
        tail_mask,
        row,
        index,
        inv,
        hidden_size,
        stride_shift_row,
        stride_scale_row,
    )


@triton.jit
def _indexed_gate_rms_norm_scale_shift_livejoin2048_kernel(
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
    block_n: tl.constexpr,
    tile: tl.constexpr,
):
    """Same result as the whole-row kernel for ``hidden_size`` two tiles and five eighths of one.

    Two tiles hold the first ``2 * tile`` lanes. The third holds the remaining five eighths
    and zeros, and a fourth tile of zeros follows, so the four tiles are the ``block_n`` lanes
    of the whole-row kernel in order. The variance is the whole-row reduction of that vector.
    """
    row = tl.program_id(0) + row_offset
    index = tl.load(indices_ptr + row * stride_indices)
    c = tl.arange(0, tile)
    updated0 = _gated_tile(
        residual_out_ptr,
        residual_ptr,
        gate_ptr,
        branch_ptr,
        c,
        row,
        index,
        hidden_size,
        stride_residual_row,
        stride_gate_row,
        stride_branch_row,
    )
    updated1 = _gated_tile(
        residual_out_ptr,
        residual_ptr,
        gate_ptr,
        branch_ptr,
        tile + c,
        row,
        index,
        hidden_size,
        stride_residual_row,
        stride_gate_row,
        stride_branch_row,
    )
    tail_columns = 2 * tile + c
    tail_mask = tail_columns < hidden_size
    updated2 = _gated_tile_masked(
        residual_out_ptr,
        residual_ptr,
        gate_ptr,
        branch_ptr,
        tail_columns,
        tail_mask,
        row,
        index,
        hidden_size,
        stride_residual_row,
        stride_gate_row,
        stride_branch_row,
    )
    zeros = tl.zeros([tile], tl.float32)
    half0 = _concat2(updated0, updated1, 2 * tile)
    half1 = _concat2(updated2, zeros, 2 * tile)
    whole = _concat2(half0, half1, block_n)
    variance = tl.sum(whole * whole, axis=0) / hidden_size
    inv = tl.rsqrt(variance + eps)
    _affine_tile(
        modulated_out_ptr,
        updated0,
        weight_ptr,
        shift_ptr,
        scale_ptr,
        c,
        row,
        index,
        inv,
        hidden_size,
        stride_shift_row,
        stride_scale_row,
    )
    _affine_tile(
        modulated_out_ptr,
        updated1,
        weight_ptr,
        shift_ptr,
        scale_ptr,
        tile + c,
        row,
        index,
        inv,
        hidden_size,
        stride_shift_row,
        stride_scale_row,
    )
    _affine_tile_masked(
        modulated_out_ptr,
        updated2,
        weight_ptr,
        shift_ptr,
        scale_ptr,
        tail_columns,
        tail_mask,
        row,
        index,
        inv,
        hidden_size,
        stride_shift_row,
        stride_scale_row,
    )


@triton.jit
def _indexed_gate_rms_norm_scale_shift_livejoin4096_kernel(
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
    block_n: tl.constexpr,
    tile: tl.constexpr,
):
    """Same result as the whole-row kernel for ``hidden_size`` one tile and five sixteenths of one.

    The first tile holds the first ``tile`` lanes. The second holds the remaining lanes and
    zeros up to ``block_n``, so the two tiles are the ``block_n`` lanes of the whole-row kernel
    in order and one join is enough.
    """
    row = tl.program_id(0) + row_offset
    index = tl.load(indices_ptr + row * stride_indices)
    c = tl.arange(0, tile)
    updated0 = _gated_tile(
        residual_out_ptr,
        residual_ptr,
        gate_ptr,
        branch_ptr,
        c,
        row,
        index,
        hidden_size,
        stride_residual_row,
        stride_gate_row,
        stride_branch_row,
    )
    tail_columns = tile + c
    tail_mask = tail_columns < hidden_size
    updated1 = _gated_tile_masked(
        residual_out_ptr,
        residual_ptr,
        gate_ptr,
        branch_ptr,
        tail_columns,
        tail_mask,
        row,
        index,
        hidden_size,
        stride_residual_row,
        stride_gate_row,
        stride_branch_row,
    )
    whole = _concat2(updated0, updated1, block_n)
    variance = tl.sum(whole * whole, axis=0) / hidden_size
    inv = tl.rsqrt(variance + eps)
    _affine_tile(
        modulated_out_ptr,
        updated0,
        weight_ptr,
        shift_ptr,
        scale_ptr,
        c,
        row,
        index,
        inv,
        hidden_size,
        stride_shift_row,
        stride_scale_row,
    )
    _affine_tile_masked(
        modulated_out_ptr,
        updated1,
        weight_ptr,
        shift_ptr,
        scale_ptr,
        tail_columns,
        tail_mask,
        row,
        index,
        inv,
        hidden_size,
        stride_shift_row,
        stride_scale_row,
    )


@triton.jit
def _indexed_gate_rms_norm_scale_shift_livejoin_tail_kernel(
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
    tile: tl.constexpr,
    quarter: tl.constexpr,
    sixteenth: tl.constexpr,
):
    """Same result as the whole-row kernel for ``hidden_size`` = tile + quarter + sixteenth.

    The whole-row reduction adds the squares of the 64-lane blocks lane by lane in a fold over
    the blocks. The blocks past ``hidden_size`` are zero, so they drop out and the reduction is
    the one of ``tile`` squares whose first ``quarter + sixteenth`` lanes carry the squares of
    the tail: the squares of the first tile plus the squares of the tail in front of zeros.
    """
    row = tl.program_id(0) + row_offset
    index = tl.load(indices_ptr + row * stride_indices)
    c = tl.arange(0, tile)
    updated0 = _gated_tile(
        residual_out_ptr,
        residual_ptr,
        gate_ptr,
        branch_ptr,
        c,
        row,
        index,
        hidden_size,
        stride_residual_row,
        stride_gate_row,
        stride_branch_row,
    )
    tail_a_columns = tile + tl.arange(0, quarter)
    tail_a = _gated_tile(
        residual_out_ptr,
        residual_ptr,
        gate_ptr,
        branch_ptr,
        tail_a_columns,
        row,
        index,
        hidden_size,
        stride_residual_row,
        stride_gate_row,
        stride_branch_row,
    )
    tail_b_columns = tile + quarter + tl.arange(0, sixteenth)
    tail_b = _gated_tile(
        residual_out_ptr,
        residual_ptr,
        gate_ptr,
        branch_ptr,
        tail_b_columns,
        row,
        index,
        hidden_size,
        stride_residual_row,
        stride_gate_row,
        stride_branch_row,
    )
    zeros16 = tl.zeros([sixteenth], tl.float32)
    zeros8 = tl.zeros([sixteenth * 2], tl.float32)
    zeros4 = tl.zeros([quarter], tl.float32)
    zeros2 = tl.zeros([quarter * 2], tl.float32)
    squares_a = tail_a * tail_a
    squares_b = tail_b * tail_b
    part = _concat2(squares_b, zeros16, sixteenth * 2)
    part = _concat2(part, zeros8, quarter)
    part = _concat2(squares_a, part, quarter * 2)
    padded_tail = _concat2(part, zeros2, tile)
    squares = updated0 * updated0 + padded_tail
    variance = tl.sum(squares, axis=0) / hidden_size
    inv = tl.rsqrt(variance + eps)
    _affine_tile(
        modulated_out_ptr,
        updated0,
        weight_ptr,
        shift_ptr,
        scale_ptr,
        c,
        row,
        index,
        inv,
        hidden_size,
        stride_shift_row,
        stride_scale_row,
    )
    _affine_tile(
        modulated_out_ptr,
        tail_a,
        weight_ptr,
        shift_ptr,
        scale_ptr,
        tail_a_columns,
        row,
        index,
        inv,
        hidden_size,
        stride_shift_row,
        stride_scale_row,
    )
    _affine_tile(
        modulated_out_ptr,
        tail_b,
        weight_ptr,
        shift_ptr,
        scale_ptr,
        tail_b_columns,
        row,
        index,
        inv,
        hidden_size,
        stride_shift_row,
        stride_scale_row,
    )


@triton.jit
def _fold_halves(v, width: tl.constexpr):
    """Add the upper half of v to its lower half, lane by lane."""
    return tl.sum(tl.reshape(v, [2, width]), axis=0)


@triton.jit
def _indexed_gate_rms_norm_scale_shift_livejoin_tail3_kernel(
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
    half: tl.constexpr,
    quarter: tl.constexpr,
    sixteenth: tl.constexpr,
):
    """Same result as the whole-row kernel for hidden_size = 2 * half + quarter + sixteenth.

    The whole-row reduction folds the 64-lane blocks into each other lane by lane. Its first
    fold adds the squares of the first half lanes, whose first quarter + sixteenth lanes
    also carry the squares of the tail, to the squares of the second half lanes. The
    remaining folds and the tree over the 64 lanes are written out, so no vector is wider
    than half.
    """
    row = tl.program_id(0) + row_offset
    index = tl.load(indices_ptr + row * stride_indices)
    columns0 = tl.arange(0, half)
    columns1 = half + tl.arange(0, half)
    columns2 = 2 * half + tl.arange(0, quarter)
    columns3 = 2 * half + quarter + tl.arange(0, sixteenth)
    updated0 = _gated_tile(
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
    updated1 = _gated_tile(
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
    tail_a = _gated_tile(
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
    tail_b = _gated_tile(
        residual_out_ptr,
        residual_ptr,
        gate_ptr,
        branch_ptr,
        columns3,
        row,
        index,
        hidden_size,
        stride_residual_row,
        stride_gate_row,
        stride_branch_row,
    )
    zeros16 = tl.zeros([sixteenth], tl.float32)
    zeros8 = tl.zeros([sixteenth * 2], tl.float32)
    squares_a = tail_a * tail_a
    squares_b = tail_b * tail_b
    part = _concat2(squares_b, zeros16, sixteenth * 2)
    part = _concat2(part, zeros8, quarter)
    padded_tail = _concat2(squares_a, part, half)
    squares = updated0 * updated0 + padded_tail + updated1 * updated1
    squares = _fold_halves(squares, half // 2)
    squares = _fold_halves(squares, half // 4)
    squares = _fold_halves(squares, half // 8)
    squares = _fold_halves(squares, half // 16)
    squares = _fold_halves(squares, half // 32)
    variance = tl.sum(squares, axis=0) / hidden_size
    inv = tl.rsqrt(variance + eps)
    _affine_tile(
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
    _affine_tile(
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
    _affine_tile(
        modulated_out_ptr,
        tail_a,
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
    _affine_tile(
        modulated_out_ptr,
        tail_b,
        weight_ptr,
        shift_ptr,
        scale_ptr,
        columns3,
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
    """Fuse gated residual, the following RMSNorm, and AdaLN affine with a live kernel."""
    rows, hidden_size = residual.shape
    if not supports(hidden_size):
        raise ValueError(f"The live kernels do not cover hidden_size {hidden_size}")
    residual_out = torch.empty_like(residual)
    modulated_out = torch.empty_like(residual)
    if rows:
        args = (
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
        )
        if _live_variance == "jointail3":
            _launch_row_chunks(
                _indexed_gate_rms_norm_scale_shift_livejoin_tail3_kernel,
                rows,
                residual.device.type,
                *args,
                half=_JOIN_TAIL3_HALF,
                quarter=_JOIN_TAIL3_QUARTER,
                sixteenth=_JOIN_TAIL3_SIXTEENTH,
                num_warps=_live_num_warps,
            )
        elif _live_variance == "jointail":
            _launch_row_chunks(
                _indexed_gate_rms_norm_scale_shift_livejoin_tail_kernel,
                rows,
                residual.device.type,
                *args,
                tile=_JOIN_TAIL_TILE,
                quarter=_JOIN_TAIL_QUARTER,
                sixteenth=_JOIN_TAIL_SIXTEENTH,
                num_warps=_live_num_warps,
            )
        elif _live_variance == "join4096":
            _launch_row_chunks(
                _indexed_gate_rms_norm_scale_shift_livejoin4096_kernel,
                rows,
                residual.device.type,
                *args,
                block_n=triton.next_power_of_2(hidden_size),
                tile=_JOIN_TILE4096,
                num_warps=_live_num_warps,
            )
        elif _live_variance == "join2048":
            _launch_row_chunks(
                _indexed_gate_rms_norm_scale_shift_livejoin2048_kernel,
                rows,
                residual.device.type,
                *args,
                block_n=triton.next_power_of_2(hidden_size),
                tile=_JOIN_TILE2048,
                num_warps=_live_num_warps,
            )
        elif _live_variance == "join":
            _launch_row_chunks(
                _indexed_gate_rms_norm_scale_shift_livejoin_kernel,
                rows,
                residual.device.type,
                *args,
                block_n=triton.next_power_of_2(hidden_size),
                tile=_JOIN_TILE,
                num_warps=_live_num_warps,
            )
        else:
            _launch_row_chunks(
                _indexed_gate_rms_norm_scale_shift_live_kernel,
                rows,
                residual.device.type,
                *args,
                block_n=triton.next_power_of_2(hidden_size),
                tile=_LIVE_TILE,
                num_warps=_live_num_warps,
                **({"num_stages": _live_num_stages} if _live_num_stages else {}),
            )
    return residual_out, modulated_out


__all__ = ["_indexed_gate_rms_norm_scale_shift_impl", "set_num_warps", "set_variance_source", "supports"]
