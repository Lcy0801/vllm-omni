# SPDX-License-Identifier: Apache-2.0
"""CPU check of the segmented modulation kernel against the whole-row kernel.

Both Triton kernels are executed on the CPU through a small stand-in for ``triton`` and
``triton.language``, and their outputs are compared bit for bit. The stand-in reduces
``tl.sum`` with the tree the Ascend vector unit is documented to use: adjacent pairs inside
each 64-lane repeat, and a tree across repeats. One test switches it to a sequential
accumulation across repeats, where the two kernels no longer agree.

This checks the kernel sources and the arithmetic on the CPU. It does not show that the NPU
compiler emits that tree; only a run on the device, or its generated code, can.

Run from this directory: ``python test_segmented_cpu.py``
"""

from __future__ import annotations

import datetime
import hashlib
import importlib.util
import logging
import os
import pathlib
import sys
import types

import torch

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
UPSTREAM = pathlib.Path(
    os.environ.get("SEGMENTED_UPSTREAM", REPO / "vllm_omni" / "diffusion" / "layers" / "indexed_modulation.py")
)
SEGMENTED = HERE / "indexed_modulation_segmented.py"
EPS = 1e-5
REPEAT = 64
COVERED = (5376, 3584, 6144, 3072, 5120, 1536)


def fold_tree(x: torch.Tensor) -> torch.Tensor:
    """Sum the last dimension by adding adjacent pairs until one value is left."""
    while x.shape[-1] > 1:
        x = x[..., 0::2] + x[..., 1::2]
    return x[..., 0]


def tree_sum(x: torch.Tensor) -> torch.Tensor:
    """Binary tree over the lanes, after folding a tail that is not a power of two."""
    n = x.shape[-1]
    if n & (n - 1):
        head = 1 << (n.bit_length() - 1)
        zeros = torch.zeros(*x.shape[:-1], head - (n - head), dtype=x.dtype)
        x = x[..., :head] + torch.cat([x[..., head:], zeros], dim=-1)
    return fold_tree(x)


def seq_sum(x: torch.Tensor) -> torch.Tensor:
    """Binary tree inside each 64-lane repeat, then sequential accumulation across repeats."""
    n = x.shape[-1]
    if n % REPEAT:
        zeros = torch.zeros(*x.shape[:-1], REPEAT - n % REPEAT, dtype=x.dtype)
        x = torch.cat([x, zeros], dim=-1)
        n = x.shape[-1]
    blocks = fold_tree(x.reshape(*x.shape[:-1], n // REPEAT, REPEAT))
    acc = blocks[..., 0]
    for i in range(1, blocks.shape[-1]):
        acc = acc + blocks[..., i]
    return acc


def fold_half(x: torch.Tensor) -> torch.Tensor:
    """Fold the upper half into the lower half until one value is left."""
    while x.shape[-1] > 1:
        n = x.shape[-1] // 2
        x = x[..., :n] + x[..., n:]
    return x[..., 0]


def rep_half_sum(x: torch.Tensor) -> torch.Tensor:
    """Fold the 64-lane blocks into each other lane by lane, then the adjacent-pair tree over the lanes."""
    if x.shape[-1] <= REPEAT:
        return fold_tree(x)
    n = x.shape[-1]
    blocks = x.reshape(*x.shape[:-1], n // REPEAT, REPEAT)
    return fold_tree(fold_half(blocks.movedim(-2, -1)))


MODELS = {"tree": tree_sum, "seq": seq_sum, "rep+half": rep_half_sum}
_STATE = {"pid": (0, 0), "model": "tree"}


class _Ptr:
    """A pointer into a tensor plus an offset, which is an int or a tensor of lane offsets."""

    def __init__(self, base: torch.Tensor, offset=0):
        self.base = base
        self.offset = offset

    def __add__(self, other):
        return _Ptr(self.base, self.offset + other)

    __radd__ = __add__


class _TL:
    float32 = torch.float32
    bfloat16 = torch.bfloat16
    int32 = torch.int32
    int64 = torch.int64
    constexpr = None

    @staticmethod
    def arange(start, end):
        return torch.arange(start, end, dtype=torch.int64)

    @staticmethod
    def program_id(axis):
        return _STATE["pid"][axis]

    @staticmethod
    def load(ptr, mask=None, other=0.0):
        flat = ptr.base.reshape(-1)
        if mask is None:
            return flat[ptr.offset]
        safe = torch.where(mask, ptr.offset, torch.zeros_like(ptr.offset))
        return torch.where(mask, flat[safe], torch.full_like(flat[safe], other))

    @staticmethod
    def store(ptr, value, mask=None):
        flat = ptr.base.reshape(-1)
        value = value.to(flat.dtype)
        if mask is None:
            flat[ptr.offset] = value
            return
        mask = torch.broadcast_to(mask, value.shape)
        flat[ptr.offset[mask]] = value[mask]

    @staticmethod
    def sum(x, axis=0):
        return MODELS[_STATE["model"]](x.movedim(axis, -1))

    @staticmethod
    def rsqrt(x):
        return torch.rsqrt(x)

    @staticmethod
    def static_range(n):
        return range(n)

    @staticmethod
    def join(a, b):
        return torch.stack([a, b], dim=-1)

    @staticmethod
    def trans(x, *dims):
        return x.permute(*dims) if dims else x.permute(*reversed(range(x.dim())))

    @staticmethod
    def reshape(x, *shape):
        """Column-major reshape, which is what the device does (measured with the join probe)."""
        shape = shape[0] if len(shape) == 1 else shape
        if x.dim() == 1:
            return x.reshape(shape)
        if len(shape) == 1:
            return x.permute(*reversed(range(x.dim()))).reshape(shape)
        return x.reshape(*reversed(shape)).permute(*reversed(range(len(shape))))

    @staticmethod
    def zeros(shape, dtype):
        return torch.zeros(shape, dtype=dtype)


class _Kernel:
    def __init__(self, fn):
        self.fn = fn

    def __call__(self, *args, **kwargs):
        return self.fn(*args, **kwargs)

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            kwargs.pop("num_warps", None)
            kwargs.pop("num_stages", None)
            args = [_Ptr(arg) if isinstance(arg, torch.Tensor) else arg for arg in args]
            for pid0 in range(grid[0]):
                for pid1 in range(grid[1] if len(grid) > 1 else 1):
                    _STATE["pid"] = (pid0, pid1)
                    self.fn(*args, **kwargs)

        return launch


class _Triton:
    @staticmethod
    def jit(fn):
        return _Kernel(fn)

    @staticmethod
    def next_power_of_2(n):
        return 1 << (n - 1).bit_length()

    @staticmethod
    def cdiv(a, b):
        return -(-a // b)


def install_shim() -> None:
    """Make ``vllm.triton_utils`` resolve to the stand-in."""
    triton_utils = types.ModuleType("vllm.triton_utils")
    triton_utils.tl = _TL
    triton_utils.triton = _Triton
    torch_utils = types.ModuleType("vllm.utils.torch_utils")
    torch_utils.direct_register_custom_op = lambda **kwargs: None
    logger_module = types.ModuleType("vllm.logger")
    logger_module.init_logger = lambda name: logging.getLogger(name)
    sys.modules.update(
        {
            "vllm": types.ModuleType("vllm"),
            "vllm.utils": types.ModuleType("vllm.utils"),
            "vllm.utils.torch_utils": torch_utils,
            "vllm.triton_utils": triton_utils,
            "vllm.logger": logger_module,
        }
    )


def load(path: pathlib.Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def powers_of_two(hidden: int) -> list[int]:
    """The powers of two of ``hidden`` in descending order."""
    return [1 << bit for bit in range(hidden.bit_length() - 1, -1, -1) if hidden & (1 << bit)]


def inputs(rows: int, hidden: int, seed: int = 0):
    torch.manual_seed(seed)
    return (
        torch.randn(rows, hidden, dtype=torch.bfloat16),
        torch.randn(6, hidden, dtype=torch.bfloat16),
        torch.randn(rows, hidden, dtype=torch.bfloat16),
        torch.randn(hidden, dtype=torch.bfloat16),
        torch.randn(6, hidden, dtype=torch.bfloat16),
        torch.randn(6, hidden, dtype=torch.bfloat16),
        torch.randint(0, 6, (rows,)),
    )


def updated_residual(args) -> torch.Tensor:
    residual, gate, _, _, _, _, indices = args
    gate = gate.index_select(0, indices).float()
    return (residual.float() + gate * args[2].float()).to(torch.bfloat16).float()


def modulate(args, updated: torch.Tensor, total: torch.Tensor) -> torch.Tensor:
    _, _, _, weight, shift, scale, indices = args
    hidden = updated.shape[1]
    inv = torch.rsqrt(total / hidden + EPS)
    normalized = updated * inv[:, None] * weight.float()
    return (normalized * (1.0 + scale.index_select(0, indices).float()) + shift.index_select(0, indices).float()).to(
        torch.bfloat16
    )


def reference(args, model: str):
    """Torch implementation of the whole-row kernel under ``model``."""
    updated = updated_residual(args)
    hidden = updated.shape[1]
    zeros = torch.zeros(updated.shape[0], (1 << (hidden - 1).bit_length()) - hidden)
    total = MODELS[model](torch.cat([updated * updated, zeros], dim=-1))
    return updated.to(torch.bfloat16), modulate(args, updated, total)


def segment_trees(squares: torch.Tensor, hidden: int) -> list[torch.Tensor]:
    """Tree sum of each power-of-two segment of ``squares``."""
    sums, start = [], 0
    for length in powers_of_two(hidden):
        sums.append(fold_tree(squares[:, start : start + length]))
        start += length
    return sums


def run_upstream(args):
    """Launch the whole-row kernel of the upstream module, bypassing its CPU fallback."""
    residual, gate, branch, weight, shift, scale, indices = args
    rows, hidden = residual.shape
    residual_out = torch.empty_like(residual)
    modulated_out = torch.empty_like(residual)
    upstream._launch_row_chunks(
        upstream._indexed_gate_rms_norm_scale_shift_kernel,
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
        block_n=_Triton.next_power_of_2(hidden),
        num_warps=8,
    )
    return residual_out, modulated_out


def test_segments_of():
    """The module splits ``hidden_size`` into its powers of two."""
    for hidden in COVERED + (7680, 1, 0):
        assert segmented.segments_of(hidden) == powers_of_two(hidden)
    assert all(segmented.supports(hidden) for hidden in COVERED)
    assert not segmented.supports(7680)
    assert not segmented.supports(5376 + 16)
    return f"{len(COVERED) + 3} hidden sizes"


def test_reduction_identity():
    """The padded tree is the right-to-left sum of the segment trees."""
    torch.manual_seed(1)
    for hidden in COVERED + (7680,):
        x = torch.randn(64, hidden).abs().float()
        zeros = torch.zeros(64, (1 << (hidden - 1).bit_length()) - hidden)
        padded = fold_tree(torch.cat([x, zeros], dim=-1))
        sums = segment_trees(x, hidden)
        right = sums[-1]
        for value in reversed(sums[:-1]):
            right = value + right
        assert torch.equal(padded, right), hidden
    return f"{len(COVERED) + 1} hidden sizes, 64 rows each, 0 ulp"


def test_shim_runs_upstream_like_reference():
    """The stand-in executes the whole-row kernel exactly as the torch reference."""
    _STATE["model"] = "tree"
    args = inputs(6, 5376)
    out = run_upstream(args)
    ref = reference(args, "tree")
    assert torch.equal(out[0], ref[0])
    assert torch.equal(out[1], ref[1])
    assert torch.equal(out[0], updated_residual(args).to(torch.bfloat16))
    return "6 rows x 5376, both outputs bitwise equal"


def test_segmented_matches_upstream():
    """The segmented kernel returns the tensors of the whole-row kernel."""
    _STATE["model"] = "tree"
    for hidden in COVERED:
        args = inputs(6, hidden)
        whole = run_upstream(args)
        parts = segmented._indexed_gate_rms_norm_scale_shift_impl(*args, EPS)
        assert torch.equal(whole[0], parts[0]), hidden
        assert torch.equal(whole[1], parts[1]), hidden
    return f"{len(COVERED)} hidden sizes, 6 rows each, both outputs bitwise equal"


def test_live_matches_upstream():
    """The live kernel returns the tensors of the whole-row kernel."""
    _STATE["model"] = "tree"
    live = load(HERE / "indexed_modulation_live.py", "indexed_modulation_live")
    args = inputs(6, 5376)
    whole = run_upstream(args)
    got = live._indexed_gate_rms_norm_scale_shift_impl(*args, EPS)
    assert torch.equal(whole[0], got[0])
    assert torch.equal(whole[1], got[1])
    return "6 rows x 5376, both outputs bitwise equal"


def test_livejoin_matches_upstream():
    """The live kernel with a joined variance returns the tensors of the whole-row kernel."""
    _STATE["model"] = "tree"
    joined = load(HERE / "indexed_modulation_livejoin.py", "indexed_modulation_livejoin")
    args = inputs(6, 5376)
    whole = run_upstream(args)
    got = joined._indexed_gate_rms_norm_scale_shift_impl(*args, EPS)
    assert torch.equal(whole[0], got[0])
    assert torch.equal(whole[1], got[1])
    return "6 rows x 5376, both outputs bitwise equal"


def test_livejoin2048_matches_upstream():
    """The live kernel with 2048-lane tiles and a joined variance returns the whole-row tensors."""
    _STATE["model"] = "tree"
    joined = load(HERE / "indexed_modulation_livejoin2048.py", "indexed_modulation_livejoin2048")
    args = inputs(6, 5376)
    whole = run_upstream(args)
    got = joined._indexed_gate_rms_norm_scale_shift_impl(*args, EPS)
    assert torch.equal(whole[0], got[0])
    assert torch.equal(whole[1], got[1])
    return "6 rows x 5376, both outputs bitwise equal"


def test_livejoin4096_matches_upstream():
    """The live kernel with one join of a 4096-lane tile and a masked tail returns the whole-row tensors."""
    _STATE["model"] = "tree"
    joined = load(HERE / "indexed_modulation_livejoin4096.py", "indexed_modulation_livejoin4096")
    args = inputs(6, 5376)
    whole = run_upstream(args)
    got = joined._indexed_gate_rms_norm_scale_shift_impl(*args, EPS)
    assert torch.equal(whole[0], got[0])
    assert torch.equal(whole[1], got[1])
    return "6 rows x 5376, both outputs bitwise equal"


def test_integrated_exact_live_matches_upstream():
    """The exact kernel of the integrated file returns the tensors of the whole-row kernel."""
    _STATE["model"] = "tree"
    integrated = load(HERE / "indexed_modulation_exact_live.py", "indexed_modulation_exact_live")
    args = inputs(6, 5376)
    whole = run_upstream(args)
    residual, gate, branch, weight, shift, scale, indices = args
    rows, hidden = residual.shape
    residual_out = torch.empty_like(residual)
    modulated_out = torch.empty_like(residual)
    integrated._launch_row_chunks(
        integrated._indexed_gate_rms_norm_scale_shift_npu_kernel,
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
        block_n=_Triton.next_power_of_2(hidden),
        tile=integrated._NPU_TILED_BLOCK,
        num_warps=4,
        num_stages=1,
    )
    assert torch.equal(whole[0], residual_out)
    assert torch.equal(whole[1], modulated_out)
    return "6 rows x 5376, both outputs bitwise equal"


def test_integrated_branch_exact_live_matches_upstream():
    """The exact live kernel added to the integrated branch returns the whole-row tensors."""
    _STATE["model"] = "tree"
    integrated = load(HERE / "indexed_modulation_integrated_exact_live.py", "indexed_modulation_integrated")
    args = inputs(6, 5376)
    whole = run_upstream(args)
    residual, gate, branch, weight, shift, scale, indices = args
    rows, hidden = residual.shape
    residual_out = torch.empty_like(residual)
    modulated_out = torch.empty_like(residual)
    integrated._launch_row_chunks(
        integrated._indexed_gate_rms_norm_scale_shift_npu_live_kernel,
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
        block_n=_Triton.next_power_of_2(hidden),
        tile=integrated._NPU_EXACT_LIVE_TILE,
        num_warps=4,
        num_stages=1,
    )
    assert torch.equal(whole[0], residual_out)
    assert torch.equal(whole[1], modulated_out)
    return "6 rows x 5376, both outputs bitwise equal"


def test_livejoin_tail_matches_upstream():
    """The live kernel with the tail padded into a 4096-lane vector returns the whole-row tensors."""
    _STATE["model"] = "rep+half"
    try:
        joined = load(HERE / "indexed_modulation_livejoin_tail.py", "indexed_modulation_livejoin_tail")
        args = inputs(6, 5376)
        whole = run_upstream(args)
        got = joined._indexed_gate_rms_norm_scale_shift_impl(*args, EPS)
    finally:
        _STATE["model"] = "tree"
    assert torch.equal(whole[0], got[0])
    assert torch.equal(whole[1], got[1])
    return "6 rows x 5376, both outputs bitwise equal"


def test_livejoin_tail3_matches_upstream():
    """The live kernel with the first fold written out returns the whole-row tensors."""
    _STATE["model"] = "rep+half"
    try:
        joined = load(HERE / "indexed_modulation_livejoin_tail3.py", "indexed_modulation_livejoin_tail3")
        args = inputs(6, 5376)
        whole = run_upstream(args)
        got = joined._indexed_gate_rms_norm_scale_shift_impl(*args, EPS)
    finally:
        _STATE["model"] = "tree"
    assert torch.equal(whole[0], got[0])
    assert torch.equal(whole[1], got[1])
    return "6 rows x 5376, both outputs bitwise equal"


def test_tile2d_block_sums_are_not_the_device_association():
    """Adding block sums by halves is not how the device folds the blocks, so tile2d differs."""
    _STATE["model"] = "rep+half"
    try:
        tile2d = load(HERE / "indexed_modulation_tile2d.py", "indexed_modulation_tile2d")
        args = inputs(64, 5376)
        whole = run_upstream(args)
        got = tile2d._indexed_gate_rms_norm_scale_shift_impl(*args, EPS)
    finally:
        _STATE["model"] = "tree"
    assert torch.equal(whole[0], got[0])
    differing = int((whole[1] != got[1]).sum())
    assert differing > 0
    return f"{differing} of {whole[1].numel()} modulated elements differ"


def test_left_association_is_not_bit_exact():
    """(A + B) + C is not the padded tree, so the order of the segment sums matters."""
    args = inputs(256, 5376)
    updated = updated_residual(args)
    a, b, c = segment_trees(updated * updated, 5376)
    right = modulate(args, updated, a + (b + c))
    left = modulate(args, updated, (a + b) + c)
    differing = int((right != left).sum())
    assert differing > 0
    return f"{differing} of {right.numel()} modulated elements differ"


def test_sequential_model_differs():
    """With a sequential accumulation across repeats the two kernels are not bit-exact."""
    args = inputs(64, 5376)
    _STATE["model"] = "seq"
    try:
        whole = run_upstream(args)
        parts = segmented._indexed_gate_rms_norm_scale_shift_impl(*args, EPS)
    finally:
        _STATE["model"] = "tree"
    assert torch.equal(whole[0], parts[0])
    differing = int((whole[1] != parts[1]).sum())
    assert differing > 0
    return f"{differing} of {whole[1].numel()} modulated elements differ"


TESTS = (
    test_segments_of,
    test_reduction_identity,
    test_shim_runs_upstream_like_reference,
    test_segmented_matches_upstream,
    test_live_matches_upstream,
    test_livejoin_matches_upstream,
    test_livejoin2048_matches_upstream,
    test_livejoin4096_matches_upstream,
    test_integrated_exact_live_matches_upstream,
    test_integrated_branch_exact_live_matches_upstream,
    test_livejoin_tail_matches_upstream,
    test_livejoin_tail3_matches_upstream,
    test_tile2d_block_sums_are_not_the_device_association,
    test_left_association_is_not_bit_exact,
    test_sequential_model_differs,
)


def _md5(path: pathlib.Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def main() -> int:
    tiled_file = HERE / "indexed_modulation_exact_live.py"
    print(f"# whole-row reference: {UPSTREAM} md5 {_md5(UPSTREAM)}")
    print(f"# tiled kernel file: {tiled_file} md5 {_md5(tiled_file)}")
    print(f"# started (UTC): {datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}")
    install_shim()
    global upstream, segmented
    upstream = load(UPSTREAM, "indexed_modulation_upstream")
    segmented = load(SEGMENTED, "indexed_modulation_segmented")
    failed = 0
    for test in TESTS:
        try:
            detail = test()
            print(f"PASS {test.__name__}: {detail}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {test.__name__}: {exc}")
    print(f"{len(TESTS) - failed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
