# SPDX-License-Identifier: Apache-2.0
"""Time the gated-residual RMSNorm + affine op of indexed_modulation.py from several module files on one NPU die.

usage: bench_kernel_ab_safe.py <out json> <npu index> <label>=<indexed_modulation.py> [...]

Same as bench_kernel_ab.py, but a variant whose kernel fails to compile is reported as failed and skipped.
"""

import importlib.util
import json
import statistics
import sys
import time

import torch
import torch_npu

OUT, DIE, *SPECS = sys.argv[1:]
EPS = 1e-5
SHAPES = ((15120, 5376), (6144, 5376), (24576, 5376))
ROUNDS, CALLS = 7, 50


def load(path):
    spec = importlib.util.spec_from_file_location("ab_mod_%d" % len(MODULES), path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


MODULES = []
for spec in SPECS:
    label, path = spec.split("=", 1)
    module = load(path)
    if label.endswith(":fast"):
        module.set_npu_modulation_kernel("fast")
        label = label[: -len(":fast")] + "-fast"
    MODULES.append((label, module))

dev = torch.device("npu:%s" % DIE)
torch.npu.set_device(dev)
torch.manual_seed(0)
report = {"torch": torch.__version__, "device": torch.npu.get_device_name(dev)}


def eager(residual, gate, branch, weight, shift, scale, indices):
    gate, shift, scale = (t.index_select(0, indices).float() for t in (gate, shift, scale))
    residual_out = (residual.float() + gate * branch.float()).to(torch.bfloat16)
    normalized = residual_out.float()
    variance = normalized.pow(2).mean(-1, keepdim=True)
    normalized = normalized * torch.rsqrt(variance + EPS) * weight.float()
    return residual_out, (normalized * (1.0 + scale) + shift).to(torch.bfloat16)


def run(module, residual, gate, branch, weight, shift, scale, indices):
    return module._indexed_gate_rms_norm_scale_shift_impl(residual, gate, branch, weight, shift, scale, indices, EPS)


def milliseconds(fn):
    for _ in range(5):
        fn()
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(CALLS):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - start) / CALLS * 1e3


for rows, hidden in SHAPES:
    dt = torch.bfloat16
    residual = torch.randn(rows, hidden, dtype=dt, device=dev)
    branch = torch.randn(rows, hidden, dtype=dt, device=dev)
    gate = torch.randn(6, hidden, dtype=dt, device=dev)
    shift = torch.randn(6, hidden, dtype=dt, device=dev)
    scale = torch.randn(6, hidden, dtype=dt, device=dev)
    weight = torch.randn(hidden, dtype=dt, device=dev)
    indices = torch.randint(0, 6, (rows,), dtype=torch.long, device=dev)
    args = (residual, gate, branch, weight, shift, scale, indices)
    ref_residual, ref_modulated = eager(*args)
    outputs, times, failed = {}, {label: [] for label, _ in MODULES}, {}
    for label, module in MODULES:
        try:
            outputs[label] = run(module, *args)
        except Exception as exc:  # noqa: BLE001
            failed[label] = str(exc).replace("\n", " ")[:300]
            print("  %-18s FAILED: %s" % (label, failed[label][:160]), flush=True)
    for _ in range(ROUNDS):
        for label, module in MODULES:
            if label in failed:
                continue
            times[label].append(milliseconds(lambda module=module: run(module, *args)))
    first = MODULES[0][0]
    entry = {"rows": rows, "hidden": hidden, "variants": {}}
    print("[%d, %d]" % (rows, hidden), flush=True)
    for label, _ in MODULES:
        if label in failed:
            entry["variants"][label] = {"failed": failed[label]}
            continue
        residual_out, modulated = outputs[label]
        deltas = []
        for mine, reference in ((residual_out, ref_residual), (modulated, ref_modulated)):
            different = mine != reference
            deltas.append([int(different.sum()), float((mine.float() - reference.float()).abs().max())])
        entry["variants"][label] = {
            "ms_min": min(times[label]),
            "ms_median": statistics.median(times[label]),
            "ms_max": max(times[label]),
            "equal_first": [bool(torch.equal(residual_out, outputs[first][0])), bool(torch.equal(modulated, outputs[first][1]))],
            "vs_eager_count_and_max": deltas,
        }
        v = entry["variants"][label]
        print(
            "  %-18s %7.3f ms (min), %7.3f ms (median) | equals %s: %s | differs from eager: %s"
            % (label, v["ms_min"], v["ms_median"], first, v["equal_first"], v["vs_eager_count_and_max"]),
            flush=True,
        )
    report["%dx%d" % (rows, hidden)] = entry
    del residual, branch, ref_residual, ref_modulated, outputs
    torch.npu.empty_cache()

json.dump(report, open(OUT, "w"), indent=1)
print("saved", OUT, flush=True)
