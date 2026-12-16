"""验证用插桩（不属于算子或 vLLM-Omni），两项只读检查：

1. [VAE-TILE-CHECK] 记录 H3-Image VAE 的 tile 分发（rank、tile 数、是否带进程组、组大小）。
2. [TP-LORA-CHECK] 每次 LoRA 层 set_lora 后，核对本 rank 实际存入的行/列是否等于全局
   适配器张量按 TP 规则应取的那一段：
   - 合并列并行（fused QKV / gate_up）：每段取 shard_size*shard_id 起的 shard_size 行；
   - 行并行：lora_A 按输入列取本 rank 的一段，lora_B 不切；
   - 普通列并行：lora_B 按输出行取本 rank 的一段；
   - 复制层或 tp_size=1：不切。
   缓冲区按"不小于适配器 rank 的最近合法 rank"分配，所以只比较拷贝区域，并检查填充区为零。
   形状对所有层都检查；数值全量比对每 10 层做一次（避免大量设备到主机拷贝）。
任何异常都吞掉并打印，绝不影响推理。
"""
import os

_TP_STATS = {"calls": 0, "checked": 0, "full": 0, "mismatch": 0, "printed": 0}


def _install_vae_tile_check() -> None:
    try:
        from vllm_omni.diffusion.models.minimax_h3 import image_vae
    except Exception:
        return
    original = getattr(image_vae, "_run_tiles", None)
    if original is None or getattr(original, "_op_verify_wrapped", False):
        return

    def _run_tiles(tiles, fn, group):
        try:
            import torch.distributed as dist

            world = rank = 0
            if group is not None and dist.is_initialized():
                world = dist.get_world_size(group)
                rank = dist.get_rank(group)
            print(
                f"[VAE-TILE-CHECK] pid={os.getpid()} rank={rank} tiles={len(tiles)} "
                f"group={'yes' if group is not None else 'no'} world={world}",
                flush=True,
            )
        except Exception as exc:
            print(f"[VAE-TILE-CHECK] log failed: {exc}", flush=True)
        return original(tiles, fn, group)

    _run_tiles._op_verify_wrapped = True
    image_vae._run_tiles = _run_tiles


def _compare(expected, stored, full):
    """返回 (shape_ok, value_ok)；value_ok 在不做全量比对时为 None。"""
    import torch

    if expected is None or stored is None:
        return (expected is None and stored is None), None
    rows, cols = expected.shape[0], expected.shape[1]
    if stored.shape[0] < rows or stored.shape[1] < cols:
        return False, None
    region = stored[:rows, :cols]
    if not full:
        return True, None
    left = expected.detach().to(device="cpu", dtype=torch.float32)
    right = region.detach().to(device="cpu", dtype=torch.float32)
    value_ok = bool(torch.equal(left, right))
    if value_ok and stored.shape[1] > cols:
        pad = stored[:rows, cols:].detach().to(device="cpu")
        value_ok = bool(torch.all(pad == 0))
    return True, value_ok


def _stored(layer, which, slice_index, index):
    buffers = layer.lora_a_stacked if which == "a" else layer.lora_b_stacked
    return buffers[slice_index][index, 0]


def _check_layer(layer, index, lora_a, lora_b, full):
    import torch

    tp_size = int(getattr(layer, "tp_size", 1))
    base = getattr(layer, "base_layer", None)
    base_name = type(base).__name__ if base is not None else "?"
    tp_rank = int(getattr(layer, "tp_rank", 0))
    results = []

    ids = getattr(layer, "output_ids", None)
    sizes = getattr(layer, "output_slices", None)
    if isinstance(lora_b, list) and ids is not None and sizes is not None:
        for i, (shard_id, shard_size) in enumerate(zip(ids, sizes)):
            b_i = lora_b[i] if i < len(lora_b) else None
            if b_i is not None:
                expected_b = b_i[shard_size * shard_id : shard_size * (shard_id + 1), :]
                results.append(("b", i, tuple(b_i.shape), tuple(_stored(layer, "b", i, index).shape), _compare(expected_b, _stored(layer, "b", i, index), full)))
            a_i = lora_a[i] if isinstance(lora_a, list) and i < len(lora_a) else None
            if a_i is not None:
                results.append(("a", i, tuple(a_i.shape), tuple(_stored(layer, "a", i, index).shape), _compare(a_i, _stored(layer, "a", i, index), full)))
    elif isinstance(lora_b, torch.Tensor) and isinstance(lora_a, torch.Tensor):
        if "Replicated" in base_name or tp_size <= 1:
            results.append(("b", 0, tuple(lora_b.shape), tuple(_stored(layer, "b", 0, index).shape), _compare(lora_b, _stored(layer, "b", 0, index), full)))
            results.append(("a", 0, tuple(lora_a.shape), tuple(_stored(layer, "a", 0, index).shape), _compare(lora_a, _stored(layer, "a", 0, index), full)))
        elif "RowParallel" in base_name:
            in_size = int(getattr(base, "input_size_per_partition", 0))
            expected_a = lora_a[:, tp_rank * in_size : (tp_rank + 1) * in_size]
            results.append(("a", 0, tuple(lora_a.shape), tuple(_stored(layer, "a", 0, index).shape), _compare(expected_a, _stored(layer, "a", 0, index), full)))
            results.append(("b", 0, tuple(lora_b.shape), tuple(_stored(layer, "b", 0, index).shape), _compare(lora_b, _stored(layer, "b", 0, index), full)))
        elif "QKV" in base_name:
            results.append(("skip-qkv-single", 0, tuple(lora_b.shape), None, (True, None)))
        else:
            out_size = int(getattr(base, "output_size_per_partition", 0))
            expected_b = lora_b[tp_rank * out_size : (tp_rank + 1) * out_size, :]
            results.append(("b", 0, tuple(lora_b.shape), tuple(_stored(layer, "b", 0, index).shape), _compare(expected_b, _stored(layer, "b", 0, index), full)))
            results.append(("a", 0, tuple(lora_a.shape), tuple(_stored(layer, "a", 0, index).shape), _compare(lora_a, _stored(layer, "a", 0, index), full)))
    return base_name, tp_rank, tp_size, results


def _install_tp_lora_check() -> None:
    try:
        from vllm_omni.lora.layers.base_linear import OmniBaseLinearLayerWithLoRA
    except Exception:
        return
    cls = OmniBaseLinearLayerWithLoRA
    if getattr(cls, "_op_verify_wrapped", False):
        return
    original = cls.set_lora

    def set_lora(self, index, lora_a, lora_b):
        original(self, index, lora_a, lora_b)
        try:
            _TP_STATS["calls"] += 1
            full = _TP_STATS["calls"] % 10 == 0 or _TP_STATS["full"] < 6
            outcome = _check_layer(self, index, lora_a, lora_b, full)
            if outcome is None:
                return
            base_name, tp_rank, tp_size, results = outcome
            for kind, i, global_shape, stored_shape, (shape_ok, value_ok) in results:
                _TP_STATS["checked"] += 1
                if value_ok is not None:
                    _TP_STATS["full"] += 1
                ok = shape_ok and (value_ok is not False)
                if not ok:
                    _TP_STATS["mismatch"] += 1
                if _TP_STATS["printed"] < 8 or not ok:
                    _TP_STATS["printed"] += 1
                    print(
                        f"[TP-LORA-CHECK] pid={os.getpid()} rank={tp_rank}/{tp_size} base={base_name} "
                        f"{kind}[{i}] global={global_shape} stored={stored_shape} "
                        f"shape_ok={shape_ok} value_ok={value_ok}",
                        flush=True,
                    )
            if _TP_STATS["checked"] % 200 == 0:
                print(
                    f"[TP-LORA-CHECK] pid={os.getpid()} rank={tp_rank} checked={_TP_STATS['checked']} "
                    f"full={_TP_STATS['full']} mismatch={_TP_STATS['mismatch']}",
                    flush=True,
                )
        except Exception as exc:
            print(f"[TP-LORA-CHECK] check failed: {exc}", flush=True)

    cls.set_lora = set_lora
    cls._op_verify_wrapped = True


_install_vae_tile_check()
_install_tp_lora_check()
