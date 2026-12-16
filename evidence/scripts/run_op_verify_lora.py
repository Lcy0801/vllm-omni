"""真机验证（LoRA）：在 2 卡 4 die 的并行配置下，测试两个 MiniMax LoRA 的推理。

同一提示词、同一组参考图、同一 seed 下依次跑：无 LoRA、peft-step-11000、peft-step-13000、
两者叠加；记录每张输出图的 md5，用于确认 LoRA 确实改变了输出。
"""
import hashlib
import json
import os
import sys
import time


LORA_DIR = "/home/ea-techdata-yyjs-arvr-offline-1/aialgo/models_hub/MiniMax/lora"


def _md5(path):
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    repo = "/home/linchaoying6/omni-npu/op_verify/LyncraRayOperatorLibrary"
    if repo not in sys.path:
        sys.path.insert(0, repo)

    import torch
    import vllm_omni
    from PIL import Image

    from common.ImageGenerate_VLLM_20260610_v1.ImageGenerate_VLLM_20260610_v1 import (
        ImageGenerate_VLLM_20260610_v1,
    )

    print("[verify] vllm_omni tree:", os.path.dirname(os.path.dirname(vllm_omni.__file__)), flush=True)
    print("[verify] ASCEND_RT_VISIBLE_DEVICES:", os.environ.get("ASCEND_RT_VISIBLE_DEVICES"), flush=True)
    print("[verify] visible npu devices:", torch.npu.device_count() if hasattr(torch, "npu") else "n/a", flush=True)

    config = {
        "model_path": "/home/ea-techdata-yyjs-arvr-offline-1/aialgo/models_hub/MiniMax/MiniMax-H3-Image",
        "model_type": "edit",
        "parameters": {
            "parallel": {
                "num_gpus": 4,
                "dit_tensor_parallel_size": 4,
                "text_encoder_tp_size": 4,
                "text_encoder_dlo": True,
                "text_encoder_pin_memory": False,
                "vae_patch_parallel_size": 4,
            },
            "loras": [
                {"path": f"{LORA_DIR}/peft-step-11000", "name": "peft-step-11000", "scale": 1},
                {"path": f"{LORA_DIR}/peft-step-13000", "name": "peft-step-13000", "scale": 1},
            ],
            "sampling_params": {
                "width": 1536,
                "height": 2048,
                "num_inference_steps": 6,
                "num_outputs_per_prompt": 1,
                "guidance_scale": 1.0,
                "seed": 42,
                "generator_device": "cpu",
            },
            "warmup_params": {
                "enabled": True,
                "mode": "edit",
                "reference_count": 3,
                "prompt": "warmup three-reference edit",
            },
        },
        "res_format": 2,
    }

    started = time.time()
    operator = ImageGenerate_VLLM_20260610_v1(**config)
    print("[verify] operator ready in %.1fs" % (time.time() - started), flush=True)
    print("[verify] parallel_config:", json.dumps(operator.parallel_config, ensure_ascii=False), flush=True)
    print(
        "[verify] loras=%s default_lora=%s stack_supported=%s route=%s"
        % (
            [item["name"] for item in operator.lora_params],
            operator.default_lora_name,
            operator._lora_stack_supported,
            operator._lora_route,
        ),
        flush=True,
    )

    references = [
        Image.new("RGB", (1024, 1024), color)
        for color in ((120, 130, 140), (200, 180, 160), (60, 90, 120))
    ]
    prompt = (
        "The woman in <Picture 1> is <Subject 1>. "
        "Put the jacket of <Picture 2> and the bag of <Picture 3> on her."
    )
    cases = [
        ("no-lora", {"lora_name": None}),
        ("lora-11000", {"lora_name": "peft-step-11000"}),
        ("lora-13000", {"lora_name": "peft-step-13000"}),
        ("lora-stack", {"lora_names": ["peft-step-11000", "peft-step-13000"], "lora_scales": [1.0, 1.0]}),
    ]
    for label, override in cases:
        batch = {
            "prompt": [prompt],
            "image_path": [references],
            "sampling_params": [override],
            "mode": ["edit"],
        }
        request_started = time.time()
        out = operator(batch)
        for item in out["ImageGenerate_VLLM_20260610_v1"]:
            payload = json.loads(item) if isinstance(item, str) else item
            result = payload.get("result", {})
            images = result.get("images") or []
            md5 = _md5(images[0]) if images and os.path.isfile(images[0]) else None
            print(
                "[verify] case=%s res_status=%s wall=%.2fs infer=%s size=%sx%s md5=%s err=%s"
                % (
                    label,
                    payload.get("res_status"),
                    time.time() - request_started,
                    result.get("infer_cost"),
                    result.get("width"),
                    result.get("height"),
                    md5,
                    payload.get("err_msg"),
                ),
                flush=True,
            )
    operator.close()
    print("[verify] DONE", flush=True)


if __name__ == "__main__":
    main()
