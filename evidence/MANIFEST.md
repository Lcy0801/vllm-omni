# Evidence for the fused-QKV LoRA TP fix

## What this bundle shows

A runtime PEFT LoRA on a TP>1 diffusion model failed at adapter binding before the fix and works after it.

## Environment

- Hardware: four Ascend 910C dies (two cards), `ASCEND_RT_VISIBLE_DEVICES=0,1,4,5`
- CANN 9.1.0, torch 2.10.0, torch_npu 2.10.0.post6, vllm 0.34.0 (Ascend build), Python 3.12.13
- vLLM-Omni: integrated branch `e149fa958` plus the manager change of this pull request
- Model: MiniMax-H3-Image; DiT TP4 resident, text encoder TP4 with DLO (`weight_transfer=rank-local`, `pin_memory=false`), VAE tile parallel
- Adapters: `peft-step-11000` (r=64) and `peft-step-13000` (r=128), PEFT directories

## Commands

```bash
# end-to-end verification; the driver, the probe and the launcher are in scripts/
bash scripts/run_op_verify_lora_tpfix.sh

# regression test against a tree with and without the change
PYTHONPATH=<tree> python -m pytest tests/diffusion/lora/test_lora_manager_tp.py -q
```

## Cases

Same prompt, same three reference images, seed 42, 1536x2048, 6 steps.

| Case | Result | md5 of the output PNG | File |
| --- | --- | --- | --- |
| no LoRA | image | `17973bf281f05b7f161932be76831118` | `images/no_lora.png` |
| `peft-step-11000` | image | `12079dcfe01cf3adeca8b3c0f3381f41` | `images/lora_peft_step_11000.png` |
| `peft-step-13000` | image | `9a729eee5dc5d88532ae2d65f02840fb` | `images/lora_peft_step_13000.png` |
| both composed | image | `be1bd742eb94690689137f38724e105d` | `images/lora_stack.png` |

Before the fix the three LoRA cases failed with
`LoRA adapter N binding is incomplete for transformer.token_refiner.blocks.0.attn.qkv_proj: lora_b.shape[0]=21504 != sum(output_slices)=5376`
(see `logs/pre_fix_verify.log`).

Conditioning inputs: `inputs/ref_1.png`, `inputs/ref_2.png`, `inputs/ref_3.png` — 1024x1024 solid-colour references created by the driver, md5 `fac892574cee2b8b887f169c0a1a301e`, `a32fdd6dd5446ae28c059056226e7dc6`, `82354d6ea4b7ec0462030760c5173179`.

## Quality check

- Every output decodes as a 1536x2048 RGB PNG, the requested size.
- The four outputs are pairwise different, so the adapters change the result; the checksums are identical across three runs of the fixed tree.
- This is not a quality benchmark: the references are synthetic solid colours and no reference-alignment metric is computed.

## Per-rank slice probe

`scripts/sitecustomize.py` wraps `set_lora` read-only and compares, after each call, the rows or columns a rank stored against the expected slice of the global adapter tensors (fused QKV, merged column, row parallel, plain column, replicated). On the post-fix run: 2400 checks and 242 element-wise comparisons per rank, 0 mismatches, 0 probe errors (`logs/post_fix_verify.log`).

## Regression test

`logs/pytest_patched_and_unpatched.log`: 9 passed with the change; 5 failed and 4 passed against the previous manager (integrated branch `e149fa958`).

`logs/pytest_main_base_vs_patched.log`: with the final test file on `main` `945e8d0bd`: 5 failed and 4 passed against the unpatched manager, 9 passed with the change.

`logs/pytest_repo_config_base_vs_patched.log`: the same test file inside a full `git archive HEAD` checkout (pytest 9.1.0, the repo's `pyproject.toml` and `tests/conftest.py`): 9 passed in 1.83s with the head manager; 5 failed and 4 passed in 0.94s with the main manager. The head run reports no `PytestUnknownMarkWarning`, so `--strict-markers` accepts the `core_model` and `cpu` marks.

## Not covered

- The full test suite and GPU/NPU CI.
- Head counts not divisible by TP; `v_head_size != head_size` is now rejected with a clear error and pinned by a test, but no model in the repository reaches it.
- The end-to-end run used the integrated branch's tree plus this change, not `main` plus this change.
