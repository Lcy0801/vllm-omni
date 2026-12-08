# Artifacts of vllm-project/vllm-omni#11787

Paired output images and raw timing records of the pull request "[Model][MiniMax-H3] Shorten the H3-Image encoder stage on Ascend NPU and CUDA" (vllm-project/vllm-omni#11787), produced on its head `c440b1a98c2f57d4bfc806bd60571726bd2bafa4`. The images are JPEG thumbnails; the numbers are the unedited records of the runs. The reference images and outputs of the Ascend cases are published here with the permission of their owner; the prompts of those cases are not included.

## `ascend/` — Ascend 910C x4, TP 4, serving

Default configuration (VAE graphs on), `pin_memory` false, AdaLN offload off, DiT and VAE resident, text encoder stream-offloaded. Three warm-up requests, then 28 edit requests with three reference images each (output sizes from 1504x2752 to 1760x2400), one at a time, in three configurations of the same server.

- `inputs/<caseId>/img*.jpg`: the reference images of each request.
- `pairs/<caseId>.jpg`: the output of `conv3d` (released path) on the left and of the default (`conv2d_batched`) on the right. All 28 pairs are pixel-identical.
- `pairs.csv`: seed, size, the two client latencies and the mean pixel difference of each pair.
- `raw/records_conv3d.jsonl`, `raw/records_default.jsonl`, `raw/records_default_overlap_off.jsonl`: one line per request.
- `raw/stages.log`, `raw/stage_table.md`: per-stage timings of one rank and their mean / P50 / P100.
- `raw/image_identity.txt`, `raw/hbm_summary.txt`, `raw/package_tree.txt`.
- `raw/vae_checks_npu.txt`, `raw/vae_batch_sweep_npu.txt`: the VAE alone with the released weights.

## `h200/` — NVIDIA H200 141 GB x1, serving, whole model resident

Started with `minimax_h3_image_vae_encoder=conv2d_batched`. One warm-up request, then each configuration once for each of four seeds (three reference images, output 1760x2368).

- `inputs/`: the three reference images. The prompt is in `prompt.txt`.
- `pairs/seed<N>_conv3d_vs_<configuration>.jpg`: `conv3d` with the overlap on the left and the configuration on the right.
- `pairs.csv`.
- `raw/records.json`, `raw/stage_table.md`, `raw/image_identity.txt`, `raw/gpu_memory_samples.txt`, `raw/driver.log`.
- `raw/discarded_start/`: the records of the engine start that was not used, see the note below.
- `raw/vae_checks.txt`, `raw/vae_batch_sweep.txt`, `raw/pytest_related.txt`.

The drivers that produced these records are in `drivers/` and in the pull request description.

One H200 engine start, launched right after the unit tests on the same GPU, produced visibly different images from the other starts for every configuration, including `conv3d`: the largest mean pixel difference against the published run is 33.5 of 255 for `conv3d` and 35.5 of 255 for the default mode. Its stage times agree with the published run within 0.03 s. The cause was not established; three control starts (the previous commit's code, the new pipeline file with the old VAE file, and a repeat of this code) reproduced the earlier images. Its records are kept in `h200/raw/discarded_start/`. The published H200 records are from a separate start whose images match the earlier runs for all 20 records.

The records were produced on the code of this head before the formatter removed one blank line from `pipeline_minimax_h3_image.py`. The package tree hash in the records (`11e36df757389b2ceb7400285e9e7d1a`) is that of the tree with the blank line; the bytecode of the two files is identical.
