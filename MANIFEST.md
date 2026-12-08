# Artifacts of the tiled NPU modulation kernel pull request

## Revisions

| | commit | vllm_omni/diffusion/layers/indexed_modulation.py |
| --- | --- | --- |
| base | e94eab7ab9ed7ad0734f74c8d0305d8d6433df02 (main) | md5 46bbded5daecbd1568282eb5dbbd9519 |
| head | e41f242178d5225957f0a33213dbb9419e84e812 | md5 2053fcc4bf53c058e341bd89bc94404e |

The kernel file did not change after the measurements: the commits after 5e791042a touched one
sentence of the user guide and the commit message only.

The two servers ran the same vllm_omni package (exported from the base commit) and differed only
in that one file. The pull request's other three files (test, user guide, Buildkite entry) do not
affect serving.

Deployed copies on the measurement host (e2e/deployed_md5.txt):

- pr_mod/before/vllm_omni/diffusion/layers/indexed_modulation.py: 46bbded5daecbd1568282eb5dbbd9519
- pr_mod/after/vllm_omni/diffusion/layers/indexed_modulation.py: 2053fcc4bf53c058e341bd89bc94404e
- pr_mod/pytest_tree/vllm_omni/diffusion/layers/indexed_modulation.py: 2053fcc4bf53c058e341bd89bc94404e
- pr_mod/pytest_tree/tests/diffusion/layers/test_indexed_modulation_npu.py: d50a2d0ba2a7bb8a2d00607750cc4bc2
- pr_kernel_ab/pr/pr_default_stages.py (the default-num_stages comparison variant)

Tree differences (e2e/tree_diff_before_after.txt, e2e/tree_diff_before_pytest.txt): in both
comparisons the only differing file is indexed_modulation.py.

## Environment

Recorded by kernel/env_probe.txt inside the environment of the run:

- python 3.12.13 (/home/linchaoying6/omni-npu/venv/bin/python)
- torch 2.10.0+cpu, torch_npu 2.10.0.post6, triton 3.6.0, vllm 0.34.0, from the venv or the shared
  source tree
- CANN 9.1.0 (the collect_env warnings in the logs reference cann-9.1.0)
- Host xy_hc4, 4 Ascend 910C dies, tensor parallel size 4,
  `--num-gpus 4 --usp 1 --text-encoder-tp-size 4`
- Model: /home/ea-techdata-yyjs-arvr-offline-1/aialgo/models_hub/MiniMax/MiniMax-H3-Image
- Serve command: e2e/start_xy4_prmod.sh (with `PR_TREE=before` or `PR_TREE=after`)

The serve logs also carry warnings that reference a torch_npu under /usr/local/python3.11.15. Both
sides ran in the same environment, so the comparison is unaffected.

## Workload

- 136 edit cases in h3_cases_full.json; every 5th case runs (28 cases), after 3 uncounted warm-up
  requests that are the first three cases.
- Per-case prompt, width, height and seed: inputs/cases.json. Conditioning images:
  inputs/<caseId>/.
- Request: POST /v1/images/edits with `response_format=b64_json`, `output_format=png`,
  `generator_device=cpu`, `seed` from the case.
- Run window (server local time, 2026-12-08): base ready 16:03:27, main run 16:04:12-16:11:39;
  head ready 16:26:46, main run 16:27:31-16:34:48.

## Results

| side | requests ok | mean | P50 | P100 | min |
| --- | --- | --- | --- | --- | --- |
| base | 28/28 | 15.888 s | 15.657 s | 21.685 s | 12.726 s |
| head | 28/28 | 15.556 s | 15.230 s | 21.373 s | 12.256 s |

- Peak HBM per die, sampled every 2 s (e2e/<side>/hbm_samples.txt, summary in hbm_summary.txt):
  base 24.6 / 24.9 / 25.1 / 24.9 GB, head 24.6 / 24.4 / 25.1 / 24.3 GB of 64 GB.
- Output images: 28 of 28 pixel-identical between the two sides. e2e/image_md5.txt lists the md5 of
  both sides for every case (28 pairs, 28 identical); e2e/image_diff.txt is the harness summary.
  Six pairs are attached as files; the other 22 pairs per side stay on the host in
  results/pr_mod_e2e/<side>/main/.
- Operator level on one die: kernel/results_session17.json and bench_session17.log.
- The committed test module under pytest: kernel/pytest_test_module.log (9 passed).

## Base-side launch attempts

The first three launch attempts of the base side failed (e2e/crash_logs/, attempts at 15:30:35,
15:38:36 and 15:46:37). The cause was in the run script, not in the tree: the first version
prepended another pull request's stage instrumentation to PYTHONPATH, and that instrumentation
hooks a pipeline method that does not exist in this tree. The instrumentation was removed and the
measured base run started at 15:48:55 and became ready at 16:03:27. The head side started on its
first attempt.

## Files

- e2e/before, e2e/after: records.jsonl (per-case latency and sizes), hbm_samples.txt,
  hbm_summary.txt, kill_dry_run.txt (the explicit pids that were signalled), serve.log, and six
  output images each: 2_1_06e90610, 2_2_06e90610, 7_1_0888c026, 8_1_01b52342, 13_1_09c30085,
  18_2_0a9f1b0d.
- e2e/: latency_summary.json, image_diff.txt, image_md5.txt, hbm_summary_both.txt, cases.txt,
  stage_table.log, tree_diff_before_after.txt, tree_diff_before_pytest.txt, deployed_md5.txt, the
  per-case logs, the driver and supervisor logs, crash_logs/, the four scripts that produced the
  run (start_xy4_prmod.sh, supervise_xy4_prmod.sh, run_pr_mod_e2e.sh, post_pr_mod_e2e.sh), and the
  harness they call (run_h3_cases.py, image_diff.py, hbm_summary.py, kill_serve.py,
  e2e_stage_table.py).
- inputs/: cases.json and the conditioning images of the six copied cases.
- kernel/: results_session17.json and bench_session17.log (operator A/B of the committed file),
  pytest_test_module.log (the committed test module under the CI command), mirror_session17.log (an
  earlier hand-written mirror of the same assertions), cpu_shim.log, env_probe.txt,
  pr_default_stages.py, and the scripts bench_kernel_ab_safe2.py, npu_pr_test_mirror.py,
  run_session17.sh, run_pr_mod_pytest.sh, run_pr_mod_env_probe.sh.
  The CPU shim itself is ../test_segmented_cpu.py relative to this manifest, run with the committed
  kernel file substituted for indexed_modulation_exact_live.py.

## Not collected or not run

- Per-stage attribution of the end-to-end latency. The stage instrumentation on the host hooks
  pipeline methods that exist only in another pull request's tree, so it was left out of this run.
- 22 of the 28 output image pairs per side stay on the host; their md5 pairs are in
  e2e/image_md5.txt.
- The repository test suite and the NPU Buildkite pipeline were not run.
- One end-to-end run per side, not interleaved and not repeated.
