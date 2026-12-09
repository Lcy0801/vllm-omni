# Artifacts of the tiled NPU modulation kernel pull request

## Revisions

| | commit | vllm_omni/diffusion/layers/indexed_modulation.py |
| --- | --- | --- |
| base | e94eab7ab9ed7ad0734f74c8d0305d8d6433df02 (main) | md5 46bbded5daecbd1568282eb5dbbd9519 |
| head | 7bf41a4ea51fc88c981cd5d053e7470fb2b60b24 | md5 4ef6fdeba5ff77f394171b000ecd34d3 |

The two end-to-end servers ran the same vllm_omni package (exported from the base commit) and
differed only in that one file. The pull request's other files (tests, user guide, Buildkite
entry) do not affect serving.

The test modules changed after the end-to-end run: two assertions became skips, a CPU test module
for the part gate was added, and that module's device argument was corrected so it collects
without torch_npu. The kernel file did not change, so the operator-level A/B and the end-to-end
A/B remain bound to this head; the pytest logs in kernel/ are from the current modules.
e2e/tree_and_md5.txt therefore lists the test modules as they were during the end-to-end run,
while kernel/gated_deployed_md5.txt lists the files as of the latest pytest run.

## Environment

- Host xy_hc4, 4 Ascend 910C dies, `--num-gpus 4 --tensor-parallel-size 4 --usp 1 --text-encoder-tp-size 4`
- CANN 9.1.0, torch-npu 2.10.0.post6, triton-ascend 3.6.0.post2, vLLM 0.34.0, Python 3.12.13
- Model: /home/ea-techdata-yyjs-arvr-offline-1/aialgo/models_hub/MiniMax/MiniMax-H3-Image
- Serve command: e2e/start_xy4_prmod_gated.sh (with `PR_TREE=before` or `PR_TREE=after`)
- The run used tensor parallel size 4 with usp 1 and resident AdaLN weights; the user guide
  documents tensor parallel size 1 with usp 4 for this model. Both sides used the same
  configuration, so the comparison isolates the kernel.
- The serving process's environment is in e2e/serve_env.txt. It records no determinism or graph
  switch: those are passed on the command line above.

## Workload

- 136 edit cases in h3_cases_full.json; every 5th case runs (28 cases), after 3 uncounted warm-up
  requests that are the first three cases of the full list, not of the measured set.
- Per-case prompt, width, height and seed: inputs/cases.json. Conditioning images:
  inputs/<caseId>/.
- Request: POST /v1/images/edits with `response_format=b64_json`, `output_format=png`,
  `generator_device=cpu`, `seed` from the case.
- Run window (server local time, 2026-12-09): base ready 00:58:45, main run 00:59:31-01:06:57;
  head ready 01:20:39, main run 01:21:24-01:28:41. Both sides started on their first attempt.

## Results

| side | requests ok | mean | P50 | P100 | min |
| --- | --- | --- | --- | --- | --- |
| base | 28/28 | 15.839 s | 15.477 s | 21.728 s | 12.544 s |
| head | 28/28 | 15.520 s | 15.248 s | 21.388 s | 12.329 s |

- Peak HBM per die, sampled every 2 s (e2e/<side>/hbm_samples.txt, summary in hbm_summary.txt):
  base 24.6 / 24.3 / 24.6 / 24.3 GB, head 24.7 / 24.9 / 24.7 / 24.4 GB of 64 GB.
- Output images: 28 of 28 pixel-identical between the two sides; mean absolute pixel difference
  0.000 on the 0-255 scale (e2e/image_diff.txt, per-case md5 in e2e/image_md5.txt).

## Files

- e2e/: the end-to-end A/B of this head: latency_summary.json, image_diff.txt, image_md5.txt,
  hbm_summary_both.txt, cases.txt, tree_and_md5.txt, serve_env.txt, the per-case logs, the driver
  and supervisor logs, the four scripts that produced the run, and before/ and after/ with
  records.jsonl, hbm_samples.txt, hbm_summary.txt, kill_dry_run.txt (the explicit pids that were
  signalled), serve.log and the output images. The evidence branch carries all 28 images per side;
  the workspace copy of this packet carries six per side, 2_1_06e90610, 2_2_06e90610,
  7_1_0888c026, 8_1_01b52342, 13_1_09c30085 and 18_2_0a9f1b0d.
- e2e_first_head/: the same A/B of the first head e41f2421 (kernel md5 2053fcc4…), superseded by
  e2e/. It is kept because the pull request's first review referred to it.
- inputs/: cases.json, which carries all 28 case records. The evidence branch carries the
  conditioning images of all 28 cases; the workspace copy carries those of the six above.
- kernel/: the operator-level A/B of this head (results_session20.json, bench_session20.log) and of
  earlier heads (session17, session18, session19), the pytest log of the NPU test module
  (pytest_gated.log: 15 passed) and of the CPU part-gate module (pytest_cpu.log: 8 passed), the
  CPU-only logs of that module without torch_npu (pytest_cpu_no_npu.log: 8 passed;
  pytest_cpu_no_npu_prev.log: the revision before the device fix, which fails during collection),
  the environment probe, the deployed hashes (gated_deployed_md5.txt), and the scripts, including
  run_session19.sh, run_session20.sh and run_pr_mod_pytest_cpu.sh.
- kernel/cpu_shim/: the CPU Triton shim (test_segmented_cpu.py), the variant modules it loads, and
  this head's kernel file as indexed_modulation_exact_live.py. Run it from that directory with
  `SEGMENTED_UPSTREAM=<base checkout>/vllm_omni/diffusion/layers/indexed_modulation.py python test_segmented_cpu.py`;
  kernel/cpu_shim.log was produced that way, and the script itself stamps the log with both file
  hashes and the start time.
- kernel/superseded/: records of earlier heads that this head does not rely on.

## Not collected or not run

- Per-stage attribution of the end-to-end latency. The stage instrumentation on the host hooks
  pipeline methods that exist only in another pull request's tree, so it was left out of this run.
- One run per side; the first head's packet holds a second run of the same comparison.
- The repository test suite and the NPU Buildkite pipeline were not run.
- No second-stack check for this head: the host used for it was unreachable during this
  validation, so the packet carries no log for it.
