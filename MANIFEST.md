# Artifacts of the tiled NPU modulation kernel pull request

## Revisions

| | commit | vllm_omni/diffusion/layers/indexed_modulation.py |
| --- | --- | --- |
| base | e94eab7ab9ed7ad0734f74c8d0305d8d6433df02 (main) | md5 46bbded5daecbd1568282eb5dbbd9519 |
| head | 58abe13fbeba2ed31c9a4fda51fa7c48cbb5e617 | md5 6a750eb2154ba461d44702d921bdaa47 |

The two end-to-end servers ran the same vllm_omni package (exported from the base commit) and
differed only in that one file. The pull request's other three files (test, user guide, Buildkite
entry) do not affect serving. The pytest tree and the operator-level A/B used the same head file;
their hashes are in e2e/tree_and_md5.txt.

## Environment

- Host xy_hc4, 4 Ascend 910C dies, tensor parallel size 4, `--num-gpus 4 --usp 1 --text-encoder-tp-size 4`
- CANN 9.1.0, torch-npu 2.10.0.post6, triton-ascend 3.6.0.post2, vLLM 0.34.0, Python 3.12.13
- Model: /home/ea-techdata-yyjs-arvr-offline-1/aialgo/models_hub/MiniMax/MiniMax-H3-Image
- Serve command: e2e/start_xy4_prmod_gated.sh (with `PR_TREE=before` or `PR_TREE=after`)

## Workload

- 136 edit cases in h3_cases_full.json; every 5th case runs (28 cases), after 3 uncounted warm-up
  requests that are the first three cases.
- Per-case prompt, width, height and seed: inputs/cases.json. Conditioning images:
  inputs/<caseId>/.
- Request: POST /v1/images/edits with `response_format=b64_json`, `output_format=png`,
  `generator_device=cpu`, `seed` from the case.
- Run window (server local time, 2026-12-08): base ready 23:08:58, main run 23:09:44-23:17:11;
  head ready 23:33:48, main run 23:34:32-23:41:49. Both sides started on their first attempt.

## Results

| side | requests ok | mean | P50 | P100 | min |
| --- | --- | --- | --- | --- | --- |
| base | 28/28 | 15.890 s | 15.550 s | 21.968 s | 12.517 s |
| head | 28/28 | 15.523 s | 15.179 s | 21.407 s | 12.447 s |

- Peak HBM per die, sampled every 2 s (e2e/<side>/hbm_samples.txt, summary in hbm_summary.txt):
  base 24.6 / 24.4 / 24.6 / 24.3 GB, head 25.1 / 24.9 / 24.7 / 24.4 GB of 64 GB.
- Output images: 28 of 28 pixel-identical between the two sides; mean absolute pixel difference
  0.000 on the 0-255 scale (e2e/image_diff.txt, per-case md5 in e2e/image_md5.txt).

## Files

- e2e/: the end-to-end A/B of this head: latency_summary.json, image_diff.txt, image_md5.txt,
  hbm_summary_both.txt, cases.txt, tree_and_md5.txt, the per-case logs, the driver and supervisor
  logs, the four scripts that produced the run, and before/ and after/ with records.jsonl,
  hbm_samples.txt, hbm_summary.txt, kill_dry_run.txt (the explicit pids that were signalled),
  serve.log and six output images each: 2_1_06e90610, 2_2_06e90610, 7_1_0888c026, 8_1_01b52342,
  13_1_09c30085, 18_2_0a9f1b0d. The other 22 images per side stay on the server in
  results/pr_mod_e2e_gated/<side>/main/.
- e2e_first_head/: the same A/B of the first head e41f2421 (kernel md5 2053fcc4…), superseded by
  e2e/. It is kept because the pull request's first review referred to it.
- inputs/: cases.json and the conditioning images of the six copied cases.
- kernel/: the operator-level A/B of this head (results_session19.json, bench_session19.log) and of
  the earlier heads (session17, session18), the pytest log of this head (pytest_gated.log: 14
  passed), the CPU shim log bound to this head's file md5 (cpu_shim.log), the environment probe,
  the second-stack check (hc_parity_check.py, hc_parity_check.log), the deployed hashes
  (gated_deployed_md5.txt), and the scripts. The CPU shim itself is ../test_segmented_cpu.py
  relative to this manifest, run with the committed kernel file substituted for
  indexed_modulation_exact_live.py.

## Not collected or not run

- Per-stage attribution of the end-to-end latency. The stage instrumentation on the host hooks
  pipeline methods that exist only in another pull request's tree, so it was left out of this run.
- The repository test suite and the NPU Buildkite pipeline were not run.
- kernel/hc_parity_check.log was produced for the previous head's kernel file (md5 203f3074…). The
  same check on this head's file (md5 6a750eb2…) passed on that host, but the host became
  unreachable before the log could be copied; hc_parity_check.py in this packet is the version that
  ran against this head's file.
