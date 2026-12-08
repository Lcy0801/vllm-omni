NPU, mean / P50 / P100 in seconds over 28 requests per configuration

| Stage | default | released | no_overlap |
| --- | ---: | ---: | ---: |
| total e2e (client) | 15.11 / 14.88 / 23.20 | 16.06 / 15.54 / 21.52 | 15.16 / 14.98 / 20.10 |
| encoding stage (reference encode to text-encoder end) | 3.29 / 3.13 / 5.68 | 4.24 / 4.08 / 5.49 | 3.38 / 3.27 / 4.03 |
|   VAE reference encode | 0.40 / 0.39 / 0.61 | 1.64 / 1.61 / 2.48 | 0.39 / 0.37 / 0.57 |
|   text-encoder forward | 2.72 / 2.59 / 4.78 | 2.26 / 2.20 / 2.85 | 2.66 / 2.60 / 3.33 |
| denoise, 6 steps | 11.18 / 11.13 / 16.73 | 11.18 / 11.08 / 15.26 | 11.15 / 11.02 / 15.32 |
| decode and postprocess inside the pipeline | 0.51 / 0.49 / 0.60 | 0.51 / 0.49 / 0.60 | 0.51 / 0.49 / 0.59 |
| response encoding and transport (e2e − pipeline) | 0.13 / 0.11 / 0.23 | 0.13 / 0.11 / 0.24 | 0.13 / 0.11 / 0.24 |
