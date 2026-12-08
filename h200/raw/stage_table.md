H200, mean / P50 / P100 in seconds over 4 seeds per configuration

| Stage | released | encoder | overlap | default | batched |
| --- | ---: | ---: | ---: | ---: | ---: |
| total e2e (client) | 10.27 / 10.26 / 10.32 | 9.82 / 9.81 / 9.84 | 9.98 / 9.98 / 9.99 | 9.56 / 9.55 / 9.58 | 9.10 / 9.11 / 9.12 |
| encoding stage (reference encode to text-encoder end) | 2.18 / 2.17 / 2.22 | 1.75 / 1.74 / 1.77 | 1.91 / 1.91 / 1.92 | 1.47 / 1.47 / 1.48 | 1.03 / 1.03 / 1.03 |
|   VAE reference encode | 1.28 / 1.28 / 1.30 | 0.85 / 0.84 / 0.85 | 1.28 / 1.28 / 1.28 | 0.84 / 0.84 / 0.84 | 0.40 / 0.40 / 0.40 |
|   text-encoder forward | 0.58 / 0.58 / 0.58 | 0.58 / 0.58 / 0.58 | 0.58 / 0.58 / 0.58 | 0.58 / 0.58 / 0.58 | 0.58 / 0.58 / 0.58 |
| denoise, 6 steps | 7.81 / 7.81 / 7.81 | 7.79 / 7.79 / 7.81 | 7.79 / 7.79 / 7.81 | 7.81 / 7.81 / 7.83 | 7.80 / 7.80 / 7.81 |
| VAE decode | 0.22 / 0.22 / 0.23 | 0.22 / 0.22 / 0.23 | 0.22 / 0.22 / 0.23 | 0.22 / 0.22 / 0.22 | 0.23 / 0.22 / 0.23 |
| other (noise draws, postprocess, response encoding, transport) | 0.05 / 0.05 / 0.06 | 0.05 / 0.05 / 0.06 | 0.05 / 0.05 / 0.06 | 0.05 / 0.05 / 0.06 | 0.05 / 0.05 / 0.06 |

GPU memory in use sampled every 2 s during the run: peak 122865 MiB, minimum 0 MiB, 603 samples.
