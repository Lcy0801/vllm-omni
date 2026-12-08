H200, mean / P50 / P100 in seconds over 4 seeds per configuration

| Stage | released | encoder | overlap | default | batched |
| --- | ---: | ---: | ---: | ---: | ---: |
| total e2e (client) | 10.25 / 10.24 / 10.28 | 9.82 / 9.82 / 9.84 | 9.98 / 9.98 / 9.99 | 9.54 / 9.54 / 9.56 | 9.10 / 9.09 / 9.11 |
| encoding stage (reference encode to text-encoder end) | 2.17 / 2.17 / 2.22 | 1.73 / 1.73 / 1.74 | 1.91 / 1.91 / 1.91 | 1.46 / 1.46 / 1.46 | 1.03 / 1.02 / 1.03 |
|   VAE reference encode | 1.28 / 1.28 / 1.30 | 0.84 / 0.84 / 0.84 | 1.28 / 1.28 / 1.28 | 0.84 / 0.84 / 0.84 | 0.40 / 0.40 / 0.40 |
|   text-encoder forward | 0.57 / 0.57 / 0.59 | 0.58 / 0.58 / 0.58 | 0.58 / 0.58 / 0.58 | 0.57 / 0.58 / 0.58 | 0.58 / 0.58 / 0.58 |
| denoise, 6 steps | 7.80 / 7.80 / 7.81 | 7.82 / 7.82 / 7.83 | 7.80 / 7.80 / 7.81 | 7.81 / 7.80 / 7.83 | 7.80 / 7.80 / 7.81 |
| VAE decode | 0.22 / 0.22 / 0.22 | 0.22 / 0.22 / 0.22 | 0.22 / 0.22 / 0.22 | 0.22 / 0.22 / 0.22 | 0.22 / 0.22 / 0.22 |
| other (noise draws, postprocess, response encoding, transport) | 0.05 / 0.05 / 0.06 | 0.05 / 0.05 / 0.05 | 0.05 / 0.05 / 0.06 | 0.05 / 0.05 / 0.06 | 0.05 / 0.05 / 0.05 |

GPU memory in use sampled every 2 s during the run: peak 122865 MiB, minimum 0 MiB, 599 samples.
