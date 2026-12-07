# Benchmark: RTX 4000 Ada, 2026-12-07, overquant bounds from a histogram

A point-in-time record of the follow-up to the
[warp coding run](2026-12-07-rtx4000ada-warp-coding.md), same machine and
day. "Before" is commit `0385ce6` (warp coding), "after" is the commit that
adds this page.

## What changed

The overquant search rules out a quantiser q when a lower bound on the
slice's bits (exact DC bits plus 3 bits per nonzero AC level) is over the
budget. Counting the nonzero levels was a walk over the whole slice plane
for every (slice, q) in `k_oq_bound`, and once more per pass in
`k_oq_bound_all`.

A coefficient v at a position with matrix entry m is a nonzero level at q
exactly when q <= |v| / m (m * q stays below 2^15 for q <= 128, so the
quantiser never wraps). The new `k_oq_hist`, a warp per (slice, plane),
puts every AC coefficient in the bin of that highest q (`nonzero_upto` in
`pr_core.h`, capped at 129) and stores the suffix sums: entry q is the
number of levels still nonzero at q, the value `count_nonzero_ac` returns.
The bound kernels read one entry per plane instead of walking it, and the
DC bits are still computed per q. The bounds, and so the work lists and the
packets, are the same as before. It runs once per frame, before the two
overquant passes, and skips slices whose quantiser is already settled.

`prores_tests` checks the histogram's suffix sums against
`count_nonzero_ac` for every q up to 128, including matrix entries 1 and
255.

## Correctness on the GPU

| Check | Result |
| --- | --- |
| `prores_tests` | passed |
| `prores_gpu_tests verify`, with graphs, without graphs, with a 4 KB starting packet buffer | all cases identical |
| md5 of the profiled `prorescli` packets (5 encodes below) | same as before |

## GPU time per frame

`nsys profile --cuda-graph-trace=node` around `prorescli encode`, raw
frames from `/dev/shm`, as in the warp coding run. Milliseconds per frame.

| HQ unless noted | Before | After | `k_oq_bound_all` | `k_oq_bound` | `k_oq_hist` (new) |
| --- | ---: | ---: | --- | --- | ---: |
| 1080p clean | 1.299 | 0.894 | 0.165 → 0.004 | 0.279 → 0.026 | 0.014 |
| 1080p noisy | 1.407 | 1.080 | 0.185 → 0.004 | 0.192 → 0.023 | 0.019 |
| 2160p clean | 2.660 | 2.135 | 0.169 → 0.004 | 0.411 → 0.038 | 0.015 |
| 2160p noisy | 3.366 | 3.297 | 0.169 → 0.004 | 0.027 → 0.027 | 0.082 |
| 2160p 4444 + alpha (clean) | 2.960 | 2.932 | 0.002 → 0.002 | 0.005 → 0.005 | 0.003 |

At 2160p noisy most slices need the overquant search but few quantisers
pass the per-pass bound, so the old kernels were cheap there and the
histogram (one pass over every searching slice) costs about what it saves.

## Library API (`prores_gpu_tests bench`)

1920x1080 yuv422p10 HQ, the test suite's synthetic pattern, fps, one run.

| Memory | Mode | Before | After |
| --- | --- | ---: | ---: |
| pageable | one at a time | 542 | 600 |
| pageable | 3 in flight, packets copied | 906 | 883 |
| pageable | 3 in flight, handed over | 946 | 926 |
| page-locked | one at a time | 649 | 730 |
| page-locked | 3 in flight, packets copied | 943 | 951 |
| page-locked | 3 in flight, handed over | 927 | 965 |

One frame at a time gains 11-12%. With 3 frames in flight the figures move
within run-to-run noise: there the GPU now has slack, and transfers and
host calls set the pace.

## What remains

At 1080p HQ the overquant estimates (`k_est_work`, 0.25-0.47 ms) are now
about half the GPU time; at 2160p 4444 + alpha, alpha estimation and
coding (one thread per slice, about 1 ms).
