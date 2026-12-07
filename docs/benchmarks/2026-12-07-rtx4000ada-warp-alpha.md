# Benchmark: RTX 4000 Ada, 2026-12-07, alpha by a warp per slice

A point-in-time record, same machine and day as the
[warp coding](2026-12-07-rtx4000ada-warp-coding.md) and
[overquant histogram](2026-12-07-rtx4000ada-oq-histogram.md) runs.
"Before" is commit `33b4555` (overquant histogram), built and run alongside
"after", the commit that adds this page.

## What changed

Alpha's run coder walks a slice's samples in row order. At every sample
that differs from the one before it, it codes the run of repeats before it
and then the difference. The first sample always codes a difference, and
the slice ends with the last run. Estimation (`k_alpha_est`, prores_ks's
estimate plus the exact size) and coding (in `k_encode`) were one thread
per slice.

Both are now a warp per slice (`warp_alpha` in `src/cuda/pr_warp.cuh`).
Lane l takes sample base + l and gets its predecessor with `__shfl_up`
(lane 0: carried from the last step). A ballot of the lanes whose sample
changed gives each change's run from the previous change. The codewords
come from `alpha_diff_code` and `alpha_run_code` in `pr_core.h`, which
`prores_tests` checks against `put_alpha_diff` / `put_alpha_run` and
`est_alpha_diff`. Coded bits go through the same shared-memory ring as the
DCT planes. One pass gives both the estimate and the exact size.
`k_force_sizes` (fixed quantiser) uses the same routine. `k_encode` is now
a warp per (slice, plane) for all four planes.

## Correctness on the GPU

| Check | Result |
| --- | --- |
| `prores_tests` | passed |
| `prores_gpu_tests verify` (8- and 16-bit alpha among the cases), with graphs, without graphs, with a 4 KB starting packet buffer | all cases identical |
| md5 of the profiled `prorescli` packets | same as before |

## GPU time per frame

`nsys profile --cuda-graph-trace=node` around `prorescli encode`, raw
frames from `/dev/shm`, milliseconds per frame. "Noise in every plane" is
`testsrc2` + `noise=alls=8:allf=t` on yuva444p10, so nearly every alpha
sample differs from its predecessor (the coder's worst case); `testsrc2`'s
own alpha is constant.

| 3840x2160 yuva444p10 4444 | Before | After | `k_alpha_est` | `k_encode` |
| --- | ---: | ---: | --- | --- |
| `testsrc2` | 2.93 | 2.11 | 0.62 → 0.10 | 0.70 → 0.40 |
| noise in every plane | 7.58 | 5.92 | 0.83 → under 0.35 ¹ | 1.86 → 0.92 |

¹ Not among the five largest kernels after; the largest there is
`k_copy_out` (2.54 ms both builds, 67 MB packets).

Encodes without alpha are unchanged: 1080p and 2160p HQ are within
run-to-run variation of the histogram run (0.02 ms or less), with the
same packets.

## Library API (`prores_gpu_tests bench 3840x2160 30 yuva444p10`)

The test suite's synthetic pattern (noise whose strength varies across
the frame, in all four planes; 120 Mbit per frame). Two runs per build, alternating, fps.

| Memory | Mode | Before | After |
| --- | --- | ---: | ---: |
| pageable | one at a time | 99.3, 99.8 | 116.5, 118.5 |
| pageable | 3 in flight, packets copied | 167.4, 177.7 | 169.0, 164.9 |
| pageable | 3 in flight, handed over | 214.4, 210.7 | 214.0, 209.6 |
| page-locked | one at a time | 134.5, 134.4 | 170.7, 170.8 |
| page-locked | 3 in flight, packets copied | 241.7, 241.3 | 245.7, 245.6 |
| page-locked | 3 in flight, handed over | 241.2, 242.4 | 261.8, 260.7 |

One frame at a time gains 17% (pageable) and 27% (page-locked).
Page-locked with frames in flight is back above its level before warp
coding (225-238 packets copied, 242 handed over), the one row that
had lost 5-10% with warp coding. Pageable with frames in flight is limited
by the host copy and does not move.

## What remains

At 1080p HQ, the overquant estimates (`k_est_work`) are about half the GPU
time. At 2160p 4444 + alpha, the profile-range estimates
(`k_est_planes_thread`, 0.7 ms clean, 1.5 ms noisy) and, for large
packets, the copy out.
