# Benchmark: RTX 4000 Ada, 2026-12-08, GPU time per frame (plan item 24)

A point-in-time record. Same machine as the earlier runs: RTX 4000 Ada
(sm_89, driver 615.71.09), 4 vCPUs of an AMD EPYC 9474F, CUDA 13.1 (clang
CUDA path), FFmpeg n9.1 with x86 SIMD. Source: `48a1c58` (main after #17)
with the `tools/gpu_bench.sh` of the commit that adds this page.
Report: [default](2026-12-08-rtx4000ada-gpu-time-report.txt), every case,
with the correctness stage skipped (`GPU_BENCH_SKIP_CHECKS=1`; it passed on
the same tree the day before). The packets of all eight cases are identical
to `prores_ks`'s.

## What is new

`gpu_bench.sh` now follows each case's `prores_cuda` encode and decode
through FFmpeg with an `nsys` trace (`-t cuda --cuda-graph-trace=node`, one
pass over the source or the packets) and prints, per frame:

- **kernels**: the summed duration of every kernel (`cuda_gpu_kern_sum`),
  and its share of the wall time per frame of the same case, measured
  without the profiler (the "prores_cuda -backend cuda" row, which includes
  the CUDA context's 0.17-0.31 s);
- **copies**: the summed duration of the GPU's memory operations
  (`cuda_gpu_mem_time_sum`), since kernel time says nothing about a case
  limited by the PCIe transfer.

The trace is a separate run, checked like every other one (exit status and
frame count). Kernels and copies of frames in flight overlap, so a share can
pass 100%: that is a GPU-bound case. A low share means the GPU waits for the
host. The library bench (`prores_gpu_tests bench`) is not covered: it runs
many modes in one process, and splitting its kernel time by mode would
mean hard-coding its frame counts.

Cross-check: the clean 1080p HQ encode's 0.727 ms per frame is the figure the
[overquant skip](2026-12-07-rtx4000ada-oq-skip.md) note measured with
`prorescli` (0.722 ms).

## Encode through FFmpeg (3 frames in flight, host frames)

| Case | fps | Wall ms/frame | Kernels ms | Share | Copies ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1080p HQ, noisy | 593.8 | 1.68 | 1.092 | 65% | 0.436 |
| 1080p Proxy, noisy | 660.1 | 1.51 | 0.785 | 52% | 0.395 |
| 1080i HQ (TFF), noisy | 553.4 | 1.81 | 0.944 | 52% | 0.424 |
| 1080p HQ, clean | 663.4 | 1.51 | 0.727 | 48% | 0.395 |
| 2160p HQ, noisy | 97.2 | 10.29 | 3.156 | 31% | 2.071 |
| 2160p HQ, clean | 85.5 | 11.69 | 2.000 | 17% | 2.075 |
| 2160p 4444 + alpha, noisy | 22.1 | 45.27 | 5.810 | 13% | 3.897 |
| 2160p 4444 + alpha, clean | 22.1 | 45.15 | 2.136 | 5% | 3.738 |

Through FFmpeg the encoder is host-bound in every case: the kernels take
5-65% of the wall time. The only case where kernel work is a large part of
it is noisy 1080p HQ (65%), where the overquant search is heaviest. At 2160p
the copies (the 33 MB frame in, the packet out) take 2.1 ms, about as long
as the kernels, and FFmpeg's raw-frame floor (plan item 30) sets the pace.
So cutting encoder kernel time further (the plan's cheaper overquant
estimates) would raise FFmpeg fps little anywhere; noisy 1080p HQ is the
closest case. It still matters for the library API and for GPU-resident
pipelines.

## Decode through FFmpeg (3 frames in flight, pageable output)

| Case | fps | Wall ms/frame | Kernels ms | Share | Copies ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1080p HQ, noisy | 730.9 | 1.37 | 1.677 | 123% | 0.538 |
| 1080p Proxy, noisy | 959.4 | 1.04 | 1.024 | 98% | 0.430 |
| 1080i HQ (TFF), noisy | 680.1 | 1.47 | 1.681 | 114% | 0.538 |
| 1080p HQ, clean | 1125.2 | 0.89 | 0.830 | 93% | 0.401 |
| 2160p HQ, noisy | 99.9 | 10.01 | 14.032 | 140% | 2.599 |
| 2160p HQ, clean | 346.6 | 2.88 | 1.474 | 51% | 1.939 |
| 2160p 4444 + alpha, noisy ¹ | 20.9 | 47.85 | 30.433 | 64% | 7.420 |
| 2160p 4444 + alpha, clean | 164.2 | 6.09 | 3.308 | 54% | 3.956 |

¹ Decoded from 30 frames' packets, looped (the whole source's do not fit in
the host's `/dev/shm`).

- Decode is GPU-bound at 1080p and on noisy 2160p HQ (93-140%): there,
  decoder kernel time shows directly in FFmpeg fps. The entropy decoder is
  the part to look at (plan item 11's profile: 0.6 ms of a clean 1080p frame
  against 0.06 ms for the IDCT).
- Clean 2160p is limited by the copies as much as by the kernels (1.94 ms of
  copies against a 2.88 ms wall time; the frames in flight overlap them).
- This corrects a conclusion of the
  [decoder note](2026-12-07-rtx4000ada-decoder.md): noisy 2160p 4444 +
  alpha is not simply limited by FFmpeg's handling of 66 MB frames. Its
  packets are 268 Mbit a frame (2.0 GB over 60 frames), against the library
  bench's 120 Mbit, and the decoder spends 30 ms of kernel time on each,
  64% of the wall time, plus 7 ms of copies.

## Caveats

- One run of each case. The one-case run made earlier the same day gave the
  same clean 1080p figures (0.726 and 0.833 ms).
- The traced run is slower than the timed one and its own wall time is not
  used. Kernel durations come from the trace; with graph nodes traced, the
  kernels of frames in flight overlap and are all counted.
- The wall time includes the CUDA context's creation (0.17-0.31 s of runs of
  1.7-14 s), so shares are slightly low, most of all in the shortest runs.
