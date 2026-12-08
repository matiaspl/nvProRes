# Benchmark: RTX 4000 Ada, 2026-12-08, decoder latency and L2 (plan items 33, 34)

A point-in-time record. Same machine as the earlier runs: RTX 4000 Ada
(sm_89, 48 SMs, 48 MB L2, driver 615.71.09), 4 vCPUs of an AMD EPYC 9474F,
CUDA 13.1 (clang CUDA path), FFmpeg n9.1. "Before" is `48a1c58` (main after
#17).

The [GPU time note](2026-12-08-rtx4000ada-gpu-time.md) found the decoder
GPU-bound at 1080p and on noisy 2160p, and the entropy decoder the largest
part of it. This page is what it took to speed that up, including two
things that did not work or did not matter.

## Method

Decode only, `prores_cuda` through FFmpeg with `-stream_loop` (20 loops of
120 frames at 1080p, 6 of 60 at 2160p; 3 of 30 for 4444 + alpha),
packets from `prores_cuda`'s own encoder (identical to `prores_ks`'s), null
output, 3 frames in flight, pageable output. fps is the best of three runs;
repeated runs of one build differ by 2-3%. "Entropy" is the mean duration
of `k_dec_entropy` in an `nsys` trace of the same run (`--cuda-graph-trace=node`),
which with frames in flight includes time spent sharing the GPU. Sources:
`testsrc2` with `noise=alls=8:allf=t` (noisy, 950 KB per 1080p HQ frame) and
plain `testsrc2` (clean, 330 KB).

## What limits the entropy decoder

`ncu` on one clean-run kernel (clocks locked at 1.5 GHz): the kernel runs
3,072 threads in 24 blocks, one block per SM on half the SMs, so every
warp is resident from the start and each scheduler has one warp. A warp
issued an instruction every 6.8 cycles (stalls: 35% L1TEX, 30% fixed
latency), about 90 instructions per coded coefficient, with 14 of 32 lanes
active on average. So the kernel takes as long as its slowest warp's serial
chain of codewords, and what matters is the length of that chain per
codeword, not how much work there is in all: clean 1080p, with a third of
the bytes of noisy and a slowest slice three times as long, takes the same
720 µs.

How much could be won: with the entropy kernel not launched at all (garbage
output; timing only), decode goes from 933 to 1254 fps (noisy 1080p), 1006
to 1338 (clean 1080p) and 163 to 287 fps (noisy 2160p).

## Slice order (review experiment 4): no gain

Slice-plane lengths of noisy 1080p are even (mean 456 bytes, maximum 691),
and clean ones are not (median 7, p99 1751, maximum 2031). Sorting the
slices by size, longest first, on the host (a stable sort of the slice
table; the kernels index by slice, so nothing else changes) gave:

| Entropy kernel, µs | Raster order | Longest first |
| --- | ---: | ---: |
| 1080p HQ noisy | 740 | 723 |
| 1080p HQ clean | 726 | 1099 |
| 2160p HQ noisy | 7690 | 6318 |

Scheduling cannot help a kernel whose warps are all resident: the longest
slice sets the time wherever it sits. And sorting packs long slices into
full warps, where the lanes take different branches (the clean case, +51%);
in raster order they sit alone in sparse warps. The 2160p gain is the other
effect below. Not kept.

## Cutting the chain

Each step on top of the one before (noisy 1080p, clean 1080p, noisy 2160p;
entropy µs and fps):

| Step | 1080p noisy | 1080p clean | 2160p noisy |
| --- | ---: | ---: | ---: |
| Before | 714 µs, 934 fps | 721, 1012 | 7416, 165 |
| Next input word loaded as soon as the last is taken (`BitReader`) | 592, 994 | 665, 1015 | 6880, 169 |
| Both codeword forms computed and one selected, not a branch | 453, 1040 | 511, 1070 | 6528, 173 |
| The sign bit taken with the level codeword, one refill for both | 410, 1065 | 473, 1086 | 5964, 172 |

The codeword decode is shared code (`pr_core.h`); the CPU path keeps its
branches, and the sign is taken from the cache with the codeword on both.
`ncu` after the last step: instructions executed 12.1M → 9.4M, cycles per
instruction 6.8 → 4.5, active lanes per warp 14 → 21, kernel 880 → 445 µs.
Checks: `prores_tests` 548/548, `verify` (CPU against GPU, including damaged
slices) identical, FFmpeg parity 25/25.

## Why 2160p did not follow: the coefficient buffers

At 2160p the entropy kernel took 0.83 ms alone and 6.4 ms with three frames
in flight, and one frame in flight decoded faster than three (213 against
172 fps):

| Frames in flight | Entropy µs | fps |
| --- | ---: | ---: |
| 1 | 827 | 213 |
| 2 | 2619 | 189 |
| 3 | 6450 | 172 |
| 4 | 8706 | 159 |

The cause is the coefficient buffer: 33 MB per frame in flight (3 planes,
every slice's 64 x 32 coefficients, zeroed before and scattered into by
2-byte stores). Three of them do not fit the 48 MB L2, so the stores of the
entropy decoder reach sectors that were already written back, and every
store costs a DRAM read. With every slice pointed at the same 64 slots
(512 KB; garbage output, timing only) three frames in flight gave 270 fps
and an entropy kernel of 838 µs.

The decoder now works in chunks of slices that fit: the frame is split into
the fewest equal chunks whose coefficient buffers, one per frame in flight,
fit the L2 cache (with 10% slack), and one buffer of that size serves all
the chunks of a slot (zero, entropy decode, IDCT, next chunk). A frame whose
buffers fit stays whole, so 1080p is unchanged; 2160p 4:2:2 is two chunks at
3 frames in flight and 4444 + alpha three. The slot's coefficient allocation
shrinks to the chunk, too (50 → 25 MB at 2160p). Chunk size, noisy 2160p
HQ, fps at 1, 2, 3 and 4 frames in flight (the slices per chunk are for 8 KB
of coefficients per slice):

| Chunk | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: |
| whole frame | 213 | 189 | 172 | 159 |
| the rule (whole at 1, two chunks of 2025 at 2-4) | 213 | 234 | 246 | 246 |
| 1024 slices (4 chunks) | 177 | 226 | 240 | 245 |
| 512 slices (8 chunks) | 139 | | 214 | |
| 256 slices (16 chunks) | 97 | | 177 | |

More chunks cost a serial entropy decode each: clean 2160p, which has no
cache problem, loses 5% at 1024 slices a chunk and nothing at two chunks.
`NVPRORES_CUDA_DECODE_CHUNK_SLICES` sets the chunk size by hand (0: whole
frame); `gpu_bench.sh` runs `verify` and the FFmpeg parity script with 3 and
2 slices per chunk.

## Results

Same session, old and new library alternating on the same packets, best of
three runs each, two rounds (fps; `48a1c58` against this tree):

| Case | Before | After |
| --- | ---: | ---: |
| 1080p HQ, noisy | 943, 949 | 1048, 1064 |
| 1080p HQ, clean | 1013, 1005 | 1082, 1077 |
| 2160p HQ, noisy | 165, 165 | 248 |
| 2160p HQ, clean | 274 | 272 |
| 2160p 4444 + alpha, noisy ¹ | 28, 28 | 35, 32 |
| 2160p 4444 + alpha, clean | 128, 127 | 127, 128 |

¹ 30 frames looped 4 times.

`tools/gpu_bench.sh` from this tree, every case, with the correctness stage
(ctest 2/2, `verify` identical with graphs, without graphs, with a 4 KB
packet buffer and with 3-slice chunks, FFmpeg parity 25/25 and 25/25 with
2-slice chunks, wrapper 19/19; the packets of all eight cases identical to
`prores_ks`'s): [report](2026-12-08-rtx4000ada-decoder-latency-report.txt).
Decode through FFmpeg against the [GPU time note](2026-12-08-rtx4000ada-gpu-time.md)
(`48a1c58`), `prores_cuda` fps and kernel time per frame (share of the wall
time):

| Case | fps before | fps now | Kernels ms before | Kernels ms now |
| --- | ---: | ---: | ---: | ---: |
| 1080p HQ, noisy | 730.9 | 907.2 | 1.677 (123%) | 0.857 (78%) |
| 1080p Proxy, noisy | 959.4 | 1141.0 | 1.024 (98%) | 0.615 (70%) |
| 1080i HQ (TFF), noisy | 680.1 | 838.7 | 1.681 (114%) | 0.883 (74%) |
| 1080p HQ, clean | 1125.2 | 1235.5 | 0.830 (93%) | 0.584 (72%) |
| 2160p HQ, noisy | 99.9 | 194.7 | 14.032 (140%) | 2.870 (56%) |
| 2160p HQ, clean | 346.6 | 340.9 | 1.474 (51%) | 1.902 (65%) |
| 2160p 4444 + alpha, noisy | 20.9 | 22.0 | 30.433 (64%) | 7.585 (17%) |
| 2160p 4444 + alpha, clean | 164.2 | 167.4 | 3.308 (54%) | 3.671 (61%) |

## Observations

- Decode through FFmpeg is 19-24% faster at 1080p noisy, 10% at clean 1080p,
  and 1.95x at noisy 2160p HQ. No case is GPU-bound any more: kernels take
  17-78% of the wall time (93-140% before at 1080p and noisy 2160p).
- Noisy 2160p 4444 + alpha: the kernel time fell from 30.4 to 7.6 ms, and
  the fps hardly moved in `gpu_bench.sh` (20.9 → 22.0; 28 → 35 in the
  alternating runs). The wall time is now 45 ms a frame, FFmpeg's own cost
  for 66 MB frames (plan item 30). So the decoder note's first conclusion,
  that FFmpeg's handling of those frames is the limit, holds now that the
  kernel is fast; it did not hold before.
- The two clean 2160p cases did not gain (-2%, +2%; within the run-to-run
  spread). Their kernel time went up (1.47 → 1.90 and 3.31 → 3.67 ms): two
  or three chunks run their entropy decoders one after the other, which
  clean frames, with no cache problem, did not need. It is hidden by frames
  in flight, since the copies set the pace there.
- What is left of the entropy decoder is 0.4 ms of a 1080p frame, and
  removing it altogether would give 1254 against 1048 fps (noisy 1080p, the
  same harness as the table above): at most 20% more.
- The `gpu_bench.sh` figures are lower than the alternating runs' for the
  same library (730.9 against 943 fps before, noisy 1080p). The script
  reads 10 loops of 480 frames, the runs above 21 of 120; the difference
  was not investigated. Gains agree in sign and are 24% against 11%.

## Caveats

- One `gpu_bench.sh` run of each case; the alternating runs are best of
  three, twice, and repeat to 2-3%.
- Everything on one GPU (48 MB L2). The chunk rule uses the device's L2 size
  and the frames in flight; on a GPU with a different cache it is untested.
- Output is pageable host memory. Page-locked output and CUDA frames
  were not measured.
