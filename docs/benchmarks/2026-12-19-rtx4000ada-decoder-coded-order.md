# Benchmark: RTX 4000 Ada, 2026-12-19, decoder coefficients in coded order (plan item 35)

A point-in-time record. Same machine as the earlier runs: RTX 4000 Ada
(sm_89, 48 SMs, 48 MB L2, driver 615.71.09), 4 vCPUs of an AMD EPYC 9474F,
CUDA 13.1 (clang CUDA path), FFmpeg n9.1. "main" is `ab48e26` (PR #22),
built and run alongside the branch in the same session.

Reports: [`gpu_bench.sh`](2026-12-19-rtx4000ada-decoder-coded-order-report.txt)
(`GPU_BENCH_SKIP_CPU=1`) and a rerun of noisy 2160p 4444 + alpha
([report](2026-12-19-rtx4000ada-decoder-coded-order-4444-report.txt)). The
reports name `ab48e26`: they ran on the uncommitted branch on top of it.
In the first run my own test streams filled `/dev/shm`, so the noisy 4444
+ alpha encode could not write its packets; the rerun, with the last
change (coefficient buffers sized per plane), compares them.

## Where the time went

Noisy 2160p HQ was the one FFmpeg decode case still limited by the GPU
(kernels 98% of the wall time on 2026-12-13). Decoding one frame at a
time, its entropy kernel took 0.86 ms and the IDCT 0.24 ms. With frames
in flight it got little faster (666 → 723 fps into device memory, 1 → 3
frames), for two reasons:

- **Chunks pay the entropy latency again.** The entropy decoder runs a
  thread per slice plane, so it takes as long as its longest slice's
  chain of codewords, however few slices it decodes. Plan item 34 split a
  2160p frame into chunks small enough for every frame in flight to fit
  the L2 cache, and each chunk cost a whole entropy decode: 0.93 ms per
  chunk, 4-6 chunks a frame.
- **The chunks were needed because of the stores.** Coefficients were
  stored block by block (`out[b * 64 + scan[i]]`, as the CPU decoder
  does), into a buffer cleared by a memset. Consecutive codewords belong to
  different blocks, so every 2-byte store touched another 32-byte sector.
  Whole frames in flight did not fit L2, the stores went to DRAM as
  partial sectors, and 3 frames in flight decoded at 237 fps against 666
  for one.

## What changed

- **Coded order.** On the GPU, scan position i of block b is stored at
  `i * blocks + b`, the position the decoder is already counting. A thread
  then writes its plane from front to back.
- **Whole groups, no clearing.** The coefficients of a group of 8
  positions are collected in registers and stored with one 16-byte store,
  so DRAM sees whole sectors. Groups that hold no coefficient are not
  written at all. A 64-bit mask per octet of blocks records which groups
  were written (with 8 or more blocks, scan position i of block b lies in
  group `i * blocks / 8 + b / 8`, so the mask has a bit per scan
  position), and the IDCT reads zero for the others. The memset is gone.
  Writing zero groups instead cost clean content up to 14% of the entropy
  time; keeping the memset and skipping them cost 15-20% at 2160p.
- **Whole frames.** Without partial sectors, whole frames in flight run
  their entropy decoders side by side, filling a GPU that one frame's
  decoder leaves mostly idle. The chunks are gone by default
  (`NVPRORES_CUDA_DECODE_CHUNK_SLICES` still sets them, and the tests use
  it).
- **Memory.** A frame in flight holds whole-frame coefficient buffers,
  sized per plane: 33 MB at 2160p 4:2:2, 50 MB for 4:4:4 (the chunks had
  needed about 25 MB).

The CPU decoder keeps its layout; the GPU's has its own entropy routine
(`dec_plane_coded` in `src/cuda/pr_kernels.cu`).

## Correctness

| Check | Result |
| --- | --- |
| ctest | 2/2 |
| `prores_gpu_tests verify`, nine configurations (default, no graphs, regrow, chunks on two lanes, chunks without graphs, chunks on one lane, no direct copies, estimates per thread, per warp) | all cases identical |
| CUDA parity, default and with chunks | 25/25 each |
| `ffmpeg/test_wrapper.sh` | 26/26 |
| Packets of every FFmpeg case against `prores_ks` | identical (noisy 4444 + alpha from the rerun) |

## Library: decode into device memory

A scratch harness (submit/retrieve, device output images, page-locked
packets, the frames of one stream looped 10 times), fps, two runs each.
Sources: `testsrc2`, with `noise=alls=8:allf=t` for "noisy", encoded by
`prorescli`.

| Case | In flight | main | now |
| --- | ---: | ---: | ---: |
| 2160p HQ, noisy | 1 | 668, 674 | 847, 861 |
| | 3 | 705, 707 | 1152, 1152 |
| | 8 | 737, 711 | 1332, 1333 |
| 2160p HQ, clean | 1 | 925, 923 | 1016, 1016 |
| | 3 | 1234, 1232 | 1604, 1602 |
| | 8 | 1345, 1333 | 1916, 1920 |
| 2160p 4444 + alpha, noisy | 1 | 137, 137 | 335, 335 |
| | 3 | 203, 204 | 385, 384 |
| | 8 | 217, 220 | 503, 500 |
| 2160p 4444 + alpha, clean | 1 | 366, 368 | 513, 513 |
| | 3 | 537, 558 | 662, 647 |
| | 8 | 571, 574 | 785, 789 |
| 1080p HQ, noisy | 1 | 1974, 1975 | 1996, 1996 |
| | 3 | 3299, 3314 | 3935, 3879 |
| | 8 | 3786, 3765 | 5787, 5836 |
| 1080p HQ, clean | 1 | 1871, 1872 | 1786, 1787 |
| | 3 | 3679, 3666 | 3973, 3979 |
| | 8 | 5307, 5443 | 6091, 6181 |

Clean 1080p one frame at a time is 4.5% slower: its sparse coefficients
each start a group, a 16-byte store and a mask update where there was one
2-byte store. With frames in flight it is faster.

GPU time per frame of the two kernels, one frame in flight (`nsys`,
`--cuda-graph-trace=node`, summed over a frame's launches), ms:

| Case | entropy, main | entropy, now | IDCT, main | IDCT, now |
| --- | ---: | ---: | ---: | ---: |
| 2160p HQ, noisy | 0.845 | 0.563 | 0.239 | 0.252 |
| 2160p HQ, clean | 0.518 | 0.524 | 0.232 | 0.227 |
| 2160p 4444 + alpha, noisy | 7.31 | 0.935 | 0.480 | 0.366 |
| 2160p 4444 + alpha, clean | 2.20 | 0.551 | 0.551 | 0.327 |
| 1080p HQ, noisy | 0.361 | 0.374 | 0.066 | 0.067 |
| 1080p HQ, clean | 0.423 | 0.473 | 0.069 | 0.061 |

On `main` a 2160p 4444 frame did not fit the L2 cache even alone and was
split into chunks, each a full entropy decode. Noisy 2160p HQ fit alone,
and its entropy decode is faster now only because whole 16-byte stores
replace scattered 2-byte ones.

`prores_gpu_tests bench`, 3 frames in flight, page-locked / pageable
output (from the report; 2026-12-13 main in brackets): 1080p HQ 2777 /
1525 (2621 / 1473), 2160p HQ 762 / 442 (659 / 399), 2160p 4444 334 / 170
(249 / 164).

## FFmpeg decode

The same FFmpeg binary with `main`'s or the branch's `libnvprores`
(`LD_LIBRARY_PATH`), packets from `prores_cuda` in a file on disk,
`-stream_loop`, null output, 3 frames in flight, three alternating runs,
fps. CUDA frames: `-hwaccel cuda` (primary context), no copy back.

| Case | Output | main | now |
| --- | --- | ---: | ---: |
| 2160p HQ, noisy | CUDA frames | 466, 499, 504 | 688, 694, 688 |
| | host frames | 245, 246, 246 | 286, 292, 285 |
| 2160p HQ, clean | CUDA frames | 738, 751, 739 | 873, 870, 859 |
| | host frames | 306, 305, 305 | 327, 327, 329 |
| 2160p 4444 + alpha, noisy | CUDA frames | 110, 117, 117 | 117, 119, 127 |
| | host frames | 81, 79, 81 | 82, 79, 80 |
| 1080p HQ, noisy | CUDA frames | 1869, 1894, 1907 | 1950, 1952, 1940 |
| | host frames | 924, 925, 915 | 951, 958, 954 |
| 1080p HQ, clean | CUDA frames | 1924, 1920, 1956 | 2028, 2064, 1997 |
| | host frames | 949, 936, 949 | 954, 970, 963 |

- Noisy 2160p HQ into CUDA frames, the case that was GPU-bound, is 40%
  faster; into host frames 17%, where the copy back to FFmpeg's pageable
  buffer now sets the pace.
- Noisy 4444 + alpha is held by reading its 18.5 MB packets and by the
  alpha decoder (one thread per slice), not by the DCT planes.
- In `gpu_bench.sh` (host frames, raw-video packets in `/dev/shm`), the GPU
  kernel time per decoded frame with 3 in flight fell from 5.74 to 1.08
  ms for noisy 2160p HQ, 2.26 to 0.78 for clean 2160p HQ, 12.9 to 4.6 for
  noisy 4444 + alpha and 4.5 to 2.0 for clean 4444 + alpha (2026-12-13
  report against this one); 1080p did not change (0.51-0.83 ms). Noisy
  2160p HQ decode is no longer GPU-bound: kernels are 21% of its wall
  time, against 98%.

## Caveats

- One GPU. The chunks had been sized to its L2; the coded order removes
  the dependence on L2 size, but a GPU with less memory bandwidth will
  pay more for whole frames in flight.
- The FFmpeg rows of `gpu_bench.sh` are not compared with the
  2026-12-13 report: the host's "FFmpeg alone" rate moves by about ±10%
  between days. The A/B above ran both builds in one session.
