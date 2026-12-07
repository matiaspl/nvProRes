# Benchmark: RTX 4000 Ada, 2026-12-07, warp-cooperative coding

A point-in-time record of optimisation-plan items 8 and 13: entropy coding
and rate estimation of a slice plane by a whole warp instead of one thread
(`src/cuda/pr_warp.cuh`). Same machine as the earlier runs. The "before"
figures are commit `676a225`, whose encoder is unchanged on `main`,
benchmarked on this host the same day
([decoder run](2026-12-07-rtx4000ada-decoder.md)).

## Setup

RTX 4000 Ada (sm_89, driver 615.71.09), 4 vCPUs of an AMD EPYC 9474F,
Fedora 44, CUDA 13.1 with the kernels compiled by clang 22, FFmpeg n9.1 with
x86 SIMD.

- `tools/gpu_bench.sh` (all checks, library and FFmpeg speed) ran on commit
  `098140d`, where alpha was coded by a separate kernel after the DCT
  planes. The commit that adds this page codes alpha in the same launch
  again; its kernel profile and the 4444 + alpha library figures below
  come from that commit.
- GPU time per frame: `nsys profile --cuda-graph-trace=node` around
  `prorescli encode` (one frame at a time), summed over all kernels, on
  raw frames from `/dev/shm`: `testsrc2`, and `testsrc2` +
  `noise=alls=8:allf=t` ("noisy").

## Correctness on the GPU

| Check | Result |
| --- | --- |
| `ctest` (`prores_tests` now also checks `vlc_codeword` against `encode_vlc` for every codebook) | 2 of 2 passed |
| `prores_gpu_tests verify`, with graphs, without graphs, with a 4 KB starting packet buffer; new case `noise_xq_q1` (XQ 4:4:4 12-bit white noise at q = 1) | all cases identical |
| FFmpeg parity through the CUDA backend | 25 passed, 0 failed, 0 skipped |
| `ffmpeg/test_wrapper.sh`, cpu and cuda | 19 passed |

Every FFmpeg encode in the run is byte-identical to `prores_ks`, now
including noisy 2160p 4444 + alpha, whose CUDA encode had failed in the
`676a225` run. The packets of the profiled `prorescli` encodes have the
same md5 before and after.

A race in the CUDA backend showed up during this work and is fixed with
it. New device buffers were cleared with `cudaMemset` on the legacy default
stream, which the library's non-blocking slot streams do not wait for. A
new slot's first frame could then have its planes cleared after unpacking.
The faster kernels made it visible (verify with 4 frames in flight and a
4 KB starting packet failed on every run; `676a225` passed 6 of 6). Buffers
are now cleared on the slot's own stream; the decoder's planes used the
same call.

## GPU time per frame

| HQ unless noted | Before | After | |
| --- | ---: | ---: | ---: |
| 1080p clean | 3.04 ms | 1.30 ms | 2.3x |
| 1080p noisy | 3.57 ms | 1.41 ms | 2.5x |
| 2160p clean | 4.26 ms | 2.66 ms | 1.6x |
| 2160p noisy | 4.81 ms | 3.37 ms | 1.4x |
| 2160p 4444 + alpha (clean) | 3.77 ms | 2.96 ms | 1.3x |

By kernel, milliseconds per frame:

| Kernel | 1080p clean | 1080p noisy | 2160p clean | 2160p noisy |
| --- | --- | --- | --- | --- |
| `k_encode` | 1.37 → 0.08 | 1.73 → 0.14 | 1.49 → 0.18 | 1.80 → 0.47 |
| `k_est_planes` (profile range) | 0.37 → 0.16 | 0.40 → 0.33 | 0.53 → 0.53 ¹ | 1.07 → 1.07 ¹ |
| `k_est_work` (overquant estimates) | 0.74 → 0.47 | 0.74 → 0.25 | 1.10 → 0.80 ² | 0.63 → 0.51 |

¹ Per thread, as before: there the per-warp form was slower (0.62 and
1.39 ms), see below. ² Per thread or per warp, depending on each pass's
list.

What remains at 1080p: the overquant bounds (`k_oq_bound`,
`k_oq_bound_all`, 0.38-0.44 ms together) and the estimates. At 2160p
4444 + alpha: alpha estimation (`k_alpha_est`, 0.62 ms) and alpha coding
(0.40 ms inside `k_encode`), both still one thread per slice.

### Warp or thread per estimate

A warp finishes one plane estimate far sooner than a thread, but it issues
about twice the instructions (a ballot, shuffles and a scan per step of 32
coefficients). With few estimates the GPU is mostly idle and only latency
counts; with enough to fill it, issue does. Measured: at 1080p HQ (18,360
threads' worth of profile-range estimates) the warp form wins, 0.37 →
0.16 ms; at 2160p (72,900) it loses, 0.53 → 0.62 ms clean and 1.07 →
1.39 ms noisy. The overquant work lists behave the same: 7,600 items at
1080p clean, warp wins (0.74 → 0.47 ms); 22,800 at 2160p clean, thread
wins (1.10 against 1.38 ms). The switch is at half the GPU's resident
threads (36,864 here), which puts every measured case on its faster side;
`NVPRORES_CUDA_SERIAL_THREADS` overrides it. Entropy coding is a warp per
slice plane everywhere: at most 12,150 slice planes per frame at 2160p,
far from filling the GPU.

## Library API (`prores_gpu_tests bench`)

60 frames (30 for 4444 + alpha) of the test suite's synthetic pattern,
fps. Before / after.

| Size, format | Memory | One at a time | 3 in flight, packets copied | 3 in flight, handed over |
| --- | --- | ---: | ---: | ---: |
| 1920x1080 yuv422p10 HQ | pageable | 271 → 542 | 719 → 906 | 754 → 946 |
| 1920x1080 yuv422p10 HQ | page-locked | 309 → 649 | 700 → 943 | 758 → 927 |
| 3840x2160 yuv422p10 HQ | pageable | 134 → 172 | 306 → 316 | 304 → 318 |
| 3840x2160 yuv422p10 HQ | page-locked | 157 → 213 | 298 → 327 | 301 → 330 |
| 3840x2160 yuva444p10 4444 | pageable | 95-98 → 98-99 | 163-166 → 162-167 | 199-206 → 204-209 |
| 3840x2160 yuva444p10 4444 | page-locked | 131.6 → 134.4 | 225-238 → 211-217 | 242 → 228-232 |

The 4444 + alpha rows are from three runs each, alternating between the
two builds. Page-locked with frames in flight is the one row that got
slower, by 5-10%. The test pattern there ("noise whose strength varies
across the frame") gives 15 MB packets: nearly every coefficient is a
large nonzero level, so every lane of the warp coder does full work at
every step. With three frames sharing the GPU, the old latency-bound
coder left room for the other frames' kernels, and the issue-heavy warp
coder does not. Other 4444 + alpha content gained, measured with a small
driver (page-locked input, 3 frames in flight, packets copied, one frame
repeated):

| 3840x2160 yuva444p10 4444, page-locked, 3 in flight | Before | After |
| --- | ---: | ---: |
| `testsrc2` | 352-360 | 367-371 |
| `testsrc2` + `noise=alls=8:allf=t` | 117 | 150-153 |

Alpha is coded in the same launch as the DCT planes, as before this work.
As a separate kernel after them, or first in the same grid, the
synthetic row was lower still (204-208 and 191-194 fps packets copied),
although alpha first cut one frame's `k_encode` from 0.69 to 0.59 ms.

## FFmpeg 9.1 encode, frames per second

Raw frames from `/dev/shm`, null output, defaults (3 frames in flight for
host frames, 8 for CUDA frames). "Alone" is FFmpeg reading and passing the
frames without encoding, measured in the same run; the host was slower in
this run than in the `676a225` one (1080p HQ noisy alone: 880 → 724 fps),
so compare each column with its own run's "alone".

| Case | Before: host frames / alone | After: host frames / alone | Before: CUDA frames / upload alone | After: CUDA frames / upload alone |
| --- | ---: | ---: | ---: | ---: |
| 1080p HQ, noisy | 374 / 881 | 430 / 724 | 720 / 879 | 646 / 673 |
| 1080p Proxy, noisy | 366 / 911 | 439 / 710 | 786 / 814 | 605 / 658 |
| 1080i HQ (TFF), noisy | 396 / 755 | 410 / 676 | 711 / 747 | 580 / 567 |
| 1080p HQ, clean | 370 / 784 | 393 / 673 | 715 / 736 | 576 / 606 |
| 2160p HQ, noisy | 71.3 / 97.7 | 66.4 / 105 | 75.3 / 74.7 | 72.3 / 63.3 |
| 2160p HQ, clean | 82.4 / 91.3 | 68.1 / 88.3 | 68.6 / 76.3 | 73.5 / 71.2 |
| 2160p 4444 + alpha, noisy | 22.3 / 26.2 | 21.4 / 23.6 | 23.7 / 24.6 | 21.8 / 23.0 |
| 2160p 4444 + alpha, clean | 21.7 / 24.0 | 20.6 / 22.3 | 22.8 / 22.1 | 22.4 / 22.0 |

Host frames at 1080p gained 4-20% despite the slower host. With
`-frames_in_flight 1`, where the encoder waits for each frame, 1080p HQ
noisy went 227 → 350 fps and Proxy 279 → 452. CUDA frames run close to
FFmpeg's own upload rate in both runs (82-105% of "upload alone" before,
92-102% after), so they cannot show a faster encoder. At 2160p FFmpeg's
raw-frame path sets the pace in both runs (plan item 30), and single runs
are noisy: the 2160p HQ clean drop above (82.4 → 68.1) did not hold when
that case was rerun three times on each build, alternating (120 frames,
same host, `FFmpeg alone` 102-116 fps throughout):

| 2160p HQ, clean, host frames | Before | After |
| --- | ---: | ---: |
| default (3 in flight) | 77.8, 85.5, 86.8 | 96.5, 98.4, 88.8 |
| `-frames_in_flight 1` | 75.1, 90.6, 82.7 | 65.7, 66.0, 89.7 |

## Observations

- Through FFmpeg the encoder was already held back by FFmpeg's input path
  at 2160p and with CUDA frames, so the gain shows in the library API, in
  one-at-a-time encoding (latency), and for host frames at 1080p.
- Per frame the GPU is now about 1.3-1.4 ms at 1080p HQ, of which entropy
  coding is under 0.15 ms. The next items by size: the overquant bounds
  (a histogram of each coefficient's last nonzero quantiser would make
  them O(1) per quantiser) and alpha, still one thread per slice.
- Warp coding of extreme content with several frames in flight costs
  throughput (the 4444 + alpha synthetic row). A per-frame choice would
  need the content's cost before coding; not attempted.
