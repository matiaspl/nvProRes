# Benchmark: RTX 4000 Ada, 2026-12-13, cheaper overquant search

A point-in-time record. The machine and build are as in
[the 4K note](2026-12-13-rtx4000ada-4k.md): RTX 4000 Ada (sm_89, 48 MB L2),
4 vCPUs, CUDA 13.1 through clang, FFmpeg n9.1. "Before" is the tree of that
note, and "after" adds this change. Both libraries are built side by side,
and the same FFmpeg binary loads either one through `LD_LIBRARY_PATH`.

A GPU-only transcode is limited by the GPU, and rate estimation was the
largest part of the encoder. In a noisy 2160p HQ frame, `k_est_work` and
`k_est_planes_thread` took 3.1 of its 4.7 ms.

## Where the overquant search spent its time

The encoder estimates each slice at quantisers `max_quant + 1` upwards
until one fits (prores_ks's overquant search). The GPU runs that search in
two passes: 16 quantisers, then the rest. In each pass a lower bound rules
out quantisers that cannot fit, and the others go to a work list. Debug
output from one re-encoded noisy 2160p frame (every 97th slice):

- The budget is 7600 bits. The estimate at the first quantiser is about
  9300 bits. The old bound was about 5900 bits.
- Every one of the 16 quantisers was listed for most slices, and they fit
  at the 2nd to 7th.
- A list that long runs one thread per estimate, and that form cannot skip
  estimates above a fit, so most of the first pass's estimates were never
  read.

The first pass's `k_est_work` took 1.64 ms, and the second (q = 23 to 128)
took 0.42 ms.

## What changed

- **A tighter bound.** The bound used to charge every nonzero AC
  coefficient 3 bits: one for the run code, one for the level code and a
  sign bit. It now charges the shortest level codeword of the
  coefficient's level, over every codebook `lev_to_cb` can pick. That
  codeword grows by a bit at levels 2, 3, 5, 7, 13, 15, then 2^k − 3 and
  2^k − 1 (`level_bits_min`; prores_tests checks it against every level
  codebook up to 65535). The bound is still computed in one pass:
  - `k_oq_hist` already counted, for each bin b, the coefficients with
    `|v| / m >= b`.
  - The level at q is at least t exactly when `|v| / m >= t q`, so the
    counts at the bins `t q` give the bound at every q.
  - `ac_bound_counts` uses those counts, and the CPU tests check it against
    the estimate.
- **A window in the first pass.** When the first pass's list is long
  enough for the per-thread form, it is split.
  - A slice's first 8 listed quantisers go to a first list.
  - The other quantisers go to a second list. The warp form runs it, and
    skips every quantiser above a fit the first list found.
  - `NVPRORES_CUDA_OQ_WINDOW` sets the window (0 turns it off).

Packets do not change. The bound only rules out quantisers whose estimate
is over the budget, and the window only skips estimates above a slice's
first fit, which the search never reads. A full transcode of each of the
four sources below gives byte-identical packets before and after.

## Encoder kernels (nsys, ms per frame)

These are GPU-only transcodes with one frame in flight (`--cuda-graph-trace=node`).
The total covers all encoder kernels, `k_oq_hist` included. Values are the
range over 2-3 runs of each build.

| Case | `k_est_work` before | after | Encoder total before | after |
| --- | ---: | ---: | ---: | ---: |
| 2160p HQ noisy (re-encode) | 1.92-2.01 | 1.72-1.73 | 4.55-4.72 | 4.41-4.42 |
| 2160p HQ clean (re-encode) | 0.81-0.82 | 0.63-0.65 | 2.30-2.32 | 2.13 |
| 2160p HQ noisy, raw upload | 0.49 | 0.50 | 3.02-3.03 | 3.05 |
| 1080p HQ noisy (re-encode) | 0.84-0.85 | 0.83 | 1.61-1.62 | 1.61-1.62 |
| 1080p HQ clean (re-encode) | 0.32-0.33 | 0.29 | 0.78-0.79 | 0.74-0.75 |

Each change on its own:

- **Bound:** clean 2160p 0.82 → 0.60 ms and clean 1080p 0.33 → 0.26 ms.
  Noisy 2160p does not change. Its slices fit well above where even the
  tighter bound rules quantisers out.
- **Window:** noisy 2160p 2.04 → 1.72 ms. The other cases are within
  noise.

The raw-upload case is fresh noise. Its first pass is short (most slices
fit at q 14-15), and neither change touches it.

## FFmpeg (fps, best of three, alternating builds, two rounds)

| Case | Before | After |
| --- | ---: | ---: |
| GPU-only transcode 2160p HQ noisy | 177.8, 174.5 | 186.1, 184.1 |
| GPU-only transcode 2160p HQ clean | 290.3, 292.7 | 308.8, 305.3 |
| GPU-only transcode 1080p HQ noisy | 534.6, 534.6 | 528.7, 531.3 |
| GPU-only transcode 1080p HQ clean | 935.6, 947.9 | 980.1, 963.1 |
| encode from raw 2160p (file-bound) | 36.6, 37.4 | 40.9, 37.6 |

Noisy 1080p is 0.6-1.1% lower in both rounds. Its kernel times are the
same (1.61-1.62 ms), so this is within the run-to-run spread that earlier
notes measured (2-3%).

## Library API (`prores_gpu_tests bench`, synthetic frames, fps)

| Case | Before | After |
| --- | ---: | ---: |
| 2160p page-locked encode, one at a time | 234, 235 | 244, 245 |
| 2160p page-locked encode, 3 in flight, handed over | 354, 351 | 360, 356 |
| 1080p page-locked encode, one at a time | 794, 797 | 847, 847 |
| 1080p page-locked encode, 3 in flight, handed over | 1061, 1061 | 1176, 1188 |
| 1080p pageable encode, 3 in flight, packets copied | 1045, 1044 | 1127, 1182 |

## Tried and dropped

| Change | Result |
| --- | --- |
| Skip a group of 8 coefficients that is all zero at q, in `estimate_acs` | noisy 2160p `k_est_work` 1.96 → 2.05 ms |
| Branch-free coefficient step on the device (both codewords computed, then selected) | noisy 2160p 2.0 → 2.9 ms; clean 2160p `k_est_planes_thread` 0.66 → 1.17 ms |
| Fixed splits of the first pass (4+12, 5+11, 6+10, 4+4+8, 2+3+11 quantisers) | slower than one pass, except 8+8 (−17%) |
| Window of 2-6 | first list went to the warp form: up to +60% |
| Window with its first list forced to the per-thread form | noisy 2160p −18%, but clean and 1080p 1.5-2.4x slower (short lists) |
| `__match_any_sync` to combine `k_oq_hist`'s shared atomics | about −1% of 2160p encoder time, slightly slower at 1080p |

The per-thread form is latency-bound in its tail. With a window of 8, the
second list held a few hundred items once skips were counted. Still, as
per-thread work it took 0.41 ms, because one thread's walk over a dense
plane takes hundreds of microseconds. That is why the second list always
goes to the warp form.

## Correctness

| Check | Result |
| --- | --- |
| `prores_tests` (CPU): new checks of `level_bits_min`, `ac_bound_bits` and `ac_bound_counts` against the estimate | 0 failures |
| `prores_gpu_tests verify` in seven configurations: default; `NVPRORES_CUDA_SERIAL_THREADS=1` (per-thread form, window on); `=1000000000` (warp form); serial threads 1 with window 2 or 0; no graphs; 4 KB packets | all cases identical |
| `ffmpeg_parity.sh` (CUDA backend): default, serial threads 1 | 25/25 each |
| ctest | 2/2 |
| `ffmpeg/test_wrapper.sh` | 26/26 |

## What is left

Noisy 2160p is still 1.7 ms of `k_est_work` and 1.1 ms of
`k_est_planes_thread`. Both are full coefficient walks at quantisers that
must be estimated. The old bound was about 63% of the estimate on these
slices. Much of the gap is run codes, which both bounds count as one bit
each. A bound on run codes needs the runs, and they depend on the order of
the zeros, not just on how many there are.
