# Benchmark: RTX 4000 Ada, 2026-12-07, decoder (plan items 12, 18, 20, 21)

> **Correction.** The FFmpeg decode figures on this page are too high: from
> `fd15396` on, `gpu_bench.sh` divided the case's whole frame count by the
> time to decode a file holding only the encode check's frames. Divide by
> 4 at 1080p and by 2 at 2160p (HQ and 4444); clean 1080p HQ through
> `prores_cuda` was about 870 fps, not 3478. The relative comparisons
> stand, since every decoder was measured the same way. The library rows
> and the item 20 table are not affected. Corrected figures, over longer
> runs: [long runs](2026-12-07-rtx4000ada-long-runs.md).

Before this work, `prores_cuda` decoded clean 1080p HQ through FFmpeg at
roughly the rate of FFmpeg's own SIMD `prores` decoder (plan item 21).
Same machine and setup as the [host frames note](2026-12-07-rtx4000ada-host-frames.md).

Two clean runs of `tools/gpu_bench.sh` from `676a225`, each from a fresh
work directory and a fresh FFmpeg n9.1 clone:
[default](2026-12-07-rtx4000ada-decoder-report.txt) and
[`GPU_BENCH_HUGETLB=1`](2026-12-07-rtx4000ada-decoder-hugetlb-report.txt)
(2160p cases). All checks pass (ctest 2/2, `verify` three ways with the new
decode-in-flight checks, CUDA parity 25/25, `test_wrapper.sh` 19/19), and
every packet compared matches `prores_ks`.

In both runs the noisy 2160p 4444 + alpha encode failed on a full
`/dev/shm`, because scratch files from the profiling were still there (plan
item 23). That case's packets were checked in a [rerun](#noisy-4444--alpha-rerun).
"Before" is the `9df8796` run from the host frames note.

## What the time went to

`nsys --cuda-graph-trace=node` (the kernels run inside CUDA graphs) on clean
1080p HQ, per frame: entropy decode 0.98 ms, IDCT 0.06 ms. The entropy
decoder runs one thread per (slice, plane), so a frame takes as long as its
largest slice plane, and most of the GPU sits idle. The decoder was
latency-bound, not transfer-bound as item 21 guessed. So:

1. **Bit reader (item 12, `782ab81`).** On the GPU it refills whole aligned
   32-bit words instead of single bytes. Entropy decode 0.98 → 0.62 ms per
   frame; FFmpeg decode of clean 1080p 455 → 552 fps.
2. **Frames in flight (item 18).** The decoder gets the encoder's
   submit/retrieve pattern, with a slot per frame (stream, buffers,
   persistent planes, graph), so several frames' entropy decoders share the
   GPU. The FFmpeg decoder uses `receive_frame` with `-frames_in_flight`
   (default 3).
3. **Driver copy of the output (item 20).** As for the encoder's input
   (item 32), the CUDA driver copies to pageable memory faster than the
   library's own page-locked staging. The copy blocks the host until the
   stream is done, so it runs at retrieve. Library decode to pageable memory,
   staging against driver, 1 → 3 frames in flight:

   | Size, format | Staging | Driver |
   | --- | ---: | ---: |
   | 1920x1080 yuv422p10 HQ | 540 → 1026-1043 | 596 → 1472-1511 |
   | 3840x2160 yuv422p10 HQ | 178-180 → 241-256 | 259 → 413-429 |
   | 3840x2160 yuva444p10 4444 | 42 → 56 | 84-85 → 152-154 |

Fusing entropy decode and IDCT (item 11) was dropped: the IDCT is 0.06 ms.

## Results

FFmpeg decode, packets to frames, null output, fps:

| Case | `prores` SIMD | `prores_cuda` before | `prores_cuda` now |
| --- | ---: | ---: | ---: |
| 1080p HQ, noisy | 334.3 | 935.7 | 1548.4 |
| 1080p Proxy, noisy | 698.7 | 1500.0 | 2264.2 |
| 1080i HQ (TFF), noisy | 331.3 | 939.3 | 1605.4 |
| 1080p HQ, clean | 1818.2 | 1643.8 | 3478.3 |
| 2160p HQ, noisy | 40.9 | 142.5 | 166.4 |
| 2160p HQ, clean | 217.8 | 243.9 | 478.1 |
| 2160p 4444 + alpha, noisy | 20.0 | 33.4 | 37.2 |
| 2160p 4444 + alpha, clean | 114.5 | 100.5 | 185.8 |

With `GPU_BENCH_HUGETLB=1`:

| Case | `prores` SIMD | `prores_cuda` before | `prores_cuda` now |
| --- | ---: | ---: | ---: |
| 2160p HQ, noisy | 42.2 | 143.5 | 183.2 |
| 2160p HQ, clean | 258.1 | 262.0 | 493.8 |
| 2160p 4444 + alpha, noisy | 21.8 | 41.7 | 41.0 |
| 2160p 4444 + alpha, clean | 153.1 | 108.3 | 209.8 |

Library bench (noisy sources), decode one at a time; with 3 frames in
flight:

| Size, format | Pageable, before | Pageable, now | Page-locked, before | Page-locked, now |
| --- | ---: | ---: | ---: | ---: |
| 1920x1080 yuv422p10 HQ | 421.0 | 594.7; 1488.4 | 545.0 | 701.7; 1459.2 |
| 3840x2160 yuv422p10 HQ | 160.6 | 269.4; 424.6 | 287.0 | 323.5; 291.6 |
| 3840x2160 yuva444p10 4444 | 41.0 | 85.5; 155.5 | 101.6 | 106.5; 104.4 |

## Observations

- The CUDA decoder is now ahead of FFmpeg's SIMD decoder in every case,
  clean sources included: 1.9x at clean 1080p, 2.2x at clean 2160p HQ, 1.4-1.6x
  at clean 4444 + alpha.
- At 2160p into page-locked memory, more frames in flight don't help: the
  PCIe transfer of the decoded frames (33-66 MB each) is the limit. Pageable
  output gains more, presumably because the driver's copy of one frame
  overlaps the GPU work of the others.
- Noisy 2160p 4444 + alpha stays at ~41 fps with huge pages (about 21 after
  the correction above). The GPU decodes the library's 4444 frame at 155 fps,
  so the limit was taken to be FFmpeg's handling of its 66 MB frames.
  **That conclusion does not hold:** the noisy frames are 268 Mbit of
  packet against the library's 120 Mbit, and an
  [nsys pass](2026-12-08-rtx4000ada-gpu-time.md) shows 30 ms of kernel time
  per frame, 64% of the wall time. (Later: with the
  [coefficients in L2-sized chunks](2026-12-08-rtx4000ada-decoder-latency.md)
  that kernel time is 7.6 ms, 17% of the wall time, and FFmpeg's own cost
  for the frame is the limit.)
- Each frame in flight costs a full set of decoder buffers on the GPU.
- Single runs.

## Noisy 4444 + alpha rerun

After clearing `/dev/shm`, `GPU_BENCH_CASES=4444a_2160` from `676a225` again,
in a fresh work directory with a fresh FFmpeg clone:
[default](2026-12-07-rtx4000ada-decoder-4444-report.txt) and
[`GPU_BENCH_HUGETLB=1`](2026-12-07-rtx4000ada-decoder-4444-hugetlb-report.txt).
All checks pass again, and the packets (2.0 GB) are identical to
`prores_ks` in both. Decode: `prores` SIMD 20.2 / 22.0 fps, `prores_cuda`
38.6 / 42.3 fps (default / huge pages), in line with the main runs.
