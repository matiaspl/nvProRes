# Benchmark: RTX 4000 Ada, 2026-12-07, decoder (plan items 12, 18, 20, 21)

> **Correction, 2026-12-08.** The FFmpeg decode rates first published here
> (and in the README) were 4x too high at 1080p and 2x too high at 2160p and
> 4444. `tools/gpu_bench.sh` made the decoders' input from the first 120, 60
> or 30 frames (`prores_ks`'s share of the source), but divided the source's
> 480, 120 or 60 frames by the decode time. The tables below are corrected
> by that factor, from the wall times in the reports. The raw reports keep
> the original `fps` on the decode rows, which are wrong; their times are
> right. This applies to the decode rows of the
> [default](2026-12-07-rtx4000ada-decoder-report.txt),
> [huge pages](2026-12-07-rtx4000ada-decoder-hugetlb-report.txt) and
> [4444 rerun](2026-12-07-rtx4000ada-decoder-4444-report.txt) reports and of
> the [host frames](2026-12-07-rtx4000ada-host-frames-report.txt) ones, which
> supplied the "before" column. Encode rows, the library bench and the
> ratios between decoders are not affected. A corrected `prores` SIMD rate
> agrees with the [12-06 run](2026-12-06-rtx4000ada.md) (clean 1080p 454.6
> against 452.8). The runs last 0.1-3 s and include the CUDA start-up, so
> the CUDA rates are low, most of all at 1080p. The "455 → 552 fps" under
> item 1 below was measured separately and is not changed. None of these
> rows has been measured again with the corrected script.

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

FFmpeg decode, packets to frames, null output, fps (corrected, see above;
the rates first published were 4x these at 1080p and 2x at 2160p):

| Case | `prores` SIMD | `prores_cuda` before | `prores_cuda` now |
| --- | ---: | ---: | ---: |
| 1080p HQ, noisy | 83.6 | 233.9 | 387.1 |
| 1080p Proxy, noisy | 174.7 | 375.0 | 566.0 |
| 1080i HQ (TFF), noisy | 82.8 | 234.8 | 401.4 |
| 1080p HQ, clean | 454.6 | 410.9 | 869.6 |
| 2160p HQ, noisy | 20.4 | 71.2 | 83.2 |
| 2160p HQ, clean | 108.9 | 122.0 | 239.1 |
| 2160p 4444 + alpha, noisy | 10.0 | 16.7 | 18.6 |
| 2160p 4444 + alpha, clean | 57.2 | 50.2 | 92.9 |

With `GPU_BENCH_HUGETLB=1`:

| Case | `prores` SIMD | `prores_cuda` before | `prores_cuda` now |
| --- | ---: | ---: | ---: |
| 2160p HQ, noisy | 21.1 | 71.8 | 91.6 |
| 2160p HQ, clean | 129.1 | 131.0 | 246.9 |
| 2160p 4444 + alpha, noisy | 10.9 | 20.9 | 20.5 |
| 2160p 4444 + alpha, clean | 76.5 | 54.1 | 104.9 |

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
- Noisy 2160p 4444 + alpha stays at ~21 fps with huge pages. The GPU decodes
  it at 155 fps in the library, so the limit is likely FFmpeg's handling
  of its 66 MB frames (~1.4 GB/s), not the decoder.
- Each frame in flight costs a full set of decoder buffers on the GPU.
- Single runs.

## Noisy 4444 + alpha rerun

After clearing `/dev/shm`, `GPU_BENCH_CASES=4444a_2160` from `676a225` again,
in a fresh work directory with a fresh FFmpeg clone:
[default](2026-12-07-rtx4000ada-decoder-4444-report.txt) and
[`GPU_BENCH_HUGETLB=1`](2026-12-07-rtx4000ada-decoder-4444-hugetlb-report.txt).
All checks pass again, and the packets (2.0 GB) are identical to
`prores_ks` in both. Decode (corrected, see above): `prores` SIMD 10.1 /
11.0 fps, `prores_cuda` 19.3 / 21.1 fps (default / huge pages), in line with
the main runs. (First published as 20.2 / 22.0 and 38.6 / 42.3.)
