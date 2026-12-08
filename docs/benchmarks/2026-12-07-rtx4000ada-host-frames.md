# Benchmark: RTX 4000 Ada, 2026-12-07, host frames (plan item 32)

> **Correction.** These FFmpeg runs are short (480 frames at 1080p, under a
> second of encoding), and each `prores_cuda` run also pays 0.17-0.3 s of
> CUDA context creation that FFmpeg alone does not. That, not the copy,
> made most of the gap to FFmpeg alone: over 4,800 frames host frames reach
> 72-86% of FFmpeg alone at 1080p, and match it at 2160p without huge
> pages. See [long runs](2026-12-07-rtx4000ada-long-runs.md).

Plan item 32: through FFmpeg, `prores_cuda` fed ordinary host frames ran at
262-275 fps at 1080p, while FFmpeg alone reads the same frames at ~700 fps.
Same machine and setup as the [hwupload note](2026-12-06-rtx4000ada-hwupload.md).

Two clean runs of `tools/gpu_bench.sh` from `9df8796`, each from a fresh
work directory and a fresh FFmpeg n9.1 clone:
[default](2026-12-07-rtx4000ada-host-frames-report.txt) and
[`GPU_BENCH_HUGETLB=1`](2026-12-07-rtx4000ada-host-frames-hugetlb-report.txt)
(2160p cases). All checks pass (ctest 2/2, `verify` three ways, CUDA parity
25/25, `test_wrapper.sh` 19/19), and every packet matches `prores_ks`.
"Before" is the `a308f2e` run from the hwupload note.

## What the time went to

A timing build of the library (not committed), 1080p HQ through FFmpeg, 3
frames in flight, per frame:

| | Encoder thread in `submit` | of which copy into staging | Outside the library | fps |
| --- | ---: | ---: | ---: | ---: |
| Page-locked staging (before) | 1.1-1.3 ms | 0.9-1.0 ms | 1.5-1.8 ms | 297-321 |
| Driver's pageable copy (now) | 0.6 ms | | 1.0-1.2 ms | 429-474 |

`retrieve` hardly waited (under 0.3 ms), so the GPU was not the limit. More
copy threads (`cpu_threads` 1 to 8) changed nothing, and the time outside
the library (FFmpeg reading the next frame) grew with our copy. Both point
to memory traffic on this 4-vCPU machine rather than CPU time. The CUDA
driver's own staging of a `cudaMemcpy2DAsync` from pageable memory beats
ours (copy into page-locked memory in bands, by a thread pool, then DMA).
So the encoder now hands pageable images straight to the driver. Its
page-locked staging buffers and copy threads are gone, and `threads` /
`-cpu_threads` now only concern the CPU backend.

Also tried, not kept: handing the copy to a thread of the library's own,
so `submit` returns at once (the API already requires the image to stay
valid until retrieve). On these 4 vCPUs it was slower: 333-373 fps at
1080p with 3 frames in flight, against 434-443 without it, and 80-87 fps
against 90-94 at 2160p.

## Results

FFmpeg, host frames, `prores_cuda` defaults (3 in flight), fps:

| Case | FFmpeg alone | Before | Now | CUDA frames (`hwupload`) |
| --- | ---: | ---: | ---: | ---: |
| 1080p HQ, noisy | 722.9 | 274.1 | 380.3 | 618.6 |
| 1080p Proxy, noisy | 755.9 | 261.6 | 435.2 | 681.8 |
| 1080i HQ (TFF), noisy | 763.1 | 273.0 | 390.9 | 621.8 |
| 1080p HQ, clean | 727.3 | 274.6 | 419.6 | 598.5 |
| 2160p HQ, noisy | 89.6 | 61.9 | 63.5 | 74.0 |
| 2160p HQ, clean | 93.4 | 60.4 | 90.3 | 79.5 |
| 2160p 4444 + alpha, noisy | 23.7 | 20.3 | 21.0 | 22.0 |
| 2160p 4444 + alpha, clean | 22.4 | 20.7 | 21.2 | 23.5 |

With `GPU_BENCH_HUGETLB=1`:

| Case | FFmpeg alone | Before | Now | CUDA frames (`hwupload`) |
| --- | ---: | ---: | ---: | ---: |
| 2160p HQ, noisy | 177.3 | 79.1 | 91.8 | 148.1 |
| 2160p HQ, clean | 166.9 | 82.5 | 109.9 | 146.5 |
| 2160p 4444 + alpha, noisy | 75.9 | 39.2 | 47.6 | 56.8 |
| 2160p 4444 + alpha, clean | 74.1 | 45.7 | 54.2 | 68.0 |

Library bench, pageable host memory (one at a time; 3 in flight with
packets copied / handed over):

| Size, format | Before | Now |
| --- | ---: | ---: |
| 1920x1080 yuv422p10 HQ | 261.5; 686.9 / 706.7 | 270.4; 716.9 / 727.0 |
| 3840x2160 yuv422p10 HQ | 116.6; 269.7 / 283.3 | 132.5; 301.0 / 307.8 |
| 3840x2160 yuva444p10 4444 | 83.6; 141.8 / 172.9 | 96.0; 166.9 / 213.6 |

## Observations

- Host frames gain 39-66% at 1080p and up to 50% at 2160p, and the library
  is faster from pageable memory in every row.
- At 1080p host frames still reach only 52-58% of FFmpeg alone. The
  driver's copy runs on FFmpeg's encoder thread, in series with
  everything else that thread does. With `-vf format=<source
  format>,hwupload` FFmpeg does the same copy on its filter thread, and the
  same host source then encodes at 599-682 fps. For speed from a host
  source, upload it (see the README).
- 2160p 4444 + alpha stays at FFmpeg's own rate without huge pages.
- Single runs; the submit-thread comparison was 3 runs each.
