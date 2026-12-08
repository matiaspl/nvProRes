# Benchmark: RTX 4000 Ada, 2026-12-07, long runs and corrected decode figures

A point-in-time record. Same machine as the earlier runs: RTX 4000 Ada
(sm_89, driver 615.71.09), 4 vCPUs of an AMD EPYC 9474F, CUDA 13.1, FFmpeg
n9.1 with x86 SIMD. Source: commit `47cb5fa` (overquant skipping) with the
`tools/gpu_bench.sh` of the commit that adds this page.
Reports: [default](2026-12-07-rtx4000ada-long-runs-report.txt),
[`GPU_BENCH_HUGETLB=1`](2026-12-07-rtx4000ada-long-runs-hugetlb-report.txt)
(2160p cases), and a rerun of noisy 2160p 4444 + alpha with the decode
fixed ([default](2026-12-07-rtx4000ada-long-runs-4444-report.txt),
[huge pages](2026-12-07-rtx4000ada-long-runs-4444-hugetlb-report.txt)).
All checks pass (ctest 2/2, `verify` three ways, CUDA parity 25/25,
`test_wrapper.sh` 19/19), and every packet compared is identical to
`prores_ks`.

## What was wrong with the earlier figures

1. **Decode rates were too high.** From `fd15396` on, the bench decoded a
   file holding only the encode check's frames (120 at 1080p, 60 or 30 at
   2160p) but divided the case's full frame count (480, 120, 60) by the
   time. Every FFmpeg decode figure since then is 4x too high at 1080p and
   2x at 2160p, for FFmpeg's decoders as well as ours, so the ratios
   between them stand. The library bench was not affected.
2. **Encode runs were too short for a CUDA encoder.** A 480-frame 1080p run
   takes about 0.7 s, and creating the CUDA context takes 0.17-0.31 s
   before the first frame (`nvprores_encoder_create` itself: about 3 ms).
   FFmpeg alone pays none of it, so `prores_cuda` looked 20-30% slower than
   it runs. That is where most of the "host frames reach only 52-58% of
   FFmpeg alone" of plan item 32 came from.

The bench now:

- loops the source with `-stream_loop` for the speed runs: 4,800 frames at
  1080p, 600 at 2160p HQ, 300 at 2160p 4444, against 480 / 120 / 60 before;
- prints a startup line: one frame through FFmpeg alone and through
  `prores_cuda`;
- decodes `prores_cuda`'s packets of the whole source, looped the same way
  (C decoders: the source once), and counts the frames it decodes;
- falls back to `prores_ks`'s packets of the check frames when the whole
  source's packets do not fit in `/dev/shm` (noisy 2160p 4444: 4 GB of
  packets next to a 4 GB source on an 8 GB tmpfs).

## Encode through FFmpeg

Host frames at `prores_cuda`'s defaults (3 in flight), CUDA frames with
`-vf format=<source format>,hwupload` (8 in flight), fps.

| Case | FFmpeg alone | CUDA, host frames | FFmpeg + upload alone | CUDA, CUDA frames | `prores_ks` |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1080p HQ, noisy | 718 | 518 (72%) | 665 | 680 | 1.0 |
| 1080p Proxy, noisy | 747 | 594 (79%) | 651 | 621 | 1.1 |
| 1080i HQ (TFF), noisy | 687 | 584 (85%) | 638 | 666 | 1.0 |
| 1080p HQ, clean | 811 | 696 (86%) | 747 | 751 | 15.8 |
| 2160p HQ, noisy | 86.9 | 86.6 | 69.5 | 68.9 | 0.3 |
| 2160p HQ, clean | 91.5 | 92.2 | 68.1 | 68.3 | 4.1 |
| 2160p 4444 + alpha, noisy | 23.4 | 22.1 | 21.7 | 21.4 | 2.4 |
| 2160p 4444 + alpha, clean | 24.1 | 22.0 | 21.8 | 21.8 | 3.7 |

With `GPU_BENCH_HUGETLB=1` (`GLIBC_TUNABLES=glibc.malloc.hugetlb=1`):

| Case | FFmpeg alone | CUDA, host frames | FFmpeg + upload alone | CUDA, CUDA frames |
| --- | ---: | ---: | ---: | ---: |
| 2160p HQ, noisy | 196 | 140 (72%) | 164 | 172 |
| 2160p HQ, clean | 188 | 148 (79%) | 161 | 157 |
| 2160p 4444 + alpha, noisy | 75.7 | 60.8 (80%) | 66.6 | 66.3 |
| 2160p 4444 + alpha, clean | 76.7 | 67.3 (88%) | 71.1 | 70.7 |

- CUDA frames run at FFmpeg's own upload rate (95-104% of it) in every case.
- Without huge pages, FFmpeg's page faults on each new 2160p frame (plan
  item 30) cap everything; host frames then match FFmpeg alone, and are
  faster than uploading first, because `hwupload` adds a copy on a thread
  that is already the bottleneck.
- At 1080p, and at 2160p with huge pages, host frames reach 72-88% of
  FFmpeg alone; the rest is the driver's copy to the GPU on FFmpeg's
  encoder thread. Uploading first still wins there.
- Frames in flight matter most for host frames at 2160p with huge pages:
  one at a time 98.7-99.4 fps against 140-148 with 3 (HQ).

## Decode through FFmpeg

Packets to frames, null output, fps.

| Case | `prores` SIMD | `prores_cuda` | Ratio |
| --- | ---: | ---: | ---: |
| 1080p HQ, noisy | 85.6 | 723 | 8.4x |
| 1080p Proxy, noisy | 184 | 953 | 5.2x |
| 1080i HQ (TFF), noisy | 85.4 | 689 | 8.1x |
| 1080p HQ, clean | 505 | 1105 | 2.2x |
| 2160p HQ, noisy | 21.5 | 95.0 | 4.4x |
| 2160p HQ, clean | 132 | 343 | 2.6x |
| 2160p 4444 + alpha, noisy | 10.8 ¹ | 22.0 ¹ | 2.0x |
| 2160p 4444 + alpha, clean | 82.2 | 165 | 2.0x |

With huge pages: 2160p HQ noisy 21.5 / 99.6, clean 137 / 349, 4444 + alpha
clean 86.9 / 169, noisy 12.1 / 31.8 ¹. Decoder startup: 0.02-0.38 s for `prores_cuda`,
0.03-0.63 s for `prores`, largest for noisy 4444.

¹ From the rerun: `prores_ks`'s packets of 30 frames, looped to 150,
since the whole source's packets did not fit in `/dev/shm`. At 66 MB per
decoded frame FFmpeg's own handling of the frames is the likely limit; the
library bench decodes its 2160p 4444 pattern at 148 fps.

## Library API

Unchanged by the bench fix, and in line with the
[overquant skipping run](2026-12-07-rtx4000ada-oq-skip.md): 1080p HQ encode
1019-1065 fps with 3 in flight (pageable or page-locked), decode
1473-1526 fps; 2160p HQ encode 317-330 fps, decode 407 (pageable) /
512 (page-locked) fps.

## Host frames: copy or page-lock?

Measured on this host, outside the bench:

- FFmpeg's rawvideo demuxer thread runs at 97-99% CPU, almost all in the
  kernel: page faults from allocating every frame afresh (plan item 30).
  Faulting in an 8 MB 1080p frame costs about 2.8 ms; our copy of it
  0.41 ms.
- Page-locking a frame instead of copying it does not pay per frame:
  `cudaHostRegister` of 8 MB takes 0.56 ms and unregistering 0.18 ms.
- It would pay for buffers reused frame after frame (decoders' and
  filters' buffer pools), but the FFmpeg encoder cannot register those
  safely. Memory freed or unmapped while registered stays locked to its
  old pages: when the address is reused for new memory (`munmap` + `mmap`
  at the same address, or glibc `free` + `malloc` of the same size), CUDA
  still reports it page-locked and copies from it read the old pages,
  with no error. FFmpeg frees pooled buffers without telling the encoder
  (on a resolution change, for example), so it would encode stale
  pictures. Applications that own their buffer pools can register them,
  and unregister them before freeing.
