# Benchmark: RTX 4000 Ada, 2026-12-06, FFmpeg CUDA frames (hwupload)

Follow-up to the [frames-in-flight run](2026-12-06-rtx4000ada-frames-in-flight.md):
does `prores_cuda` fed with CUDA frames keep pace with FFmpeg's own
`hwupload`? It does now, in every case but noisy 2160p 4444 + alpha.

Two clean runs of `tools/gpu_bench.sh` from one commit (`f646625`), each in
a fresh work directory with a fresh FFmpeg n9.1 clone; same machine and
setup as the earlier note:

- [default](2026-12-06-rtx4000ada-hwupload-report.txt): all checks, every
  case.
- [`GPU_BENCH_HUGETLB=1`](2026-12-06-rtx4000ada-hwupload-hugetlb-report.txt):
  the four 2160p cases with `GLIBC_TUNABLES=glibc.malloc.hugetlb=1`.

Checks: ctest 2/2, `prores_gpu_tests verify` (graphs, no graphs, 4 KB
starting packet) all identical, CUDA parity 25/25, `test_wrapper.sh` 19/19
(new: yuv422p10 CUDA frames at the default and at one frame in flight).
Every FFmpeg encode row's packets are byte-identical to `prores_ks`.

## What was wrong

Measured on the `8c01953` build:

1. **Too few frames in flight.** With 3 frames, CUDA frames waited ~0.6 ms
   per frame in `retrieve`: at 1080p one frame does not fill the GPU, and
   the input is already on it, so nothing else hides the wait. 1080p
   (960 frames, 3 runs each): 495-612 fps at 3, 702-982 at 6, 742-1001 at
   8. The wrapper now defaults to 8 for CUDA frames and keeps 3 for host
   frames (`-frames_in_flight 0`, the new default, picks between them).
   Each frame in flight costs ~30 MB of GPU memory at 1080p HQ and ~130 MB
   at 2160p 4444.
2. **A conversion before the upload.** The earlier bench and README used
   `format=p210le,hwupload` for 10-bit 4:2:2, a swscale pass on the CPU
   (305 fps at 1080p). `format=yuv422p10le,hwupload` uploads the planes as
   they are and gives the same packets.
3. **FFmpeg's raw-frame floor at 2160p** (plan item 30) is page faults:
   the rawvideo demuxer allocates 33-66 MB per frame and glibc maps each
   one anew. `glibc.malloc.hugetlb=1` lifts it 2-3x at 2160p but cuts 1080p
   `hwupload` from ~660 to ~245 fps (5 runs each, both stable), so the bench
   applies it only on request.
4. **Each slot regrew its packet buffer.** Noisy 2160p 4444 packets (~33
   MB) overflow the 4 MB starting buffer, and every slot grew and coded its
   frame twice on its own, so 8 frames in flight were slower than 2. Slots
   now grow to the largest size any slot has needed.

## FFmpeg 9.1 encode, frames per second

Raw frames from `/dev/shm`, null output, frames divided by wall time.
"Upload alone" is `-vf format=<source format>,hwupload -c:v
wrapped_avframe`, the most a CUDA-frames encode can reach in this pipeline.
"CUDA frames" is the same with `-c:v prores_cuda` at its default (8 in
flight); "host frames" is `prores_cuda` without the upload (3 in flight).
1080p cases: 480 frames; 2160p: 120 (HQ) and 60 (4444 + alpha).

| Case | FFmpeg alone | Upload alone | CUDA frames | Host frames | Host, 1 in flight |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1080p HQ, noisy | 774.2 | 700.7 | 636.6 | 251.8 | 189.5 |
| 1080p Proxy, noisy | 765.6 | 651.3 | 594.8 | 257.4 | 237.0 |
| 1080i HQ (TFF), noisy | 736.2 | 657.5 | 610.7 | 256.8 | 207.7 |
| 1080p HQ, clean | 719.6 | 665.7 | 625.8 | 270.9 | 215.1 |
| 2160p HQ, noisy | 85.0 | 65.1 | 63.1 | 55.5 | 69.1 |
| 2160p HQ, clean | 87.4 | 72.0 | 71.8 | 62.2 | 68.8 |
| 2160p 4444 + alpha, noisy | 21.8 | 23.0 | 15.0 | 13.4 | 13.2 |
| 2160p 4444 + alpha, clean | 23.2 | 22.7 | 23.5 | 20.3 | 20.6 |

With `GPU_BENCH_HUGETLB=1`, where FFmpeg's 2160p floor is no longer the
limit:

| Case | FFmpeg alone | Upload alone | CUDA frames | Host frames | Host, 1 in flight |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2160p HQ, noisy | 179.1 | 153.6 | 135.9 | 76.7 | 80.3 |
| 2160p HQ, clean | 165.3 | 145.1 | 141.5 | 76.1 | 88.9 |
| 2160p 4444 + alpha, noisy | 75.4 | 68.2 | 39.5 | 34.3 | 32.6 |
| 2160p 4444 + alpha, clean | 71.4 | 65.9 | 65.4 | 43.1 | 48.3 |

Before (frames-in-flight note, `p210le` upload, 3 in flight): 1080p CUDA
frames 243-255 fps, 2160p HQ 63-64, 2160p 4444 + alpha 15-25.

## Observations

- CUDA frames reach 88-103% of FFmpeg's upload alone in every case but
  noisy 4444 + alpha; at 1080p that is 2.5x the figure before.
- Noisy 2160p 4444 + alpha: 39.5 fps over 60 frames, 50-53 over 300
  (`-stream_loop 4`), against 67 for the upload alone. An `nsys` run shows
  little GPU time (copy-out 2.5 ms, unpack 0.7 ms per frame) and ~0.65 s
  of a 1.5 s run in `cudaHostAlloc`/`cudaFreeHost` while 8 slots set up
  41 MB packet buffers. In steady state the remaining ~5 ms per frame
  matches the wrapper's copy of each 33 MB packet into the `AVPacket`
  (plan item 31). This is an estimate from the 1080p copy cost, not
  measured directly.
- Host frames are bound by the copy into page-locked staging: 252-271 fps
  at 1080p against FFmpeg's 720-774. At 2160p, 3 frames in flight are
  slower than one (plan item 32).
- Library bench in the same run, 3 in flight: 1080p HQ 694-725 fps, 2160p
  HQ 283-297, 2160p 4444 + alpha 137-224.
- Single runs, as before; the 1080p hwupload spread over 5 repeated runs
  was 591-658 fps (CUDA frames) and 648-676 (upload alone).
