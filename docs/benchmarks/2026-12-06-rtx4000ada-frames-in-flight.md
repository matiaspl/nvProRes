# Benchmark: RTX 4000 Ada, 2026-12-06, frames in flight

A point-in-time record of optimisation-plan items 18-20 on the encoder
(several frames in flight, threaded staging copies, CUDA frames in the
FFmpeg wrapper), measured on the same machine as the
[rate-control run](2026-12-06-rtx4000ada-rate-control.md), whose figures are
the "before" below.

Two clean runs of `tools/gpu_bench.sh`, each from a fresh work directory, a
fresh FFmpeg n9.1 clone and one commit:

- [`b50c156`](2026-12-06-rtx4000ada-frames-in-flight-report.txt): all
  checks and cases. Its "CUDA frames" rows for the two 4444 + alpha cases
  are wrong: the script converted every case to p210 before the upload, so
  they measured a 4:2:2 encode without alpha. Fixed in `8c01953`.
- [`8c01953`](2026-12-06-rtx4000ada-alpha-report.txt): all checks, the
  library bench with a new 2160p 4444 + alpha row, and the two 4444 + alpha
  FFmpeg cases (`GPU_BENCH_CASES="4444a_2160 4444a_2160_clean"`).

Each figure comes from a single run; run-to-run spread was not measured
(plan item 25).

## Setup

RTX 4000 Ada (sm_89, driver 615.71.09), 4 vCPUs of an AMD EPYC 9474F,
Fedora 44, CUDA 13.1 with the kernels compiled by clang 22, FFmpeg n9.1 with
x86 SIMD, built with nv-codec-headers so CUDA frames work.

```sh
PKG_CONFIG_PATH=/path/to/nv-codec-headers/lib/pkgconfig \
GPU_BENCH_CMAKE_ARGS="-DNVPRORES_CUDA_CLANG=ON -DNVPRORES_CUDA_PATH=/usr/local/cuda" \
    tools/gpu_bench.sh /root/nvprores_<commit>/bench
```

## Correctness on the GPU

Both runs:

| Check | Result |
| --- | --- |
| `ctest` (the emulator tests are gone) | 2 of 2 passed |
| `prores_gpu_tests verify`, with graphs, without graphs, with a 4 KB starting packet buffer; now including submit/retrieve at depths 1-4, polled and blocking, host and device input | all cases identical |
| FFmpeg parity through the CUDA backend | 25 passed, 0 failed, 0 skipped |
| `ffmpeg/test_wrapper.sh`, cpu and cuda (`b50c156`: 15 cases; `8c01953`: 17, adding 4444 + alpha CUDA frames) | all passed |

Every FFmpeg encode row's packets are byte-identical to `prores_ks`.

## Library API (`prores_gpu_tests bench`)

60 frames (30 for 4444 + alpha) of the test suite's synthetic pattern,
encoded one at a time (`nvprores_encode`) and with 3 frames in flight
(`nvprores_encode_submit` / `_retrieve`, packets copied out).

| Size, format | Memory | Before | One at a time | 3 in flight |
| --- | --- | ---: | ---: | ---: |
| 1920x1080 yuv422p10 HQ | pageable | 249.8 | 268.0 | 703.7 |
| 1920x1080 yuv422p10 HQ | page-locked | 308.4 | 308.4 | 722.5 |
| 3840x2160 yuv422p10 HQ | pageable | 77.0 | 126.8 | 287.6 |
| 3840x2160 yuv422p10 HQ | page-locked | 157.1 | 156.9 | 298.3 |
| 3840x2160 yuva444p10 4444 | pageable | | 84.4 | 156.6 |
| 3840x2160 yuva444p10 4444 | page-locked | | 131.4 | 251.0 |

- Frames in flight multiply encode speed by 1.9-2.6x: the host copy and
  transfer of one frame overlap the kernels of the others.
- The threaded copy into page-locked staging (item 20) lifts one-at-a-time
  2160p pageable encode from 77 to 127 fps.
- 4444 + alpha at 2160p, about 15 MB per packet here, encodes at 157-251 fps
  in the library.

Decode is unchanged.

## FFmpeg 9.1 encode, frames per second

Raw frames from `/dev/shm`, null output, frames divided by wall time.
`prores_cuda` now keeps 3 frames in flight by default; "1 in flight" is
`-frames_in_flight 1`. "CUDA frames" uploads with
`-vf format=...,hwupload` into the primary context, and its time includes
the upload. 4444 + alpha rows are from `8c01953`, the rest from `b50c156`.

| Case | `prores_ks` | CUDA before | CUDA, 3 in flight | 1 in flight | CUDA frames |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1080p HQ, clean | 15.7 | 153.3 | 186.6 | 179.4 | 243.4 |
| 2160p HQ, clean | 4.0 | 55.5 | 55.6 | 59.9 | 62.7 |
| 2160p 4444 + alpha, clean | 3.6 | 18.9 | 19.8 | 21.3 | 24.6 |
| 1080p HQ, noisy | 1.0 | 128.8 | 210.2 | 161.3 | 243.9 |
| 1080p Proxy, noisy | 1.1 | 155.6 | 190.8 | 192.9 | 255.3 |
| 1080i HQ (TFF), noisy | 1.0 | 142.3 | 182.9 | 173.2 | 246.4 |
| 2160p HQ, noisy | 0.3 | 58.4 | 56.2 | 59.3 | 63.6 |
| 2160p 4444 + alpha, noisy | 2.4 | 11.7 | 12.5 | 13.1 | 14.8 |

Through FFmpeg the gains are much smaller than in the library, and at 2160p
there are none: FFmpeg itself sets the pace. Measured afterwards on the
same host and binary (`8c01953`), 60 frames of clean 2160p yuva444p10:

| FFmpeg command | Wall time | fps |
| --- | ---: | ---: |
| `-c:v wrapped_avframe -f null -` (read and pass the frames, no encode) | 2.43 s | 24.7 |
| `-c:v prores_cuda -profile:v 4444` | 2.61 s | 23.0 |
| `-c:v prores_cuda -profile:v 4444 -cpu_threads 4` | 2.64 s | 22.7 |
| `-frames:v 1 -c:v prores_cuda -profile:v 4444` (startup) | 0.27 s | |

Reading 66 MB raw frames and passing them through FFmpeg costs about 40 ms
per frame on these 4 vCPUs; the encoder adds about 3 ms. The rawvideo
benchmark therefore measures FFmpeg's input path at 2160p, not the encoder.
Real pipelines have their own source cost (a decoder, a compositor), and
CUDA frames that are already on the GPU skip the host path altogether.
`gpu_bench.sh` now prints this "FFmpeg alone" row for every case.

## Observations

- 1080p through FFmpeg: 3 frames in flight gives -1% (Proxy) to +30% over
  one at a time (most on noisy HQ, whose 3.3 MB packets make the GPU part longer);
  CUDA frames reach 243-255 fps in every 1080p case.
- 4444 + alpha is not GPU-bound anywhere measured: 157-251 fps in the
  library at 2160p, against FFmpeg's ~25 fps floor for raw 2160p
  yuva444p10. Profiling the alpha kernels (item 22) would not change the
  FFmpeg figures.
- `nvprores_encoder_create` with 3 slots and first-frame graph recording
  are part of the 0.27 s startup; with 30-frame cases that is up to a fifth
  of the measured time.
