# Benchmark: RTX 4000 Ada, 2026-12-06, GPU rate control

A point-in-time record of the GPU rate-control rework, measured on the same
machine as the [first GPU run](2026-12-06-rtx4000ada.md) later the same day.
The "before" figures below are that run's. The raw output of
`tools/gpu_bench.sh` is in
[2026-12-06-rtx4000ada-rate-control-report.txt](2026-12-06-rtx4000ada-rate-control-report.txt).

## Setup

As in the first run: RTX 4000 Ada (sm_89, driver 615.71.09), 4 vCPUs of an
AMD EPYC 9474F, Fedora 44, CUDA 13.1 with the kernels compiled by clang 22
(`NVPRORES_CUDA_CLANG=ON`), FFmpeg n9.1 with x86 SIMD. Code: the commit that
adds this page.

```sh
GPU_BENCH_CMAKE_ARGS="-DNVPRORES_CUDA_CLANG=ON -DNVPRORES_CUDA_PATH=/usr/local/cuda" \
    tools/gpu_bench.sh /root/nvprores_opt_bench
```

The 2160p 4444 noisy case was rerun alone (`GPU_BENCH_CASES=4444a_2160`)
because `/dev/shm` was full during the full run; see the note in the raw
report.

## What changed

Profiling the first run with Nsight Systems showed `k_overquant`, the serial
`prores_ks` overquant search with one thread per slice, at 95-98% of GPU
encode time:

| `prorescli` HQ encode, GPU kernel time per frame | Before | After |
| --- | ---: | ---: |
| 1080p, clean `testsrc2` | 57.4 ms | 3.1 ms |
| 1080p, noisy | 173.9 ms | 3.4 ms |
| 2160p, noisy | 174.4 ms | 4.4 ms |

The noisy source (`noise=alls=8:allf=t` on 10-bit samples) is extreme: no
quantiser up to 127 brings a slice within its budget (at 1080p HQ a slice
still needs about 30,000 bits at q = 127 against a budget of 7,600), so the
serial walk always ran all 121 quantisers. Clean `testsrc2` also sends some
slices into the search.

The changes, each measured on this GPU:

1. Overquant estimates in parallel, one thread per (slice, plane,
   quantiser), in two passes.
2. A lower bound that rules quantisers out without estimating them, plus a
   work list so warps only run real estimates.
3. Coefficients stored in scan order on the GPU, and codebook lookups as
   packed constants instead of tables in global memory.
4. The trellis as one launch per slice column, thread per (row, quantiser):
   0.39 ms to 0.03 ms per 1080p frame, 1.15 ms to 0.06 ms at 2160p.

The README's design notes describe them. Output is unchanged: in every case
the packets are byte-identical to `prores_ks`.

## Correctness on the GPU

| Check | Result |
| --- | --- |
| `ctest` | 6 of 6 passed |
| `prores_gpu_tests verify` (GPU vs CPU backend, including two new white-noise cases that reach q = 128) | all cases identical |
| FFmpeg parity through the CUDA backend | 25 passed, 0 failed, 0 skipped |
| `ffmpeg/test_wrapper.sh`, cpu and cuda | 10 passed, 0 failed |

## FFmpeg 9.1 encode, frames per second

Method as in the first run: raw frames from `/dev/shm`, null output, frames
divided by FFmpeg's wall time. Ratios use the wall times in the raw reports.

| Case | `prores_ks` | CUDA before | CUDA after | after vs before | after vs `prores_ks` |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1080p HQ, clean | 15.7 | 16.2 | 153.3 | 9.5x | 9.8x |
| 2160p HQ, clean | 4.1 | 13.9 | 55.5 | 4.0x | 13.6x |
| 2160p 4444 + alpha, clean | 3.7 | 19.8 | 18.9 | 1.0x | 5.1x |
| 1080p HQ, noisy | 1.0 | 5.6 | 128.8 | 23x | 125x |
| 1080p Proxy, noisy | 1.1 | 5.6 | 155.6 | 28x | 137x |
| 1080i HQ (TFF), noisy | 1.0 | 5.7 | 142.3 | 25x | 138x |
| 2160p HQ, noisy | 0.26 | 5.2 | 58.4 | 11x | 224x |
| 2160p 4444 + alpha, noisy | 2.4 | 11.2 | 11.7 | 1.0x | 4.9x |

The 4444 + alpha cases did not move because they were not limited by the
GPU. At 2160p each frame carries 66 MB of pageable input, and on the noisy
source a 67 MB packet. Their GPU time is about 8 ms per frame, so host
copies on the 4 vCPUs set the pace.

Decode is unchanged (within run-to-run noise of the first run); see the
raw report.

## Library API (`prores_gpu_tests bench`)

HQ, `yuv422p10`, 60 frames of the test suite's synthetic pattern.

| Size | Memory | Encode before | Encode after | Decode after |
| --- | --- | ---: | ---: | ---: |
| 1920x1080 | pageable | 54.6 | 249.8 | 441.3 |
| 1920x1080 | page-locked | 58.4 | 308.4 | 543.2 |
| 3840x2160 | pageable | 44.9 | 77.0 | 176.2 |
| 3840x2160 | page-locked | 52.1 | 157.1 | 287.0 |

The 2160p pageable figure varies between runs (100 fps in an earlier run
the same evening): the CPU copy into page-locked staging sets it.

## Observations

- With rate control fixed, entropy coding (`k_encode`, one thread per slice
  plane) is the largest kernel at about 1.5 ms of a 1080p frame. Each plane
  estimate is a serial walk over about 2,000 coefficients (about 0.35 ms
  here), and each rate-control pass waits for its slowest one.
- Through FFmpeg, encode at 1080p is now host-bound as well: the GPU needs
  about 3.4 ms per frame, while FFmpeg delivers 129-155 fps.
- CPU backend (it shares the coder, whose coefficient loads and codebook
  lookups changed): 4-6% faster on the clean sources, 1-2% slower on the
  noisy ones. It still walks the overquant search serially, at 0.9 fps on
  noisy 1080p HQ.
