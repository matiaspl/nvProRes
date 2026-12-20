# nvProRes

An Apple ProRes encoder and decoder library with a CUDA backend and a CPU
reference backend. Include `<nvprores.h>` and link with `-lnvprores`.

The coding path is a port of FFmpeg's ProRes implementation: the `prores_ks`
encoder and the `prores` decoder. The architecture follows
[nvVMX](https://github.com/matiaspl/nvvmx):

- a C API
- a CPU reference and a CUDA backend behind one interface
- a test suite that requires the backends to agree byte for byte
- an FFmpeg wrapper patched in with `apply.sh`

Output is defined by the latest FFmpeg release, **9.1**, which is the oracle
for every test:

- **encoder:** packets are byte-identical to `prores_ks` for the same
  options, on both backends;
- **decoder:** samples are identical to FFmpeg's `prores` decoder with its C
  IDCT, on both backends.

```
 caller image (host or CUDA memory)
        |
   unpack to 10-bit planes ......... k_unpack       thread / sample unit
        |
   integer FDCT (jfdctint) ......... k_fdct         thread / 8x8 block
        |
   rate control
     estimate the profile's
     quantisers .................... k_est_planes   warp or thread /
                                                    (slice, plane, q)
     overquant search: nonzero
     levels per q .................. k_oq_hist      warp / (slice, plane)
     bounds, work list, estimates .. k_oq_bound,    thread / (slice, q),
                                     k_est_work     warp or thread /
                                                    (item, plane)
     per-row trellis ............... k_trellis_step thread / (MB row, q),
                                                    one launch per slice column
        |
   layout: exact slice sizes ....... k_slice_sizes  thread / slice
     sums per MB row ............... k_row_sizes    thread / MB row
     row offsets, frame/picture
     headers ....................... k_layout       one thread (walks rows)
        |
   Rice / Exp-Golomb + alpha runs,
   written into the final packet ... k_encode       warp / (slice, plane)
        |
 ProRes frame (host or CUDA memory)
```

## Status

| Item | State |
| --- | --- |
| Profiles Proxy, LT, Standard, HQ, 4444, 4444 XQ | done, `prores_ks`-identical |
| Rate control: bits per MB with trellis, or fixed qscale | done, `prores_ks`-identical |
| Alpha (8 and 16 bit), 4:4:4 and 4:2:2 | done |
| Interlaced (TFF/BFF), odd sizes | done |
| Input/output: planar 10/12-bit 4:2:2 and 4:4:4 (+alpha), P210, P216, V210, UYVY | done |
| Decode precision 10 or 12 bit | done (default 12 for 4:4:4 streams, 10 for 4:2:2) |
| Host or CUDA device memory for images and packets | done (packets in device memory for encode only) |
| FFmpeg wrapper (`prores_cuda` encoder and decoder) | done, see `ffmpeg/` |
| CUDA kernels on real hardware | verified on an RTX 4000 Ada (sm_89), see below |
| Encoder frames in flight (submit/retrieve, FFmpeg `-frames_in_flight`, CUDA frames incl. 4444 + alpha) | done, verified on an RTX 4000 Ada |
| Decoder frames in flight (submit/retrieve, FFmpeg `-frames_in_flight`) | done, verified on an RTX 4000 Ada |
| FFmpeg decoder output as CUDA frames (`-hwaccel cuda`), GPU-only transcode | done, verified on an RTX 4000 Ada |

### What has been verified, and how

On real hardware (2026-12-07, RTX 4000 Ada, sm_89, CUDA 13.1 via clang 22,
commit `676a225`, `tools/gpu_bench.sh`):
- `ctest` 2 of 2;
- `prores_gpu_tests verify` identical to the CPU backend in every case, run
  three ways (CUDA graphs, no graphs, a 4 KB starting packet buffer), with
  encode and decode frames in flight;
- FFmpeg parity through the CUDA backend 25 of 25;
- `ffmpeg/test_wrapper.sh` 19 of 19;
- every FFmpeg encode in the benchmark byte-identical to `prores_ks`.

Details and speed are in [Performance](#performance).

CUDA code is verified on a GPU only: run `tools/gpu_bench.sh` on the GPU
host to check a change, a new GPU or a new toolchain. (A CPU emulation of the
CUDA runtime was used before a GPU was available; it was removed once one
was.)

### Performance

Point-in-time measurements, each tied to a commit and a machine:

- [2026-12-06, RTX 4000 Ada, FFmpeg 9.1](docs/benchmarks/2026-12-06-rtx4000ada.md):
  the first GPU run
- [2026-12-06, RTX 4000 Ada, GPU rate control](docs/benchmarks/2026-12-06-rtx4000ada-rate-control.md):
  the same machine after the rate-control rework
- [2026-12-06, RTX 4000 Ada, frames in flight](docs/benchmarks/2026-12-06-rtx4000ada-frames-in-flight.md):
  encoder frames in flight, threaded staging, CUDA frames (4444 + alpha
  included). Library encode 1.9-2.6x faster; through FFmpeg, 1080p HQ
  reaches 187-210 fps from host frames and 243 fps from CUDA frames
- [2026-12-06, RTX 4000 Ada, CUDA frames](docs/benchmarks/2026-12-06-rtx4000ada-hwupload.md):
  CUDA frames at 88-103% of FFmpeg's own hwupload rate (1080p HQ
  595-637 fps); with packets handed over without a copy, noisy 2160p
  4444 + alpha too (65-68 of 68-70 fps over 300 frames)
- [2026-12-07, RTX 4000 Ada, host frames](docs/benchmarks/2026-12-07-rtx4000ada-host-frames.md):
  pageable images copied by the CUDA driver instead of the library's
  staging; host frames through FFmpeg 1080p HQ 274 → 380-420 fps (short
  runs; see the long runs below)
- [2026-12-07, RTX 4000 Ada, decoder](docs/benchmarks/2026-12-07-rtx4000ada-decoder.md):
  faster bit reader, frames in flight and the driver's copy for decoding;
  FFmpeg decode of clean 1080p HQ about 2.1x faster (the page's FFmpeg
  decode figures are 2-4x too high; see the long runs below)
- [2026-12-07, RTX 4000 Ada, warp coding](docs/benchmarks/2026-12-07-rtx4000ada-warp-coding.md):
  entropy coding and rate estimation by a warp per slice plane; GPU time
  per 1080p HQ frame 3.04-3.57 → 1.30-1.41 ms, library 1080p HQ encode
  700-719 → 906-943 fps (3 in flight), 271-309 → 542-649 fps one at a time
- [2026-12-07, RTX 4000 Ada, overquant histogram](docs/benchmarks/2026-12-07-rtx4000ada-oq-histogram.md):
  overquant bounds from a per-plane histogram of nonzero levels; GPU time
  per 1080p HQ frame 1.30-1.41 → 0.89-1.08 ms, library one at a time
  542-649 → 600-730 fps
- [2026-12-07, RTX 4000 Ada, warp alpha](docs/benchmarks/2026-12-07-rtx4000ada-warp-alpha.md):
  alpha estimated and coded by a warp per slice; GPU time per 2160p
  4444 + alpha frame 2.93 → 2.11 ms (`testsrc2`), 7.58 → 5.92 ms (noise
  in every plane); library 2160p 4444 one at a time 134 → 171 fps
- [2026-12-07, RTX 4000 Ada, overquant skipping](docs/benchmarks/2026-12-07-rtx4000ada-oq-skip.md):
  overquant estimates above a slice's first fit skipped; GPU time per
  1080p HQ clean frame 0.894 → 0.722 ms; library 1080p HQ 3 in flight
  952-970 → 1017-1033 fps (page-locked), 2160p synthetic 2-3% slower
- [2026-12-07, RTX 4000 Ada, long runs](docs/benchmarks/2026-12-07-rtx4000ada-long-runs.md):
  `gpu_bench.sh` loops the source (10x at 1080p) and counts decoded frames
  correctly; host frames through FFmpeg reach 72-86% of FFmpeg alone at
  1080p (518-696 fps), decode of clean 1080p HQ 1105 fps (`prores` SIMD:
  505); page-locking FFmpeg's frame buffers is unsafe
- [2026-12-08, RTX 4000 Ada, GPU time](docs/benchmarks/2026-12-08-rtx4000ada-gpu-time.md):
  `gpu_bench.sh` reports kernel and copy time per frame from an `nsys` pass
  next to the wall time; through FFmpeg the encoder is host-bound in every
  case (kernels 5-65% of wall time) and the decoder GPU-bound at 1080p
  (93-123%)
- [2026-12-08, RTX 4000 Ada, decoder latency](docs/benchmarks/2026-12-08-rtx4000ada-decoder-latency.md):
  entropy decode of a noisy 1080p HQ frame 714 → 410 µs, and 2160p frames
  decoded in chunks that fit the L2 cache; FFmpeg decode 1080p noisy
  731 → 907 fps, noisy 2160p HQ 100 → 195 fps, no case GPU-bound any more
- [2026-12-13, RTX 4000 Ada, 4K](docs/benchmarks/2026-12-13-rtx4000ada-4k.md):
  10-bit planar frames copied to and from the codec's planes without
  conversion kernels, a large frame's decoder chunks on two lanes, and the
  FFmpeg decoder's CUDA-frame output; library 2160p HQ encode 3 in flight
  286-317 → 311-343 fps, FFmpeg decode to CUDA frames about 2x host frames,
  GPU-only 2160p HQ transcode 159-250 fps; 1080p unchanged or faster
- [2026-12-13, RTX 4000 Ada, overquant search](docs/benchmarks/2026-12-13-rtx4000ada-rate-bounds.md):
  a level-aware lower bound and a window in the first overquant pass;
  GPU-only 2160p HQ transcode 176 → 185 fps noisy, 291 → 307 fps clean,
  library 1080p encode 3 in flight 1061 → 1176-1188 fps; packets unchanged
- [2026-12-13, RTX 4000 Ada, `main` after both](docs/benchmarks/2026-12-13-rtx4000ada-main.md):
  full `gpu_bench.sh` run of `1c43f2a` (the tables below), and why huge
  pages slow 1080p uploads: glibc then returns freed frame memory to the
  kernel and faults it in again every frame (1,329 faults per frame
  against 9)
- [2026-12-19, RTX 4000 Ada, decoder coded order](docs/benchmarks/2026-12-19-rtx4000ada-decoder-coded-order.md):
  decoder coefficients stored in coded order, in whole 16-byte groups and
  without clearing, so whole 2160p frames decode side by side instead of
  in L2-sized chunks; FFmpeg decode of noisy 2160p HQ into CUDA frames
  466-504 → 688-694 fps, library noisy 2160p 4444 decode 3 in flight
  204 → 385 fps; clean 1080p one frame at a time 4.5% slower

Latest results: a [full `gpu_bench.sh` run](docs/benchmarks/2026-12-13-rtx4000ada-main.md)
of `1c43f2a`, RTX 4000 Ada, FFmpeg 9.1 on 4 vCPUs (AMD EPYC 9474F), raw
frames read from `/dev/shm` and looped (4,800 frames at 1080p, 600 at
2160p HQ, 300 at 2160p 4444), null output, frames per second. Encode
packets are byte-identical to `prores_ks` in every case. `prores_cuda` runs
at its defaults: 3 frames in flight for host frames, 8 for CUDA frames
(`-vf format=<source format>,hwupload`), 3 for decoding. Each run includes
creating the CUDA context (0.2-0.3 s).

| Case | FFmpeg alone | Encode: `prores_ks` | CUDA, host frames | CUDA, CUDA frames | FFmpeg + upload alone | Decode: `prores` SIMD | CUDA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1080p HQ, clean | 716 | 15.8 | 616 | 640 | 657 | 506 | 1237 |
| 1080p HQ, noisy | 802 | 1.0 | 558 | 768 | 752 | 85.9 | 782 |
| 1080p Proxy, noisy | 829 | 1.1 | 636 | 713 | 715 | 183 | 1152 |
| 1080i HQ (TFF), noisy | 761 | 1.0 | 596 | 716 | 681 | 86.1 | 746 |
| 2160p HQ, clean | 87.9 | 4.1 | 89.3 | 67.8 | 69.1 | 133 | 352 |
| 2160p HQ, noisy | 97.8 | 0.3 | 76.2 | 71.8 | 70.5 | 21.4 | 171 |
| 2160p 4444 + alpha, clean | 22.8 | 3.6 | 21.6 | 21.0 | 22.2 | 81.8 | 173 |
| 2160p 4444 + alpha, noisy | 24.4 | 2.4 | 21.6 | 21.6 | 22.3 | 10.7 ¹ | 21.9 ¹ |

¹ Decoded from 30 frames' packets, looped (the whole source's do not fit
in the host's `/dev/shm`).

"Noisy" sources (`noise=alls=8`) send most slices into the overquant search,
where `prores_ks` drops to 0.3-1.1 fps at HQ and Proxy; CUDA encodes them
about 250-600x faster.
FFmpeg's own rate (the "FFmpeg alone" column) varies by about ±10% between
runs on this shared host, and every encode here is held near it.
At 2160p, without huge pages, FFmpeg itself cannot deliver more frames: its
raw-frame path (page faults on each new 33-66 MB frame, plan item 30) caps
every encode near the "FFmpeg alone" column, and uploading first only adds
work there. With `GLIBC_TUNABLES=glibc.malloc.hugetlb=1`
(`GPU_BENCH_HUGETLB=1`), which lifts that cap but slows 1080p uploads 2.3x,
so it is not the default (why: plan item 30):

| Case | FFmpeg alone | CUDA, host frames | CUDA, CUDA frames | FFmpeg + upload alone | Decode: `prores` SIMD ² | CUDA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2160p HQ, clean | 181 | 143 | 150 | 150 | 137 | 355 |
| 2160p HQ, noisy | 183 | 116 | 165 | 159 | 21.5 | 178 |
| 2160p 4444 + alpha, clean | 71.8 | 64.7 | 65.7 | 67.6 | 86.9 | 178 |
| 2160p 4444 + alpha, noisy | 70.5 | 59.2 | 62.0 | 63.4 | 12.1 ¹ | 50.7 ¹ |

² From the 2026-12-07 run: this run skipped the CPU codecs
(`GPU_BENCH_SKIP_CPU=1`), which nvProRes does not change.

Through FFmpeg, CUDA frames run at FFmpeg's own upload rate. Host frames
reach 63-90% of FFmpeg alone where FFmpeg is not the limit: the copy to the
GPU runs on FFmpeg's encoder thread (see [FFmpeg](#ffmpeg)). Through the C
API the GPU does more (60 frames from memory, 30 at 4444, 3 frames in
flight, pageable / page-locked host memory):

| Size, format | Encode | Decode |
| --- | ---: | ---: |
| 1920x1080 yuv422p10 HQ | 1092 / 1147 fps | 1473 / 2621 fps |
| 3840x2160 yuv422p10 HQ | 366 / 348 fps | 399 / 659 fps |
| 3840x2160 yuva444p10 4444 | 169 / 278 fps | 164 / 249 fps |

Encode figures copy each packet out; handing the packet buffer over
(`nvprores_encode_retrieve_buffer`) is up to 25% faster at 4444.

## Build

Requirements: CMake 3.18+, a C++17 compiler, and for CUDA either nvcc or
clang++ with a CUDA toolkit.

```sh
# CUDA with nvcc (default when CMake finds a CUDA compiler)
cmake -S . -B build -DNVPRORES_CUDA_ARCH="75;86;89"
cmake --build build -j
ctest --test-dir build --output-on-failure

# CUDA with clang++ (toolkits without nvcc, or nvcc that rejects the host gcc)
cmake -S . -B build -DNVPRORES_CUDA_CLANG=ON -DNVPRORES_CUDA_PATH=/usr/local/cuda

# CPU only
cmake -S . -B build -DNVPRORES_WITH_CUDA=OFF

cmake --install build --prefix /usr/local     # library, header, nvprores.pc, prorescli
```

When no CUDA device is present at run time, `NVPRORES_BACKEND_AUTO` falls back
to the CPU. Requesting `NVPRORES_BACKEND_CUDA` explicitly returns
`NVPRORES_ERR_NO_DEVICE`.

Options:

| Option | Default | |
| --- | --- | --- |
| `NVPRORES_WITH_CUDA` | ON | build the CUDA backend if a CUDA compiler is found |
| `NVPRORES_CUDA_ARCH` | `75;86;89` | GPU architectures |
| `NVPRORES_CUDA_CLANG` / `NVPRORES_CUDA_PATH` | OFF | compile `.cu` with clang++ against this toolkit |
| `NVPRORES_WITH_TESTS` | ON | tests and `prorescli` |

## API

```c
#include <nvprores.h>

NvProResEncodeParams p;
nvprores_encode_params_default(&p);
p.width = 1920;
p.height = 1080;
p.profile = NVPRORES_PROFILE_HQ;          /* or AUTO: 4444 for 4:4:4/alpha input */
p.interlace = NVPRORES_PROGRESSIVE;
p.backend = NVPRORES_BACKEND_AUTO;        /* CUDA if present, else CPU */

int err;
NvProResEncoder* enc = nvprores_encoder_create(&p, NVPRORES_FMT_V210, &err);

NvProResImage img;
nvprores_image_fill(&img, NVPRORES_FMT_V210, 1920, 1080, frame_bytes, NVPRORES_MEMORY_HOST);

size_t cap = nvprores_encoder_max_frame_size(enc), size;
uint8_t* pkt = malloc(cap);
err = nvprores_encode(enc, &img, pkt, cap, &size);

NvProResDecoder* dec = nvprores_decoder_create(NVPRORES_BACKEND_AUTO, 0, 0, &err);
NvProResFrameInfo info;
nvprores_probe(pkt, size, &info);         /* size, chroma, interlace, alpha, colours */
err = nvprores_decode(dec, pkt, size, &out_img);
```

- `img.memory = NVPRORES_MEMORY_DEVICE` passes a CUDA device image, with no
  host copy.
- `nvprores_encode_to_device` writes the packet into device memory.
- `nvprores_device_alloc`, `nvprores_device_copy` and `nvprores_device_free`
  are convenience wrappers, so you need not link cudart yourself.
- `nvprores_host_alloc` / `nvprores_host_free` give page-locked host memory.
  Pass host images and packets in such memory with `NVPRORES_MEMORY_HOST`
  and the CUDA backend transfers them by DMA directly. Memory from
  `cudaHostAlloc` or `cudaHostRegister` works the same way. Ordinary host
  memory still works, but costs an extra CPU copy (images to encode and
  decoded images are staged by the CUDA driver; packets to decode by the
  library).
- `nvprores_host_register` / `nvprores_host_unregister` page-lock memory you
  already own, such as a pool of frame buffers, without linking cudart.
  Registering costs about as much as one copy, so it pays for buffers used
  for many frames. Unregister before the memory is freed: CUDA keeps the
  old pages locked, and if the address is reused for new memory, transfers
  from it silently read the old pages. For that reason the FFmpeg encoder
  does not register FFmpeg's frame buffers, whose lifetime it cannot see.

`nvprores_encode` and `nvprores_decode` are synchronous: the packet or
picture is complete when they return. To keep several frames in flight, set
`queue_depth` (1-8) and use the encoder's submit/retrieve calls:

```c
p.queue_depth = 3;
NvProResEncoder* enc = nvprores_encoder_create(&p, NVPRORES_FMT_YUV422P10, &err);
for (each frame) {
    if (nvprores_encode_pending(enc) == 3) {              /* queue full */
        NvProResPacket pk;
        err = nvprores_encode_retrieve(enc, 1, &pk);      /* oldest frame, blocking */
        write(pk.data, pk.size);                          /* valid until the next call */
    }
    err = nvprores_encode_submit(enc, &img, frame_ctx);   /* returns before the GPU is done */
}
while (nvprores_encode_pending(enc)) { /* retrieve the rest */ }
```

- Packets come back in submission order; `pk.opaque` is the value given to
  submit. An image must stay valid until its packet is retrieved.
- `retrieve` with `wait = 0` returns `NVPRORES_ERR_AGAIN` while the oldest
  frame is not finished.
- `nvprores_encode_retrieve_buffer` hands the packet's memory over instead,
  so it need not be copied: it stays valid until
  `nvprores_packet_buffer_release` (from any thread, also after the encoder
  is destroyed) and ends in `NVPRORES_PACKET_PADDING` zero bytes. The CUDA
  backend gives away the page-locked buffer the GPU wrote and reuses
  released ones; the FFmpeg encoder wraps it in the `AVPacket`.
- The CUDA backend overlaps the host copy of one frame with the GPU work of
  the others. Each frame in flight has its own set of GPU and page-locked
  buffers (made the first time it is needed), so memory grows with
  `queue_depth`. The CPU backend encodes during submit.
- For device images produced on another CUDA stream,
  `nvprores_encoder_set_input_stream` makes the encoder wait for that
  stream on the GPU. `nvprores_device_of_pointer` tells which device owns a
  pointer.

The decoder has the same pattern: `nvprores_decoder_set_queue_depth` (1-8,
while nothing is queued), then `nvprores_decode_submit(dec, pkt, size,
&out_img, opaque)`, `nvprores_decode_retrieve(dec, wait, &opaque)` and
`nvprores_decode_pending`.

- Frames come back in submission order, each into the image given to its
  submit. The packet and the image must stay valid until the frame is
  retrieved; give each frame in flight its own image.
- `retrieve` returns the frame's own result (`NVPRORES_ERR_SLICE_ERRORS`
  for damaged slices, which keep what an earlier frame left there), and
  `nvprores_decode` is refused while frames are queued.
- The CUDA decoder has one slot per frame in flight (stream, buffers,
  graph). Its entropy decoder runs one thread per slice plane, which leaves
  most of the GPU idle for a single frame, so 1080p decodes about 2.4x
  faster with 3 in flight. A decoded image in ordinary host memory is
  copied by the driver during `retrieve`. The CPU backend decodes during
  submit.

An encoder or decoder object must not be used from two threads at once.
Separate objects are independent.

`nvprores_decode` returns `NVPRORES_ERR_SLICE_ERRORS` when the picture was
produced but some slices were damaged. Both backends treat damaged slices the
same way.

## Command line

```sh
prorescli encode -i in.yuv -s 1920x1080 -pix yuv422p10 -profile hq -o out.mov
prorescli encode -i in.v210 -s 1920x1080 -pix v210 -interlace tff -backend cuda -o out.mov
prorescli decode -i frames.prores -pix yuv422p10 -o out.yuv
prorescli probe  -i frames.prores
```

`.mov` output is a minimal QuickTime file with the right FourCC and field
information. Any other extension gets raw concatenated frames.

## FFmpeg

```sh
./ffmpeg/apply.sh /path/to/ffmpeg
cd /path/to/ffmpeg
PKG_CONFIG_PATH=/usr/local/lib/pkgconfig ./configure --enable-libnvprores ...
make

ffmpeg -i in.mov -c:v prores_cuda -profile:v hq out.mov
ffmpeg -c:v prores_cuda -i in.mov -f rawvideo out.yuv
```

- `prores_cuda` uses FFmpeg's existing `AV_CODEC_ID_PRORES`, so mov and mxf
  work unchanged.
- It is registered after the native codecs, so FFmpeg picks it only when
  asked for.
- Encoder options match `prores_ks`: `profile`, `mbs_per_slice`,
  `bits_per_mb`, `quant_mat`, `alpha_bits`, `vendor`, and `-q:v` for a fixed
  quantiser. `-flags +ildct` enables interlacing, with field order taken from
  each frame.
- Both codecs run on a CUDA device and add `gpu` (the device index).
  Without a device they fail to open: FFmpeg's own `prores_ks` and
  `prores` are the CPU codecs, and the comparison that matters. The
  library's CPU backend stays as the tests' reference, but FFmpeg does not
  offer it.
- The encoder keeps `-frames_in_flight` frames in the library at once, so its
  packets come out that many frames late (`AV_CODEC_CAP_DELAY`). The default
  is 8 for CUDA frames, whose encode needs several frames at once to keep
  the GPU busy, and 3 for host frames, which are limited by the copy to the
  GPU on FFmpeg's encoder thread. Each frame costs GPU memory: about 30 MB
  at 1080p HQ, 130 MB at 2160p 4444 + alpha.
- The decoder also has `-frames_in_flight` (1-8, default 3): frames come out
  that many packets late, and the GPU decodes them together.
- Host frames are copied to the GPU on FFmpeg's encoder thread. From a host
  source it is usually faster to upload first (`-vf format=<source
  format>,hwupload` as below), which moves that copy to FFmpeg's filter
  thread: 1080p 621-751 fps against 518-696 (RTX 4000 Ada, 4 vCPUs). Not
  when FFmpeg's own reading is the limit, as for 2160p raw video without
  huge pages: there host frames ran at 87-92 fps and uploaded frames at
  68-69.
- With an FFmpeg built with CUDA (`ffnvcodec`), the encoder also takes CUDA
  frames, for example from `hwupload` or NVDEC, and encodes them where they
  are. They must be in the primary CUDA context, so upload with `hwupload`
  and `-filter_hw_device` (`hwupload_cuda` makes a context of its own, and
  takes only a few formats). Name the upload format, and make it the
  source's own where possible, since a conversion costs a swscale pass on
  the CPU: `yuv422p10le`, `yuv444p10le` or `yuva444p10le` (4444 with alpha).
  Left to itself FFmpeg may pick yuv422p16, which the encoder does not
  take. p210 is accepted too (exact for 10-bit samples, e.g. from NVDEC);
  so is p216, but FFmpeg's conversion to it changes the 10-bit values, so
  the packets need not match `prores_ks`.

  ```sh
  ffmpeg -init_hw_device cuda=cu:0,primary_ctx=1 -filter_hw_device cu \
         -i in.mov -vf format=yuv422p10le,hwupload -c:v prores_cuda out.mov
  ffmpeg -init_hw_device cuda=cu:0,primary_ctx=1 -filter_hw_device cu \
         -i alpha.mov -vf format=yuva444p10le,hwupload -c:v prores_cuda -profile:v 4444 out.mov
  ```
- The decoder can leave frames on the GPU as CUDA frames, for a pipeline
  that goes on there (the encoder, CUDA filters). The device must be the
  primary context, as for the encoder; without `primary_ctx=1` the decoder
  warns and outputs host frames. The software format is the one host frames
  would have (yuv422p10, or yuv(a)444p12 for 4444). From host frames, the
  frame's copy to FFmpeg's buffer sets the pace at 2160p; CUDA frames skip
  it: clean 2160p HQ decode 311 → 682 fps, noisy 263 → 502, 1080p 946 → 1972
  (RTX 4000 Ada). A 4:2:2 transcode can then stay on the GPU, at the GPU's own
  pace (2160p HQ: 159-250 fps against 142-181 through host frames).
  4444 cannot yet: the decoder gives 12-bit frames as `prores` does, and the
  encoder takes 10-bit CUDA frames only (FFmpeg's 12 → 10-bit conversion
  dithers, which the GPU does not reproduce).

  ```sh
  ffmpeg -init_hw_device cuda=cu:0,primary_ctx=1 -hwaccel cuda -hwaccel_device cu \
         -hwaccel_output_format cuda -c:v prores_cuda -i in.mov \
         -c:v prores_cuda -profile:v hq out.mov
  ```
- The encoder accepts the pixel formats `prores_ks` accepts: yuv422p10,
  yuv444p10 and yuva444p10. FFmpeg therefore converts any other source the
  same way for both encoders. The C API takes 12-bit, P210/P216, V210 and
  UYVY directly.
- Colour tags behave as in 9.1. The encoder writes each frame's primaries,
  transfer and matrix codes unchanged. The decoder exports the header values
  unchanged.

```sh
ffmpeg/test_wrapper.sh /path/to/ffmpeg     # prores_cuda vs prores_ks / prores
```

On FFmpeg 9.1, `test_wrapper.sh` passes all 26 cases (2026-12-13, RTX 4000
Ada):
- 8-bit 4:2:0, 12-bit and RGB sources that FFmpeg converts first
- alpha with 8 or 16 bits, interlaced TFF and BFF
- fixed qscale, colour tags, vendor and quantiser matrix
- decoded samples, pixel format and colour tags matching `prores -cpuflags 0`
- 30 frames and one frame in flight, a field-order switch mid-stream
- CUDA frames: yuv422p10 at the default and one frame in flight, p210
  4:2:2, 4444 + alpha and interlaced 4444 XQ with 8-bit
  alpha
- decoding to CUDA frames: 4:2:2 progressive and interlaced, 4444 with and
  without alpha, one frame in flight, a GPU-only 4:2:2 transcode (packets as
  `prores_ks`'s from FFmpeg's own decode), and the host-frame fallback
  without the primary context

`apply.sh` also applies to FFmpeg master (December 2026).

## Tests

| Test | What it checks |
| --- | --- |
| `prores_tests` | API, parameter validation, round-trip quality for every profile, alpha, interlacing, format equivalence (the same picture via P210, V210 and 12-bit input gives the same stream), fixed-qscale headers, thread-count independence, damaged and truncated packets |
| `prores_gpu_tests verify` / `bench` | CUDA backend against the CPU backend on a real GPU (exits 77 without one): packets, decoded samples in five layouts and both precisions, device-memory paths, damaged streams; and throughput |
| `ffmpeg_parity` | 25 cases against FFmpeg: encode byte-identical to `prores_ks`, decode identical to `prores`, and FFmpeg decodes our `.mov` identically |

`tests/ffmpeg_parity.sh` uses `$FFMPEG` (default: `ffmpeg` in `PATH`).

- **FFmpeg 9.1:** every case, every comparison strict. This is the
  reference.
- **Git builds and later releases:** strict, except that the `colour_raw`
  case is skipped. After 9.1, FFmpeg maps colour codes that ProRes does not
  define (BT.470M, FCC and so on) to "unspecified". This library, like 9.1,
  writes them as given.
- **Older releases:** these wrote different frame-header fields: version 0,
  a `0x40` alpha nibble, and the luma matrix in place of Proxy's chroma
  matrix. They also used other alpha rate control and other field heights
  for odd interlaced frames. Against them the header comparison is lenient
  and the affected cases are skipped. FFmpeg 6.1: 17 pass, 8 skipped.

FFmpeg's reference decode runs with `-cpuflags 0`. FFmpeg's x86 SIMD ProRes
IDCT is not bit-exact with its own C IDCT when int16 intermediates saturate,
which happens on noisy 10-bit content. This library reproduces the C version.

## Design notes

- **One source of truth.** The integer arithmetic lives in host/device
  headers that both backends compile, so the backends cannot drift apart:
  - `src/pr_core.h`: FDCT, IDCT, VLC, alpha coding, rate estimators
  - `src/pr_slice.h`: edge emulation, trellis, slice headers
  - `src/pr_formats.h`: pixel packing

  The FFmpeg behaviours that matter for bit-exactness are kept on purpose:
  - unsigned wrap-around in jfdctint
  - int16 truncation in dequantisation and IDCT
  - the IDCT's DC-only row shortcut
  - `prores_ks`'s double count of block 1's error in `estimate_dcs`
  - its overquant fallback to q = 128
- **Exact sizes before coding.** `prores_ks`'s size estimate, aligned to a
  byte, is the exact size of the coded plane. The GPU therefore lays out the
  whole frame (slice sizes, offsets, index tables) before entropy coding.
  Every (slice, plane) is then coded straight into its final place in the
  packet, with no compaction pass and no second write.
- **One output per thread, or per warp.** Most kernels give each thread
  one output (a sample unit, an 8x8 block, a trellis node), so its
  arithmetic is exactly the CPU's. Entropy coding and rate estimation of a
  slice plane use a whole warp instead (`src/cuda/pr_warp.cuh`): 32 lanes
  take 32 consecutive coefficients in coding order, and the coder's context
  (the run since the last nonzero level, that level's run and size, the DC
  codebook) comes from a ballot and shuffles. Each codeword is still the one
  `pr_core.h` computes (`vlc_codeword`, checked against `encode_vlc` by
  `prores_tests`). Coded bits collect in a per-warp ring of 32-bit words in
  shared memory and go to the packet a word at a time. Alpha's run coder
  works the same way over the slice's samples in row order: a ballot of
  the samples that differ from their predecessor gives every run
  (`alpha_diff_code` and `alpha_run_code`, checked against
  `put_alpha_diff` and `put_alpha_run`).
- **Cheap paths.** Quantiser division is a
  multiply by an exact 32-bit reciprocal (`QDiv` in `pr_core.h`, checked
  against the hardware divide for every divisor up to 2^15 and every
  16-bit numerator by `prores_tests`). This also speeds up the CPU backend.
  Kernels index with 32-bit arithmetic and 2-D grids, so there is no 64-bit
  division. Read-only data goes through `__ldg`. 8x8 blocks move as 16-byte
  vector loads and stores, and plane rows are padded to 128 bytes on the
  GPU so that is the common case. The decoder clears coefficients with
  `cudaMemsetAsync` instead of per-thread loops.
- **One host wait per frame.** The encoder learns the frame size on the
  device, and a copy kernel moves exactly that many bytes to the caller's
  buffer (device memory or mapped page-locked host memory). There is no
  round trip between layout and entropy coding. A second wait happens only
  when the device packet buffer is too small: it grows, and the frame is
  coded again. Images in ordinary (pageable) memory, to encode or decoded,
  are copied by the CUDA driver, which stages them faster than the
  library's own staging did; packets to decode go through page-locked
  staging in chunks, so the CPU copy of one chunk overlaps the DMA of the
  next.
- **Rate control, measured on hardware.** `prores_ks` walks the quantisers
  above the profile's range (overquant) one by one until a slice fits its
  budget, and when none fits it stops at 128. Profiled on an RTX 4000 Ada,
  that serial walk was 95-98% of GPU encode time, even on clean `testsrc2`,
  where a few slices take it. The GPU now reproduces the walk's result
  (the lowest quantiser that fits, or 128 with the values of 127 and 128)
  without walking:
  - every (slice, plane, quantiser) estimate is its own thread;
  - a lower bound rules quantisers out without estimating them: the exact
    DC bits plus 3 bits per nonzero AC coefficient (run code, level code
    and sign take at least a bit each). A coefficient is nonzero exactly
    when its magnitude reaches the quantiser, so the bound needs no
    division. Nonzero counts only fall as the quantiser grows, so one bound
    at the top of a pass can rule out the whole pass;
  - the quantisers that survive go to a work list, so warps run only real
    estimates;
  - two passes, the first 16 quantisers and then the rest, so slices that
    fit early skip most of the work while each frame pays the latency of a
    serial estimate only twice.
  `prores_tests` checks the bounds against the estimates, and the
  `noise_*` cases of `prores_gpu_tests verify` drive slices all the way to
  128.
- **Coefficients in scan order on the GPU.** The coder walks one
  coefficient position across every block of a slice, so the GPU stores a
  slice's coefficients position-major (`ScanMajor` in `pr_core.h`) and
  reads 8 blocks with one 16-byte load. The CPU keeps FFmpeg's block order;
  `prores_tests` checks that both layouts give identical estimates and
  bitstreams. Codebook lookups are packed constants: a `switch` becomes a
  table in global memory on the GPU, one dependent load per coefficient.
- **Trellis by columns.** The per-row quantiser trellis depends only on the
  previous slice column, so it runs as one launch per column with a thread
  per (row, quantiser) instead of one thread per row.
- **CUDA graphs.** The fixed part of each frame is recorded once as a CUDA
  graph and replayed. For the encoder that is FDCT through entropy coding;
  for the decoder it is clearing, tables, entropy decoding, IDCT, alpha and
  packing into the staging image. A change of parameters or buffers
  records it again. Set `NVPRORES_CUDA_GRAPHS=0` to launch kernels directly.
- **Warp or thread per estimate.** A warp finishes one plane estimate many
  times sooner than a thread, but issues about twice the instructions.
  With few estimates (1080p, short overquant lists) the GPU is mostly idle
  and the warp wins; with enough to fill it (2160p's profile range, long
  lists) the thread does. The switch is at half the GPU's resident
  threads, measured on an RTX 4000 Ada; `NVPRORES_CUDA_SERIAL_THREADS`
  overrides it (threads of per-thread estimates, all planes). Overquant
  work lists switch at twice that: their warps skip what cannot matter.
- **Skipping overquant estimates.** prores_ks takes the first quantiser
  above the profile's range whose estimate fits the slice, so any estimate
  above a slice's first fit is wasted. The work list puts every 8th
  quantiser first, then the rest in rising order. Warps take tasks from a
  counter in that order. The last of an item's three planes to finish
  checks the fit, and a task above a known fit is skipped. Which estimates
  are skipped depends on timing, but only estimates that cannot matter are
  skipped, so the packets do not change.
- **Decoder entropy latency.** One thread decodes a slice plane, so the
  kernel takes as long as the slowest slice's serial chain of codewords:
  the next input word is loaded as soon as the last is taken, both forms
  of a codeword (exp-Golomb, Rice) are computed and one selected instead
  of a branch the lanes of a warp take differently, and a coefficient's
  sign is taken with its level. Noisy 1080p HQ 714 → 410 µs per frame
  ([benchmark](docs/benchmarks/2026-12-08-rtx4000ada-decoder-latency.md)).
  Decoding the slices longest first was measured and does not help.
- **Decoder coefficients in coded order.** The GPU's entropy decoder
  stores scan position i of block b at `i * blocks + b`, the position it
  is counting, so a thread writes its plane from front to back, 8
  coefficients to a 16-byte store. Groups with no coefficient are not
  written; a mask of written groups (a 64-bit word per octet of blocks)
  tells the IDCT, which reads zero for the rest, so the buffer is never
  cleared. Stored block by block (the CPU decoder's layout), each 2-byte
  store hit another sector, and once several frames' coefficients outgrew
  the L2 cache they went to DRAM as partial sectors: 2160p had to be
  decoded in L2-sized chunks, each costing a full entropy decode. Now
  whole frames in flight decode side by side: noisy 2160p HQ into CUDA
  frames 466-504 → 688-694 fps. `NVPRORES_CUDA_DECODE_CHUNK_SLICES` still
  splits frames by hand.
- **Known performance limits**, from the hardware profile:
  - the overquant and profile-range estimates (`k_est_work`,
    `k_est_planes`) are still most of a frame's GPU time (1080p HQ:
    0.46-0.70 ms of 0.72-1.11 ms); where nothing can be skipped (noisy
    content goes to q = 127 and 128) each costs a full plane walk;
  - row offsets are a single-thread prefix sum over macroblock rows;
  - entropy decode is one thread per slice plane (0.41 ms of a noisy 1080p
    frame, 0.45 ms of a clean one, against 0.06 ms for the IDCT): the kernel
    takes as long as its slowest slice's chain of codewords, about 70
    instructions each with 21 of 32 lanes active. Frames in flight hide it,
    but one frame at a time is latency-bound;
  - the alpha decoder is one thread per slice, and with the DCT planes
    faster it is much of a noisy 4444 + alpha frame's decode;
  - synchronous calls (`nvprores_encode`, `nvprores_decode`) wait for
    their frame, so consecutive frames overlap only through
    submit/retrieve.

## Licence

LGPL-2.1-or-later (see `LICENSE` and `NOTICE`). The codec is a derivative of
FFmpeg's LGPL code. This differs from nvVMX, which is MIT.

Apple ProRes is a trademark of Apple Inc. This project is not affiliated with
Apple.
