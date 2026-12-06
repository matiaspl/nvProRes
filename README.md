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
     quantisers .................... k_est_planes   thread / (slice, plane, q)
     overquant search: bounds,
     work list, estimates .......... k_oq_bound,    thread / (slice, q),
                                     k_est_work     (item, plane)
     per-row trellis ............... k_trellis_step thread / (MB row, q),
                                                    one launch per slice column
        |
   layout: exact slice sizes ....... k_slice_sizes  thread / slice
     sums per MB row ............... k_row_sizes    thread / MB row
     row offsets, frame/picture
     headers ....................... k_layout       one thread (walks rows)
        |
   Rice / Exp-Golomb + alpha runs,
   written into the final packet ... k_encode       thread / (slice, plane)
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

### What has been verified, and how

On real hardware (2026-12-06, RTX 4000 Ada, sm_89, CUDA 13.1 via clang 22):
`ctest` 6 of 6, `prores_gpu_tests verify` identical to the CPU backend in
every case, FFmpeg parity through the CUDA backend 25 of 25, and
`ffmpeg/test_wrapper.sh` 10 of 10 on both backends. Details and speed are in
[Performance](#performance).

Before that run, the CUDA backend was checked without a GPU in three ways:

1. The first version compiled with nvcc 13.5 and with clang 18 for sm_75,
   sm_86 and sm_89, with no register spills on sm_86. Since the performance
   changes (vector block I/O, parallel layout, pinned staging, CUDA graphs),
   the kernels have only been compiled for sm_86 by clang 18 against
   stand-in CUDA headers. The host backend has not been compiled against a
   real toolkit yet.
2. The kernels run on the CPU through `tests/cuda_emu`, a small emulation of
   the CUDA runtime. They are the same `.cu` file, compiled as C++, launched
   grid by grid. Streams are asynchronous as on hardware: queued work runs
   only when the host synchronises, so a missing wait shows up as wrong
   output. Page-locked memory, events and graph capture are emulated too.
3. Under the emulator, `prores_emu_tests verify` passes 17 cases (Proxy to
   4444 XQ, alpha, interlacing, all input formats, 1x1 to 3840x2160, damaged
   streams, device-memory and page-locked-memory paths) with packets and samples identical to the
   CPU backend. The FFmpeg parity suite (`ffmpeg_parity_cuda_emu`) passes 25
   of 25 cases against FFmpeg 9.1, and so does the FFmpeg wrapper's test
   (`ffmpeg/test_wrapper.sh`) with `-backend cuda`.

The emulator checks the logic, not GPU timing or memory behaviour. To check a
new GPU or toolchain, run `tools/gpu_bench.sh`.

### Performance

Point-in-time measurements, each tied to a commit and a machine:

- [2026-12-06, RTX 4000 Ada, FFmpeg 9.1](docs/benchmarks/2026-12-06-rtx4000ada.md):
  the first GPU run
- [2026-12-06, RTX 4000 Ada, GPU rate control](docs/benchmarks/2026-12-06-rtx4000ada-rate-control.md):
  the same machine after the rate-control rework

Summary of the later run, through FFmpeg 9.1 on 4 vCPUs, packets
byte-identical to `prores_ks` in every case:

| Clean `testsrc2` source | Encode: `prores_ks` / CUDA | Decode: `prores` SIMD / CUDA |
| --- | ---: | ---: |
| 1080p HQ | 15.7 / 153 fps | 449 / 412 fps |
| 2160p HQ | 4.1 / 55.5 fps | 105 / 124 fps |
| 2160p 4444 + alpha | 3.7 / 18.9 fps | 52 / 51 fps |

On heavily noisy sources, which send most slices into the overquant search,
`prores_ks` drops to 0.26-1.1 fps at 1080p and 2160p HQ and Proxy, while CUDA
encodes at 58-156 fps (125-224x). The 4444 + alpha cases are limited by host
copies of their large frames, not the GPU. Through the C API with page-locked
memory, the CUDA backend encodes 1080p HQ at 308 fps and 2160p HQ at 157 fps.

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
| `NVPRORES_CUDA_EMULATION` | ON | also build the CUDA backend on the CPU emulator (tests) |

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
  memory still works, but costs an extra CPU copy through internal
  page-locked staging.

Every call is synchronous: the packet or picture is complete when it returns.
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
- Both codecs add `backend` (auto/cpu/cuda), `gpu` and `cpu_threads`.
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

On FFmpeg 9.1, `test_wrapper.sh` passes all 10 cases on both backends:
- 8-bit 4:2:0, 12-bit and RGB sources that FFmpeg converts first
- alpha with 8 or 16 bits, interlaced TFF and BFF
- fixed qscale, colour tags, vendor and quantiser matrix
- decoded samples, pixel format and colour tags matching `prores -cpuflags 0`

`apply.sh` also applies to FFmpeg master (December 2026).

## Tests

| Test | What it checks |
| --- | --- |
| `prores_tests` | API, parameter validation, round-trip quality for every profile, alpha, interlacing, format equivalence (the same picture via P210, V210 and 12-bit input gives the same stream), fixed-qscale headers, thread-count independence, damaged and truncated packets |
| `prores_emu_tests verify --quick` | CUDA backend on the CPU emulator against the CPU backend: packets, decoded samples in five layouts and both precisions, device-memory paths, damaged streams |
| `prores_gpu_tests verify` / `bench` | the same on a real GPU (exits 77 without one), and throughput |
| `ffmpeg_parity` | 25 cases against FFmpeg: encode byte-identical to `prores_ks`, decode identical to `prores`, and FFmpeg decodes our `.mov` identically |
| `ffmpeg_parity_cuda_emu` | the same through the emulated CUDA backend |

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
- **Thread-independent kernels.** No kernel uses shared memory, barriers or
  warp intrinsics. Each thread owns one output, so its arithmetic is exactly
  the CPU's, and the emulator can run the kernels unchanged. This favours
  correctness over peak speed.
- **Cheap paths inside the per-thread model.** Quantiser division is a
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
  coded again. Host transfers of ordinary (pageable) memory go through
  page-locked staging in bands, so the CPU copy of one band overlaps the
  DMA of the next.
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
- **Known performance limits**, from the hardware profile:
  - entropy coding (`k_encode`) is one thread per slice plane, about
    1.5 ms of a 1080p frame and now the largest kernel;
  - a plane estimate is a serial walk over about 2,000 coefficients
    (roughly 0.35 ms on the RTX 4000 Ada), and each rate-control pass waits
    for its slowest one;
  - row offsets are a single-thread prefix sum over macroblock rows;
  - entropy decode is one thread per slice plane;
  - one frame at a time: each call waits for its frame, so the transfers
    and kernels of consecutive frames do not overlap.

## Licence

LGPL-2.1-or-later (see `LICENSE` and `NOTICE`). The codec is a derivative of
FFmpeg's LGPL code. This differs from nvVMX, which is MIT.

Apple ProRes is a trademark of Apple Inc. This project is not affiliated with
Apple.
