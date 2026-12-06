# Optimisation plan

The original plan came from the "Encode/decode CUDA optimization" session,
written from reading the code before any GPU was available. This revision
(2026-12-06) marks what is done and adds what the first two GPU runs on an
RTX 4000 Ada turned up
([first run](benchmarks/2026-12-06-rtx4000ada.md),
[rate control](benchmarks/2026-12-06-rtx4000ada-rate-control.md)).
Item numbers are the original's. Updated again for items 18-20 (branch
`cuda-async-encode`, not yet run on a GPU) and the removal of the CUDA
emulator.

The ground rule is unchanged: packets stay byte-identical to FFmpeg 9.1's
`prores_ks` and decoded samples identical to its C decoder. That rules out
tensor-core or floating-point DCTs.

The CPU backend is a go/no-go reference for testing the CUDA path, not a
product: it is not benchmarked or optimised here. Shared-code changes only
need to keep it correct.

Legend: **[x]** done, **[~]** partly done or done differently, **[ ]** open.

## What the hardware changed

The original plan expected entropy coding and estimation to dominate and put
warp-cooperative coding (item 8) first among the large items. The profile
showed something else: `k_overquant`, the serial overquant search, took
95-98% of GPU encode time, even on clean sources. Fixing it (PR #4) took GPU
time per HQ frame from 57-174 ms to 3.1-4.4 ms without shared memory or warp
intrinsics. After that:

- `k_encode` (~1.5 ms per 1080p frame) is the largest kernel, and each
  rate-control pass waits for a serial plane estimate (~0.35 ms).
  Nsight Compute shows `k_est_planes` at ~22% warps active.
- Through FFmpeg the encoder is now host-bound: the GPU needs ~3.4 ms per
  1080p frame while FFmpeg delivers 129-155 fps. 2160p 4444 + alpha did not
  speed up at all (66 MB pageable frames, ~8 ms of GPU time).

So item 8 remains the biggest kernel gain, but item 18 and the new host items
now matter more for end-to-end speed.

## Step 0: profile

- [x] Profile under Nsight Systems / Compute on a real GPU
      (`tools/gpu_bench.sh`, PR #3; profile in PR #4).

## Quick wins (PR #1, `fdf4815`)

1. [x] **No 64-bit division in index math.** 32-bit indices, 2-D grids;
   `k_fdct` runs all three planes in one launch.
2. [x] **Faster quantiser division.** `QDiv`: exact 32-bit reciprocal,
   checked exhaustively in `prores_tests`.
3. [~] **Parallel `k_layout`.** Slice sizes and per-row sums are parallel
   (`k_row_sizes`), but one thread still walks the macroblock rows (68 at
   1080p). A block-wide scan remains; small next to items 8 and 18.
4. [x] **Decoder zeroing** by `cudaMemsetAsync`; coefficient slots sized to
   the frame's largest slice.
5. [x] **Vectorised loads and stores** in `k_fdct` / `k_dec_idct`, rows
   padded to 128 bytes. The IDCT grid no longer runs idle chroma threads.
6. [x] **Read-only data** through `__ldg`; codebook lookups became packed
   constants in PR #4 (a `switch` had compiled to a table in global memory).

## Larger changes

7. [x] **Coefficients in coding order.** `ScanMajor` on the GPU (PR #4);
   the coder reads 8 blocks per 16-byte load. The CPU keeps block order.
   Item 8 may want a layout with one lane per coefficient; revisit with it.
8. [ ] **Warp-cooperative entropy coding and estimation**, one warp per
   slice plane (ballot/popc for runs, shuffle for the previous nonzero,
   warp scan for bit offsets). Now the top kernel item: it targets both
   `k_encode` (~1.5 ms) and the plane estimate (~0.35 ms per pass).
   Verified on the GPU only (see below).
9. [~] **Parallel overquant search.** Done without warps (PR #4): one thread
   per (slice, plane, quantiser) in two passes, a division-free lower bound
   that rules quantisers out, and a dense work list. Gives the same result
   as the serial walk. Item 8 would shorten each estimate inside it.
10. [~] **Parallel trellis.** Done without warps (PR #4): one launch per
    slice column, thread per (row, quantiser), tie-breaking preserved;
    0.39 → 0.03 ms at 1080p. Nothing more needed.
11. [ ] **Fused decoder stages** (entropy decode into shared memory, IDCT
    across the block). Saves ~37 MB of coefficient traffic per 1080p frame.
    The decoder has not been profiled yet; do that first.
12. [ ] **Faster bit reader** (stage the slice in shared memory, 32-bit
    words, `__byte_perm`, `__funnelshift_l`). Decoder, after a profile.
13. [ ] **Encoder output in 32-bit words** in shared memory, copied out
    coalesced. Goes with item 8.
14. [ ] **Keep coefficients in L2** (`cudaAccessPolicyWindow`). The RTX 4000
    Ada has a large L2; measure L2 hit rate in Nsight Compute before doing it.
    The two-pass overquant search re-reads coefficients less than the plan
    assumed.

**Emulator: removed.** `tests/cuda_emu` ran kernels one thread at a time and
had no `__syncthreads`, shared memory or warp intrinsics, so it could not
check items 8 and 11-13. With a GPU test host available it was removed;
CUDA code is verified by `tools/gpu_bench.sh` (`prores_gpu_tests verify`,
also with graphs off and with a tiny packet buffer, CUDA parity and the
wrapper test).

## Host-side pipeline

15. [x] **Page-locked memory**: `nvprores_host_alloc`, banded page-locked
    staging for pageable callers (`e56e047`).
16. [x] **One synchronisation per frame**: device-side size, copy kernel;
    regrow-and-recode only when the packet buffer is too small.
17. [x] **CUDA graphs** for the fixed part of each frame.
18. [~] **Several frames in flight**, encoder: written, not yet measured.
    `nvprores_encode_submit` / `_retrieve` / `_pending` and
    `queue_depth` (1-8). The CUDA encoder has one slot per frame in flight
    (stream, graph, scratch, planes, packet and staging buffers; tables
    shared); slots are made on first use. Regrow-and-recode moved into
    retrieve. The FFmpeg encoder uses `receive_packet` with
    `-frames_in_flight` (default 3) and copies each packet once instead of
    twice. Decoder: not started (its planes persist between frames for
    damaged slices, and its host-side layout is per decoder, so slots need
    their own design).

## New items from the GPU runs

Host and FFmpeg wrapper:

19. [~] **FFmpeg wrapper memory.** The encoder takes `AV_PIX_FMT_CUDA` frames
    (hwupload_cuda, NVDEC) from device memory; they must be in the primary
    context, and the encoder waits on their stream on the GPU
    (`nvprores_encoder_set_input_stream`). Not done, on purpose:
    `cudaHostRegister` on the encoder's input frames. Upstream pools own
    those buffers and free them without telling the encoder, so it cannot
    unregister them in time; item 20 covers pageable input instead. Still
    open: a custom `get_buffer2` in the decoder (with the decoder round).
20. [~] **Multi-threaded staging copies.** Written, not yet measured: each
    band of the copy into page-locked staging is split across a thread pool
    (`threads`, 0 = up to 8), still overlapping the DMA of the previous
    band. Encoder only; the decoder's download copy is still one thread.
    Baseline: pageable 2160p 77 fps vs 157 page-locked (100 fps in another
    run).
21. [ ] **Decode on clean sources** is level with FFmpeg's SIMD decoder and
    looks transfer-bound; profile it, then apply 18-20 to decode.
22. [ ] **4444 + alpha at 2160p**: profile once 18-20 are in; alpha coding
    has not been looked at.

Benchmarking and tooling:

23. [ ] `gpu_bench.sh`: check free space in `/dev/shm` first (the 2160p
    4444 noisy case failed on a full `/dev/shm`) and clean up between cases.
24. [ ] Report GPU kernel time per frame (an `nsys` pass) next to wall fps,
    so host-bound and GPU-bound cases are told apart in every report.
25. [ ] Repeat the library bench and report the spread.
26. [~] Toolchain: nvcc 13.1 cannot build on Fedora 44 (gcc 16; gcc 15
    clashes with glibc 2.43 `rsqrt`). The clang path works and the README
    shows it; still open: CI that builds both paths.
27. [ ] Benchmark a second GPU class before tuning launch shapes to sm_89.
28. [x] Stale emulator comment in `CMakeLists.txt`: gone with the emulator.
29. [ ] Native Windows build (raised in the original session): MSVC lacks
    `__builtin_clz`, `__builtin_popcount` and `__attribute__((visibility))`,
    and the parity scripts are bash. WSL2 works without changes.

## Suggested order

1. Item 18 with 19-20 on the encoder: written; run `gpu_bench.sh` and
   record the numbers.
2. Item 8 (with 13) on the encoder, verified on the GPU.
3. Profile the decoder, then 11-12 and 21.
4. Tooling items 23-25 in between; they are small.
