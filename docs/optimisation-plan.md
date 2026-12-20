# Optimisation plan

The original plan came from the "Encode/decode CUDA optimization" session,
written from reading the code before any GPU was available. This revision
(2026-12-06) marks what is done and adds what the first two GPU runs on an
RTX 4000 Ada turned up
([first run](benchmarks/2026-12-06-rtx4000ada.md),
[rate control](benchmarks/2026-12-06-rtx4000ada-rate-control.md)).
Item numbers are the original's. Updated again for items 18-20 on the
encoder (branch `cuda-async-encode`,
[measured](benchmarks/2026-12-06-rtx4000ada-frames-in-flight.md)) and the
removal of the CUDA emulator.

The ground rule is unchanged: packets stay byte-identical to FFmpeg 9.1's
`prores_ks` and decoded samples identical to its C decoder. That rules out
tensor-core or floating-point DCTs.

The CPU backend is a go/no-go reference for testing the CUDA path, not a
product: it is not benchmarked or optimised here. Shared-code changes only
need to keep it correct.

Legend: **[x]** done, **[~]** partly done or done differently, **[-]** dropped, **[ ]** open.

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
8. [x] **Warp-cooperative entropy coding and estimation**
   ([measured](benchmarks/2026-12-07-rtx4000ada-warp-coding.md)). One warp
   per slice plane: 32 lanes take 32 consecutive coefficients in coding
   order, the context (pending run, previous run and level, DC codebook)
   comes from a ballot and shuffles (`src/cuda/pr_warp.cuh`). `k_encode`
   1.37-1.80 → 0.08-0.47 ms per frame. Estimates take the warp form only
   when there are too few to fill the GPU: per estimate, a warp issues
   about twice a thread's instructions, so at 2160p's profile range (73k
   estimates) the thread form stayed faster; the switch is at half the
   GPU's resident threads. GPU time per frame 1080p HQ 3.04 → 1.30 ms
   (clean), 3.57 → 1.41 (noisy); 2160p HQ 4.26 → 2.65, 4.81 → 3.37.
   Writing it exposed a race in buffer clearing (cudaMemset on the legacy
   stream against non-blocking slot streams), fixed with it.
9. [~] **Parallel overquant search.** Done without warps (PR #4): one thread
   per (slice, plane, quantiser) in two passes, a division-free lower bound
   that rules quantisers out, and a dense work list. Gives the same result
   as the serial walk. Item 8 would shorten each estimate inside it.
10. [~] **Parallel trellis.** Done without warps (PR #4): one launch per
    slice column, thread per (row, quantiser), tie-breaking preserved;
    0.39 → 0.03 ms at 1080p. Nothing more needed.
11. [-] **Fused decoder stages** (entropy decode into shared memory, IDCT
    across the block). Not worth it, from the profile (item 21): the IDCT
    takes 0.06 ms of a clean 1080p frame and the entropy decoder 0.6 ms,
    and the coefficient traffic fusion would save is a fraction of the
    first. The entropy decoder is latency-bound (one thread per slice
    plane), which frames in flight hide (item 18).
12. [x] **Faster bit reader.** On the GPU the reader refills whole aligned
    32-bit words (`__ldg`, `__byte_perm`) and keeps at least 33 bits, instead
    of one byte at a time; the CPU path is unchanged. Entropy decode of a
    clean 1080p frame 0.98 → 0.62 ms, FFmpeg decode 455 → 552 fps (`782ab81`).
    Staging the slice in shared memory was not needed: the loads are now
    few and aligned.
13. [x] **Encoder output in 32-bit words** in shared memory: a per-warp
    ring, flushed a word at a time with byte stores (a plane starts at any
    byte, and its neighbours belong to other warps). Done with item 8.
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
18. [~] **Several frames in flight**: done for the encoder. Library encode
    with 3 frames in flight is 1.9-2.6x one at a time (1080p HQ 704-723 fps,
    2160p HQ 288-298, 2160p 4444 + alpha 157-251).
    `nvprores_encode_submit` / `_retrieve` / `_pending` and
    `queue_depth` (1-8). The CUDA encoder has one slot per frame in flight
    (stream, graph, scratch, planes, packet and staging buffers; tables
    shared); slots are made on first use. Regrow-and-recode moved into
    retrieve. Streams are non-blocking, so FFmpeg's legacy-stream uploads
    cannot collide with graph capture. The FFmpeg encoder uses
    `receive_packet` with `-frames_in_flight` (default 3) and copies each
    packet once instead of twice; through FFmpeg the gain is up to +30% at
    1080p and nothing at 2160p, where FFmpeg's own input path sets the pace
    (see item 30). Decoder: done (`676a225`). `nvprores_decode_submit` /
    `_retrieve` / `_pending` and `nvprores_decoder_set_queue_depth`; one
    slot per frame in flight (stream, buffers, persistent planes, graph),
    synchronous decode uses slot 0, so damaged slices behave as before. The
    FFmpeg decoder uses `receive_frame` with `-frames_in_flight` (default
    3). Library decode to pageable memory with 3 in flight: 1080p ~1420-1510
    fps against ~590 one at a time.

## New items from the GPU runs

Host and FFmpeg wrapper:

19. [~] **FFmpeg wrapper memory.** The encoder takes `AV_PIX_FMT_CUDA` frames
    (hwupload, NVDEC) from device memory, 4444 + alpha included
    (yuva444p10); they must be in the primary context (`hwupload` with
    `-filter_hw_device`, not `hwupload_cuda`), and the encoder waits on
    their stream on the GPU (`nvprores_encoder_set_input_stream`). With 8
    frames in flight (the default for CUDA frames) the encoder keeps pace
    with FFmpeg's own `hwupload`: 595-637 fps at 1080p against 651-701
    for upload alone, and level at 2160p except noisy 4444 + alpha (items 31
    and 32; [hwupload benchmark](benchmarks/2026-12-06-rtx4000ada-hwupload.md)).
    With item 31, noisy 4444 + alpha is level too over longer runs.
    Not done, on purpose:
    `cudaHostRegister` on the encoder's input frames. Upstream pools own
    those buffers and free them without telling the encoder, so it cannot
    unregister them in time; item 20 covers pageable input instead.
    Decoder: no custom `get_buffer2`. FFmpeg's frames are pageable, and the
    driver's copy into them at retrieve already beats our own staging (item
    20), so page-locking them would gain little at the cost of the same
    ownership problem. Still open: decoding into CUDA frames
    (`hw_frames_ctx`), for pipelines that stay on the GPU.
20. [~] **Multi-threaded staging copies.** Done for the encoder, then
    superseded by item 32: the CUDA driver's own staging of pageable
    images is faster still, so the encoder's staging and thread pool are
    gone. The decoder's download now goes the same way: a pageable output
    image is copied by the driver at retrieve (a copy to pageable memory
    blocks the host until the stream is done). Against the library's
    staging, at 1 → 3 frames in flight: 1080p 540 → 1026-1043 became 596 →
    1472-1511 fps, 2160p HQ 178-180 → 241-256 became 259 → 413-429, 2160p
    4444 42 → 56 became 84-85 → 152-154.
21. [x] **Decode on clean sources** was level with FFmpeg's SIMD decoder.
    Profiled (`nsys --cuda-graph-trace=node`, clean 1080p HQ): the entropy
    decoder took 0.98 ms per frame and the IDCT 0.06 ms; one thread per
    slice plane leaves most of the GPU idle, so the decoder was
    latency-bound, not transfer-bound. Items 12, 18 and 20 for the decoder
    followed. Through FFmpeg, clean 1080p HQ decodes at 3478 fps against
    1644 before and 1818 for `prores` with SIMD
    ([decoder benchmark](benchmarks/2026-12-07-rtx4000ada-decoder.md)).
22. [~] **4444 + alpha at 2160p**: not GPU-bound. The library encodes it at
    137 fps (pageable) to 251 fps (page-locked) with 3 frames in flight.
    Through FFmpeg, clean 4444 + alpha from CUDA frames runs at FFmpeg's own
    upload rate (65 of 66 fps with huge pages); noisy 4444 + alpha is held
    back by its 33 MB packets (item 31), not by the kernels.

Benchmarking and tooling:

23. [x] `gpu_bench.sh`: check free space in `/dev/shm` first (the 2160p
    4444 noisy case failed on a full `/dev/shm`, again on 2026-12-07 with
    leftover files there) and clean up between cases. A run now deletes
    the scratch directory a killed run left behind, prints the free space,
    clears the raw and packet files of an earlier case that stopped early,
    and skips a case with a message when its source and the packets of its
    slow frames (about 5.7 GB for the noisy 2160p cases, 4.7 GB for 1080p)
    do not fit, instead of failing mid-case. Files of other users in
    `/dev/shm` are reported, not deleted. Tested on the GPU host with
    `/dev/shm` full (skipped with the sizes) and with a stale 300 MB file
    in the scratch directory (removed; the case ran).
24. [~] Report GPU kernel time per frame (an `nsys` pass) next to wall fps,
    so host-bound and GPU-bound cases are told apart in every report.
    Done for the FFmpeg cases of `gpu_bench.sh` (kernels, copies, and the
    kernels' share of the wall time, encode and decode). Through FFmpeg the
    encoder is host-bound everywhere (kernels 5-65% of wall time); the
    decoder is GPU-bound at 1080p and on noisy 2160p HQ (93-140%), and
    noisy 4444 decode is not simply FFmpeg-bound
    ([benchmark](benchmarks/2026-12-08-rtx4000ada-gpu-time.md)). Still open:
    the library bench, which runs many modes in one process.
25. [ ] Repeat the library bench and report the spread.
26. [~] Toolchain: nvcc 13.1 cannot build on Fedora 44 (gcc 16; gcc 15
    clashes with glibc 2.43 `rsqrt`). The clang path works and the README
    shows it; still open: CI that builds both paths.
27. [ ] Benchmark a second GPU class before tuning launch shapes to sm_89.
28. [x] Stale emulator comment in `CMakeLists.txt`: gone with the emulator.
29. [ ] Native Windows build (raised in the original session): MSVC lacks
    `__builtin_clz`, `__builtin_popcount` and `__attribute__((visibility))`,
    and the parity scripts are bash. WSL2 works without changes.
30. [ ] **FFmpeg's raw-frame floor.** On the 4-vCPU host FFmpeg needs about
    40 ms per 2160p yuva444p10 frame (66 MB) just to read and pass it
    (`-c:v wrapped_avframe`), so rawvideo benchmarks at 2160p measure FFmpeg,
    not the encoder. `gpu_bench.sh` now prints that floor per case. Use
    longer cases, a source closer to real use, or the library bench to
    judge the encoder. Most of that floor is page faults: FFmpeg's rawvideo
    demuxer allocates every frame afresh and glibc maps 33-66 MB blocks
    anew each time. `GLIBC_TUNABLES=glibc.malloc.hugetlb=1` lifts FFmpeg's
    2160p floor from 22 to 75 fps (yuva444p10) and from 85 to 179 fps
    (yuv422p10), but cuts 1080p hwupload from ~660 to ~245 fps, so
    `gpu_bench.sh` applies it only with `GPU_BENCH_HUGETLB=1`. The real fix
    is in FFmpeg (a buffer pool in the rawvideo demuxer), not here.
    Why 1080p loses (2026-12-13,
    [benchmark](benchmarks/2026-12-13-rtx4000ada-main.md)): with
    `hugetlb=1`, 1080p `hwupload` takes 1,329 page faults per frame against
    9, exactly as with `mmap_threshold` set (which turns off glibc's
    self-adjusting thresholds), so freed frame memory goes back to the
    kernel each frame. A large `trim_threshold` with `mmap_threshold`
    restores 1080p but does not help 2160p, and with `hugetlb=1` it is
    worse at both, so no glibc setting suits both sizes.
31. [x] **Zero-copy encoded packets.** `nvprores_encode_retrieve_buffer`
    hands the caller the page-locked buffer the GPU wrote (with
    `NVPRORES_PACKET_PADDING` zero bytes after it) until
    `nvprores_packet_buffer_release`; released buffers return to a pool
    shared by the encoder and its outstanding buffers, so release works
    from any thread and after the encoder is destroyed. The FFmpeg encoder
    wraps the buffer in the `AVPacket` (and dropped `AV_CODEC_CAP_DR1`).
    Noisy 2160p 4444 + alpha from CUDA frames over 300 frames: 50-53 →
    65-68 fps, against 68-70 for FFmpeg's upload alone. Still there: slots
    of a large-packet stream each allocate a ~41 MB page-locked buffer
    (24 ms each), a startup cost that 60-frame runs show.
32. [x] **Host frames through FFmpeg.** The encoder thread spent ~1 ms per
    1080p frame copying into page-locked staging, serialised with FFmpeg's
    reading by memory traffic; more copy threads did not help. Pageable
    images now go to `cudaMemcpy2DAsync` as they are, and the driver
    stages them faster: 1080p HQ 274 → 380-420 fps, 2160p HQ clean 60 →
    90 (FFmpeg alone: 93), library pageable rows up 3-24%. A library
    thread for the copy, so submit returns at once, was slower on 4 vCPUs
    (334-373 against 434-443 fps) and was not kept
    ([benchmark](benchmarks/2026-12-07-rtx4000ada-host-frames.md)). That
    run's "52-58% of FFmpeg alone" was mostly short runs paying 0.17-0.3 s
    of CUDA context creation: over 4,800 frames host frames reach 72-86%
    of FFmpeg alone at 1080p, and 72-88% at 2160p with huge pages
    ([long runs](benchmarks/2026-12-07-rtx4000ada-long-runs.md)). The rest
    is the copy on FFmpeg's encoder thread. Page-locking FFmpeg's frame
    buffers instead costs more than the copy per frame, and caching the
    registration of pooled buffers is unsafe: FFmpeg can free them
    unseen, and CUDA then copies stale pages from a reused address.

33. [x] **Decoder entropy latency.** The entropy kernel takes as long as
    its slowest slice's chain of codewords (one warp per scheduler, 14 of
    32 lanes active, about 90 instructions per coded coefficient), so it
    was shortened per codeword: the next input word is loaded as soon as
    the last is taken, both forms of a codeword are computed and one
    selected instead of a branch, and a coefficient's sign is taken with
    its level. Noisy 1080p HQ 714 → 410 µs a frame, clean 721 → 473.
    Decoding the slices longest first (review experiment 4) was measured
    and does not help: with every warp resident the longest slice sets the
    time wherever it sits, and packing long slices into full warps made
    clean 1080p 51% slower
    ([benchmark](benchmarks/2026-12-08-rtx4000ada-decoder-latency.md)).
34. [x] **Decoder coefficients in L2-sized chunks.** At 2160p the whole-frame
    coefficient buffers (33 MB each) of 3 frames in flight did not fit the
    L2 cache, the entropy decoder's 2-byte stores went to DRAM, and its
    0.83 ms took 6.4 ms; one frame in flight decoded faster than three.
    The frame is now decoded in the fewest equal chunks of slices whose
    buffers fit the cache, one buffer per slot serving every chunk (the
    slot's coefficient memory halves). FFmpeg decode of noisy 2160p HQ 165 →
    248 fps, noisy 4444 + alpha 28 → 35 fps; 1080p and the clean cases are
    unchanged or slightly faster. This also covers the "right-size the
    coefficient allocation" part of review experiment 3; copying the
    decoded planes out directly, without the pack kernel, is still open.
    Open: chunks run their entropy decoders one after the other, and
    overlapping them (two buffers) might recover the 1-2% clean 2160p lost.
    Superseded by item 35: frames are no longer split by default.
35. [x] **Decoder coefficients in coded order** (2026-12-19). The chunks
    of item 34 each paid a full entropy decode (latency-bound: 0.93 ms a
    chunk, 4-6 chunks a 2160p frame). The cause was the store pattern, not
    the buffer size: coefficients stored block by block hit a new sector
    with every 2-byte store. Now the GPU stores them in coded order (scan
    position i of block b at i * blocks + b), 8 to a 16-byte store,
    skips groups with no coefficient and records the written groups in a
    mask the IDCT reads (no memset). Whole frames in flight decode side by
    side. Library noisy 2160p HQ into device memory, 3 in flight, 706 →
    1152 fps; FFmpeg into CUDA frames 466-504 → 688-694; noisy 4444 + alpha
    204 → 385 (library); clean 1080p one frame at a time 4.5% slower
    ([benchmark](benchmarks/2026-12-19-rtx4000ada-decoder-coded-order.md)).
    Next for 4444 + alpha: the alpha decoder, one thread per slice.

## 4K encode and decode performance plan

Target sustained 3840×2160 throughput on the RTX 4000 Ada while preserving
encoded packet bytes and decoded pixels.

1. **Establish matched baselines.** Use identical clean and noisy clips for
   4:2:2 HQ and 4444 + alpha. Measure decode to host, encode from host,
   encode from existing CUDA frames, and end-to-end transcode with one and
   three frames in flight. Separate startup from steady state. Record median
   fps and spread across repeated runs, frame latency, kernel time, and
   host↔device bytes per frame. Measure raw-frame pass-through for host input.
2. **Expose CUDA output in the FFmpeg decoder.** Negotiate `AV_PIX_FMT_CUDA`
   for supported layouts, allocate from an FFmpeg hardware-frame pool, and
   pass device planes and pitches to `nvprores_decode_submit`. Retain each
   frame until retrieval. Feed the output directly to the CUDA encoder and
   trace the transcode to verify zero raw-frame downloads and re-uploads.
   In a separate correctness run, download and compare all planes, including
   alpha. The first milestone is an A/B transcode of identical noisy 4K
   4444 + alpha packets, reporting throughput and latency for both paths.
3. **Measure reusable host buffers.** For decode to RAM, test an FFmpeg
   page-locked output pool. For encode from RAM, compare rawvideo input with
   a producer that reuses buffers. Test Linux huge pages separately. Measure
   throughput, startup cost, and peak page-locked memory. The [library
   baseline](benchmarks/2026-12-08-rtx4000ada-decoder-latency-report.txt)
   with three frames in flight improved from 421 to 490 fps for HQ decode
   and from 169 to 214 fps for 4444 + alpha with page-locked memory.
4. **Reduce quantizer estimation work.** Evaluate several candidate
   quantizers in one pass over the coefficients. Profile `k_est_work` and
   end-to-end encode from device frames on noisy and synthetic 4K HQ, then
   check clean HQ and 4444 + alpha for regressions. Require byte-identical
   packets and a repeatable throughput improvement. The [kernel
   baseline](benchmarks/2026-12-07-rtx4000ada-oq-skip.md) is 0.53 ms/frame
   on noisy HQ and 1.32 ms/frame on synthetic HQ.

For transcode, start with steps 1 and 2. For a standalone encoder that
already receives CUDA frames, run step 4 immediately after step 1.

Status 2026-12-13 ([benchmark](benchmarks/2026-12-13-rtx4000ada-4k.md)):

- Step 1: done in that note (library and FFmpeg, base against new, one
  build each); still open: frame latency and host↔device bytes per frame.
- Step 2: done. The FFmpeg decoder outputs CUDA frames (`-hwaccel cuda`,
  primary context; host frames with a warning otherwise). Decode to CUDA
  frames is 1.9-2.2x host frames at 2160p HQ, and 2160p HQ transcodes on
  the GPU at 160-250 fps (142-181 through host frames). The 4444 + alpha
  milestone cannot be met as written. The decoder gives 12-bit frames, as
  `prores` does, and FFmpeg's 12 → 10-bit conversion before `prores_ks`
  dithers, so a GPU path for it would not match `prores_ks`.
- Step 3: not started.
- Step 4: partly done (items 8 and 9 below,
  [benchmark](benchmarks/2026-12-13-rtx4000ada-rate-bounds.md)). GPU-only
  2160p HQ transcode 176 → 185 fps noisy, 291 → 307 clean. Noisy 2160p
  still spends 2.8 of the encoder's 4.4 ms in estimates that cannot be
  skipped.

Also done:

5. [x] **Plane copies instead of conversion kernels.** 10-bit planar input
   goes straight into the encoder's planes (host or device). Planar output at
   the decode precision is copied straight from the decoder's planes, with no
   `k_unpack` / `k_pack` and no staging image. Library 2160p HQ encode with 3
   in flight 286-317 → 324-343 fps; 1080p level or faster.
   `NVPRORES_CUDA_DIRECT=0` turns it off.
6. [x] **Decoder chunks on two lanes** (item 34's open point). Two streams
   forked inside the graph, each with a buffer of half the chunk budget.
   Decode to CUDA frames: clean 2160p +10%, noisy +1-8%, 4444 +3-6%. Whole
   frames are unchanged. Clearing the coefficients in the IDCT instead of
   the memsets made it 43% slower and was dropped.
   `NVPRORES_CUDA_DECODE_LANES=1` turns it off.
7. [-] **Encoder L2 with frames in flight**: no problem. From 1 to 8 frames
   in flight the estimators gain 4-27%, the cost of sharing the GPU, not
   the decoder's 8x.
8. [x] **Level-aware overquant bound.** Each nonzero AC coefficient is
   charged the shortest codeword of its level (over every level codebook)
   instead of 1 bit, still from `k_oq_hist`'s one pass. `k_est_work` on
   clean 2160p HQ 0.82 → 0.60 ms, clean 1080p 0.33 → 0.26 ms.
9. [x] **Window in the first overquant pass.** On a list long enough for
   the per-thread form, a slice's first 8 listed quantisers are estimated
   first. The rest follow per warp, skipping above the fits found. Noisy
   2160p HQ `k_est_work` 2.04 → 1.72 ms. `NVPRORES_CUDA_OQ_WINDOW=0`
   turns it off. Tried and dropped: skipping all-zero coefficient groups,
   a branch-free coefficient step (+45%), fixed pass splits, and combined
   histogram atomics.

## Suggested order

1. Done: items 18-20 on the encoder (2026-12-06); CUDA frames at FFmpeg's
   upload rate (2026-12-06).
2. Done: item 8 (with 13) on the encoder (2026-12-07), then the overquant
   bounds from a histogram of each coefficient's last nonzero quantiser
   (2026-12-07, 0.38-0.58 → 0.03-0.11 ms per frame,
   [benchmark](benchmarks/2026-12-07-rtx4000ada-oq-histogram.md)), then
   alpha by a warp per slice (2026-12-07,
   [benchmark](benchmarks/2026-12-07-rtx4000ada-warp-alpha.md)), then
   skipping overquant estimates above each slice's first fit (2026-12-07,
   [benchmark](benchmarks/2026-12-07-rtx4000ada-oq-skip.md)). What remains
   is estimates that cannot be skipped. A cheaper estimate (a tighter
   bound, or several quantisers per coefficient walk) would be the next
   step. Tighter bound done 2026-12-13 (4K section, items 8 and 9); a
   bound on run codes is what remains of it.
3. Done: decoder profile, items 12 and 21, 18 and 20 for the decoder
   (2026-12-07); item 11 dropped.
4. Tooling items 23-25 in between; they are small.
5. Done: decoder entropy latency and coefficient chunks (items 33 and 34,
   2026-12-08). Through FFmpeg, decode is no longer GPU-bound in any case;
   noisy 4444 + alpha is held back by FFmpeg's cost for 66 MB frames (item
   30) and the rest by the pageable copy.
