#!/bin/bash
# SPDX-License-Identifier: LGPL-2.1-or-later
#
# Build, test and benchmark nvProRes on a CUDA machine against FFmpeg's own
# ProRes codecs (prores_ks encoder, prores decoder), FFmpeg 9.1.
#
#   tools/gpu_bench.sh [workdir]        (default workdir: ./gpu_bench)
#
# Steps, each logged to $workdir/logs:
#   1. toolchain: system nvcc, or NVIDIA's CUDA 13 pip wheels in a venv
#   2. nvProRes (Release, CUDA for this GPU's architecture), installed into
#      $workdir/prefix
#   3. FFmpeg 9.1 with its x86 SIMD, plus the prores_cuda wrapper
#   4. correctness: ctest, prores_gpu_tests verify (real GPU vs CPU),
#      FFmpeg parity through the CUDA backend, ffmpeg/test_wrapper.sh
#   5. speed: library API (prores_gpu_tests bench) and, inside one FFmpeg
#      binary, prores_cuda against prores_ks / prores on the same frames,
#      with the GPU kernel time per frame of each case's prores_cuda encode
#      and decode (an nsys trace) next to the wall time per frame
# The summary is written to $workdir/report.txt.
#
# Needs: an NVIDIA driver, git, cmake >= 3.18, g++, make, nasm, pkg-config,
# python3. On Debian/Ubuntu, missing packages are installed with apt-get.
#
# GPU_BENCH_CMAKE_ARGS adds CMake options, e.g. "-DNVPRORES_CUDA_CLANG=ON
# -DNVPRORES_CUDA_PATH=/usr/local/cuda" where nvcc rejects the host gcc/glibc
# (Fedora 44: gcc 16 and glibc 2.43 against CUDA 13.1).
#
# GPU_BENCH_CASES="hq_1080 hq_1080_clean ..." runs only those FFmpeg cases;
# GPU_BENCH_SKIP_CHECKS=1 skips the correctness stage; GPU_BENCH_NO_NSYS=1
# skips the nsys passes (they also need `nsys`, from PATH or next to nvcc).
# GPU_BENCH_SKIP_CPU=1 skips the timed runs of the CPU codecs (prores_ks,
# FFmpeg's prores decoders, prores_cuda -backend cpu), which take most of a
# noisy case's time and do not change with nvProRes's CUDA code; the
# prores_ks encode that the packet check compares against still runs.
#
# GPU_BENCH_DRY=1 runs everything without a GPU (the CUDA rows then fail);
# it exists to test this script.
set -u
dry=${GPU_BENCH_DRY:-}
here=$(cd "$(dirname "$0")/.." && pwd)
work=$(mkdir -p "${1:-$PWD/gpu_bench}" && cd "${1:-$PWD/gpu_bench}" && pwd)
logs=$work/logs
report=$work/report.txt
mkdir -p "$logs"
: > "$report"
jobs=$(nproc)

say() { echo "$*" | tee -a "$report"; }
die() { say "ERROR: $*"; exit 1; }
run() {   # run LOGNAME cmd...  (output to log; returns the command's status)
    local log=$logs/$1.log
    shift
    "$@" > "$log" 2>&1
}

say "nvProRes GPU build/test/benchmark  $(date -u '+%Y-%m-%d %H:%M UTC')"
say "host: $(hostname)  cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ //') x $jobs threads"
say "source: $here ($(git -C "$here" rev-parse --short HEAD 2>/dev/null || echo 'not a git checkout'))"

# ------------------------------------------------------------- 1. toolchain
need=
for t in git cmake g++ make nasm pkg-config python3 curl; do command -v $t >/dev/null || need="$need $t"; done
if [ -n "$need" ]; then
    say "installing:$need"
    if command -v apt-get >/dev/null; then
        run apt-update apt-get update && run apt apt-get install -y $need python3-venv ||
            die "apt-get install failed, see $logs/apt.log"
    else
        die "missing tools:$need"
    fi
fi
if [ -n "$dry" ]; then
    gpu="(dry run), -, -, 8.6"; drv_cuda=130
else
    command -v nvidia-smi >/dev/null || die "nvidia-smi not found: no NVIDIA driver"
    gpu=$(nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader | head -1)
    [ -n "$gpu" ] || die "nvidia-smi lists no GPU"
    drv_cuda=$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9]*\)\.\([0-9]*\).*/\1\2/p' | head -1)
fi
say "gpu: $gpu"
cap=$(echo "$gpu" | awk -F', ' '{print $4}' | tr -d .)

nvcc=
if command -v nvcc >/dev/null; then nvcc=$(command -v nvcc)
elif [ -x /usr/local/cuda/bin/nvcc ]; then nvcc=/usr/local/cuda/bin/nvcc
fi
if [ -z "$nvcc" ]; then
    # NVIDIA publishes the CUDA 13 compiler, runtime and headers on PyPI.
    [ "${drv_cuda:-0}" -ge 130 ] ||
        die "no nvcc, and the driver supports CUDA ${drv_cuda:-?} (< 13.0) so the pip toolkit cannot be used; install a CUDA toolkit"
    if [ ! -x "$work/cuda/nvidia/cu13/bin/nvcc" ]; then
        say "toolkit: installing CUDA 13 from PyPI into $work/cuda"
        run venv python3 -m venv "$work/venv" || die "python3 -m venv failed (install python3-venv)"
        run pip "$work/venv/bin/pip" install --target "$work/cuda" \
            nvidia-cuda-nvcc nvidia-cuda-runtime nvidia-cuda-cccl nvidia-cuda-crt nvidia-nvvm ||
            die "pip install failed, see $logs/pip.log"
        ln -sf libcudart.so.13 "$work/cuda/nvidia/cu13/lib/libcudart.so"
    fi
    nvcc=$work/cuda/nvidia/cu13/bin/nvcc
fi
say "nvcc: $nvcc ($($nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p'))  arch: sm_$cap"
cudalib=$(dirname "$(dirname "$nvcc")")/lib
export LD_LIBRARY_PATH=$work/prefix/lib:$cudalib:$cudalib/../lib64:${LD_LIBRARY_PATH:-}

# ------------------------------------------------------------- 2. nvProRes
say ""
say "== build nvProRes"
build=$work/build
run cmake-configure cmake -S "$here" -B "$build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_COMPILER="$nvcc" -DNVPRORES_CUDA_ARCH="$cap" -DCMAKE_INSTALL_PREFIX="$work/prefix" -DCMAKE_INSTALL_LIBDIR=lib \
    ${GPU_BENCH_CMAKE_ARGS:-} ||
    die "cmake configure failed, see $logs/cmake-configure.log"
grep -q "CUDA backend via" "$logs/cmake-configure.log" || die "CMake did not enable the CUDA backend"
run cmake-build cmake --build "$build" -j "$jobs" || die "build failed, see $logs/cmake-build.log"
run cmake-install cmake --install "$build" || die "install failed"
say "ok   built and installed into $work/prefix"
if "$build/prores_gpu_tests" bench 16x16 1 2>&1 | grep -q 'no device'; then
    [ -n "$dry" ] && say "(dry run: no CUDA device)" || die "the library sees no CUDA device"
fi

# ------------------------------------------------------------- 3. FFmpeg 9.1
say ""
say "== build FFmpeg 9.1 (with x86 SIMD) + prores_cuda"
ff_src=$work/ffmpeg-9.1
if [ ! -f "$ff_src/configure" ]; then
    run ffmpeg-clone git clone --depth 1 --branch n9.1 https://github.com/FFmpeg/FFmpeg "$ff_src" ||
        die "cloning FFmpeg failed, see $logs/ffmpeg-clone.log"
fi
run ffmpeg-apply "$here/ffmpeg/apply.sh" "$ff_src" || die "apply.sh failed"
# CUDA frames (hwupload) need nv-codec-headers (ffnvcodec.pc)
ff_cuda= ff_cuda_filters=
if pkg-config --exists ffnvcodec; then
    ff_cuda="--enable-ffnvcodec --enable-cuda"
    ff_cuda_filters=",hwupload,hwdownload"
else
    say "note: no ffnvcodec (nv-codec-headers): CUDA-frame cases are skipped"
fi
(
    cd "$ff_src" &&
    PKG_CONFIG_PATH=$work/prefix/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH} ./configure --prefix="$work/ffprefix" \
        --disable-everything --disable-doc --disable-network --disable-autodetect \
        --enable-libnvprores $ff_cuda \
        --enable-encoder='prores_ks,prores_cuda,rawvideo,wrapped_avframe' \
        --enable-decoder='prores,prores_cuda,rawvideo,wrapped_avframe' \
        --enable-muxer='rawvideo,mov,null,framemd5' --enable-demuxer='rawvideo,mov' \
        --enable-protocol='file,pipe' \
        --enable-filter="scale,format,null,testsrc2,noise,nullsink,copy,setfield,setparams,crop,pad,concat$ff_cuda_filters" \
        --enable-indev=lavfi --enable-swscale --enable-ffmpeg --disable-ffplay --disable-ffprobe \
        --extra-ldflags="-Wl,-rpath,$work/prefix/lib -Wl,-rpath,$cudalib -Wl,-rpath,$cudalib/../lib64"
) > "$logs/ffmpeg-configure.log" 2>&1 || die "FFmpeg configure failed, see $logs/ffmpeg-configure.log"
run ffmpeg-build make -C "$ff_src" -j "$jobs" || die "FFmpeg build failed, see $logs/ffmpeg-build.log"
ff=$ff_src/ffmpeg
say "ok   $($ff -version | head -1 | cut -d' ' -f1-3)"

# ------------------------------------------------------------- 4. correctness
say ""
say "== correctness"
check() {   # check NAME cmd...
    local name=$1
    shift
    local status=FAIL
    run "$name" "$@" && status="ok  "
    say "$status $name: $(grep -E 'tests passed|tests failed|verify:|parity:|wrapper:|no CUDA device' "$logs/$name.log" | tail -1)"
}
if [ -n "${GPU_BENCH_SKIP_CHECKS:-}" ]; then say "skipped (GPU_BENCH_SKIP_CHECKS)"; else
check ctest env FFMPEG="$ff" ctest --test-dir "$build" --output-on-failure
check gpu_verify "$build/prores_gpu_tests" verify
check gpu_verify_nographs env NVPRORES_CUDA_GRAPHS=0 "$build/prores_gpu_tests" verify --quick
# a tiny starting packet buffer: every encoder regrows and recodes
check gpu_verify_regrow env NVPRORES_CUDA_PACKET_BYTES=4096 "$build/prores_gpu_tests" verify --quick
# the decoder in chunks of 3 slices (a frame is chunked on its own only when
# several of its coefficient buffers do not fit the L2 cache)
# the chunks run on two lanes; also launched directly (no graph) and on
# one lane
check gpu_verify_chunks env NVPRORES_CUDA_DECODE_CHUNK_SLICES=3 "$build/prores_gpu_tests" verify --quick
check gpu_verify_chunks_nographs env NVPRORES_CUDA_DECODE_CHUNK_SLICES=3 NVPRORES_CUDA_GRAPHS=0 "$build/prores_gpu_tests" verify --quick
check gpu_verify_chunks_1lane env NVPRORES_CUDA_DECODE_CHUNK_SLICES=3 NVPRORES_CUDA_DECODE_LANES=1 "$build/prores_gpu_tests" verify --quick
# 10-bit planar images through the conversion kernels instead of plane copies
check gpu_verify_nodirect env NVPRORES_CUDA_DIRECT=0 "$build/prores_gpu_tests" verify --quick
# rate estimates per thread on every list (so the overquant window is on
# for small frames too) and per warp on every list
check gpu_verify_est_threads env NVPRORES_CUDA_SERIAL_THREADS=1 "$build/prores_gpu_tests" verify --quick
check gpu_verify_est_warps env NVPRORES_CUDA_SERIAL_THREADS=1000000000 "$build/prores_gpu_tests" verify --quick
check parity_cuda env FFMPEG="$ff" "$here/tests/ffmpeg_parity.sh" "$build/prorescli" -backend cuda
check parity_cuda_chunks env NVPRORES_CUDA_DECODE_CHUNK_SLICES=2 FFMPEG="$ff" "$here/tests/ffmpeg_parity.sh" "$build/prorescli" -backend cuda
check wrapper "$here/ffmpeg/test_wrapper.sh" "$ff" "cpu cuda"
fi

# ------------------------------------------------------------- 5. speed
say ""
say "== speed: library API (encode from / decode to host memory)"
for b in "1920x1080 60 yuv422p10" "3840x2160 60 yuv422p10" "3840x2160 30 yuva444p10"; do
    set -- $b
    "$build/prores_gpu_tests" bench "$1" "$2" "$3" > "$logs/bench-$1-$3.log" 2>&1
    sed 's/^/   /' "$logs/bench-$1-$3.log" | tee -a "$report"
done

# Same frames through FFmpeg's codecs and prores_cuda, in one binary.
# Sources live in RAM; -benchmark gives wall time ("rtime"); -progress, the
# frames written (ffrun checks them against the expected count).
# GPU_BENCH_HUGETLB=1 runs FFmpeg with glibc.malloc.hugetlb=1. FFmpeg's
# rawvideo demuxer allocates every frame afresh; at 2160p (33-66 MB, mmap'd
# by glibc) faulting those pages in caps FFmpeg itself at ~22 fps for
# yuva444p10, ~90 for yuv422p10, and transparent huge pages lift that to
# ~75 and ~180. It is off by default: at 1080p the same setting cuts
# hwupload from ~660 to ~245 fps (RTX 4000 Ada, 4 vCPUs).
if [ "${GPU_BENCH_HUGETLB:-0}" != 0 ]; then
    export GLIBC_TUNABLES=glibc.malloc.hugetlb=1${GLIBC_TUNABLES:+:$GLIBC_TUNABLES}
fi
say "FFmpeg runs with GLIBC_TUNABLES=${GLIBC_TUNABLES:-(unset)}"
shm=/dev/shm/nvprores_bench
[ -d /dev/shm ] || shm=$work/tmp
rm -rf "$shm"   # what a run killed before its trap ran left behind
mkdir -p "$shm"
trap 'rm -rf "$shm"' EXIT
shm_free_mb() { df -Pm "$shm" | awk 'NR == 2 { print $4 }'; }
# frame_bytes SIZE PIXFMT -> bytes of a raw frame (16-bit samples)
frame_bytes() {
    local w=${1%x*} h=${1#*x}
    case $2 in
        yuv422p10le) echo $((w * h * 4)) ;;
        *) echo $((w * h * 8)) ;;   # yuva444p10le, and anything unknown: the largest
    esac
}
say "scratch files in $shm: $(shm_free_mb) MB free"
nsys=
if [ -z "${GPU_BENCH_NO_NSYS:-}" ]; then
    nsys=$(command -v nsys || true)
    [ -n "$nsys" ] || { [ -x "$(dirname "$nvcc")/nsys" ] && nsys=$(dirname "$nvcc")/nsys; }
fi
say "nsys: ${nsys:-none (GPU kernel times skipped)}"
# ffrun FRAMES ffmpeg-args... runs FFmpeg with -benchmark and -progress. It
# sets $rtime (wall seconds) and succeeds only if FFmpeg exited 0, printed
# its rtime line and wrote exactly FRAMES frames. The caller's count is what
# a rate is divided by, so a run that stopped short (a shorter input, an
# error after the first frames) would otherwise read as a fast one. On
# failure $ffwhy says why. $ffpre, if set, is a command FFmpeg runs under
# (the nsys passes).
ffpre=
ffrun() {
    local want=$1 out rc got
    shift
    rtime= ffwhy=
    : > "$shm/progress"
    out=$($ffpre $ff -hide_banner -nostdin -benchmark -progress "$shm/progress" "$@" 2>&1)
    rc=$?
    got=$(sed -n 's/^frame=//p' "$shm/progress" | tail -1)
    rtime=$(printf '%s\n' "$out" | sed -n 's/.*rtime=\([0-9.]*\)s.*/\1/p' | tail -1)
    if [ "$rc" != 0 ]; then ffwhy="exit status $rc"
    elif [ -z "$rtime" ]; then ffwhy="no rtime line"
    elif [ "${got:-}" != "$want" ]; then ffwhy="${got:-no} of $want frames"
    fi
    [ -z "$ffwhy" ]
}
timeit() {   # timeit FRAMES ffmpeg-args... -> prints "fps  (rtime)", or why the run is not a sample
    local frames=$1
    shift
    rm -f "$shm/rtime.last"
    ffrun "$frames" "$@" || { printf "    failed (%s)" "$ffwhy"; return; }
    printf '%s' "$rtime" > "$shm/rtime.last"   # for wall_ms: timeit runs in a subshell
    awk -v f="$frames" -v t="$rtime" 'BEGIN { printf "%8.1f fps  (%.2f s)", f / t, t }'
}
wall_ms() {   # wall_ms FRAMES -> the last timeit's wall time per frame in ms (nothing if it failed)
    [ -s "$shm/rtime.last" ] || return 0
    awk -v f="$1" -v t="$(cat "$shm/rtime.last")" 'BEGIN { printf "%.3f", 1000 * t / f }'
}
# nsys_total REPORT FILE -> the sum of the "Total Time (ns)" column of an
# nsys stats report (0 if the trace has none of that kind of work)
nsys_total() {
    $nsys stats -q --force-export=true -r "$1" -f csv "$2" 2>/dev/null |
        python3 -c 'import csv, sys
print(sum(float(r["Total Time (ns)"]) for r in csv.DictReader(sys.stdin)))' 2>/dev/null || echo 0
}
# gpu_ms FRAMES WALL_MS ffmpeg-args... -> the GPU time per frame of an nsys
# trace of that FFmpeg command (it must write FRAMES frames): kernels, and
# the copies (kernel time is no use for a case limited by PCIe). WALL_MS is
# the wall time per frame of the same case measured without the profiler,
# so the kernels' share of it tells a GPU-bound case from a host-bound one.
# Kernels and copies of frames in flight overlap, so the share can pass
# 100%; a low share means the GPU waits for the host. (Not measured:
# the library bench, which runs many modes in one process.)
gpu_ms() {
    local frames=$1 wall=$2 rep=$logs/nsys-gpu.nsys-rep kern copy ffpre
    shift 2
    [ -n "$nsys" ] || { printf "n/a (no nsys)"; return; }
    rm -f "$rep" "${rep%.nsys-rep}.sqlite"
    ffpre="$nsys profile -t cuda --sample=none --cpuctxsw=none --cuda-graph-trace=node -o ${rep%.nsys-rep} -f true --stats=false"
    ffrun "$frames" "$@" || { printf "failed (%s)" "$ffwhy"; return; }
    kern=$(nsys_total cuda_gpu_kern_sum "$rep")
    copy=$(nsys_total cuda_gpu_mem_time_sum "$rep")
    rm -f "$rep" "${rep%.nsys-rep}.sqlite"
    case $kern in 0|0.0|"") printf "failed (no kernels in the trace)"; return ;; esac
    awk -v k="$kern" -v c="$copy" -v f="$frames" -v w="${wall:-0}" 'BEGIN {
        k = k / 1e6 / f; c = c / 1e6 / f
        if (w > 0) printf "kernels %.3f ms (%.0f%% of the %.2f ms wall time), copies %.3f ms per frame", k, 100 * k / w, w, c
        else printf "kernels %.3f ms, copies %.3f ms per frame", k, c }'
}
secs() {   # secs ffmpeg-args... -> prints the wall time of a run of one frame
    ffrun 1 "$@" || { printf "failed (%s)" "$ffwhy"; return; }
    awk -v t="$rtime" 'BEGIN { printf "%.2f s", t }'
}
pktsum() { $ff -v error -i "$1" -map 0:v -c copy -f rawvideo - | md5sum | cut -c1-12; }

# FRAMES is the source's length. The fast runs (FFmpeg alone, prores_cuda,
# the uploads, and the SIMD and CUDA decoders) read it LOOPS + 1 times
# (-stream_loop), so they last seconds: each prores_cuda run starts with a
# CUDA context (~0.16-0.24 s here), which in a run of under a second
# understated its rate by up to half. That one-off cost is printed on its
# own line. prores_ks and the CPU backend, which take seconds a frame on
# noisy sources, stop after SLOW frames; the C decoders read the source
# once. Decoders read prores_cuda's packets of the whole source, which are
# byte-identical to prores_ks's (checked on the first SLOW frames).
# cputime N ARGS...: timeit, or a note when GPU_BENCH_SKIP_CPU is set
cputime() {
    if [ -n "${GPU_BENCH_SKIP_CPU:-}" ]; then echo "skipped (GPU_BENCH_SKIP_CPU)"; else timeit "$@"; fi
}

bench_ff() {   # NAME SIZE PIXFMT FRAMES SLOW LOOPS "encoder opts" [filter]
    case " ${GPU_BENCH_CASES:-all} " in *" all "*|*" $1 "*) ;; *) return ;; esac
    local name=$1 size=$2 pix=$3 frames=$4 slow=$5 loops=$6 opts=$7 vf=${8:-}
    local src=$shm/$name.yuv dec=$shm/dec.mov runs=$(( $4 * ($6 + 1) ))
    # Scratch files: the raw source, and the packets of the SLOW frames from
    # prores_ks and from prores_cuda (at most half the raw size each). The
    # packets of the whole source go there too, but a decode falls back to
    # prores_ks's when they do not fit. A case that cannot even start is
    # skipped, not left to fail on a full /dev/shm with a confusing log.
    rm -f "$shm"/*.yuv "$shm"/*.mov   # an earlier case that stopped early
    local fb need free
    fb=$(frame_bytes "$size" "$pix")
    need=$(( (frames + slow) * fb / 1048576 + 1 ))
    free=$(shm_free_mb)
    if [ "${free:-0}" -lt "$need" ]; then
        say ""
        say "-- $name: skipped: needs about $need MB of scratch space in $shm, $free MB are free (leftover files in /dev/shm?)"
        return
    fi
    $ff -v error -y -f lavfi -i "testsrc2=s=$size:r=25,format=$pix${noise:+,$noise}" \
        -frames:v "$frames" -f rawvideo "$src" || { say "   $name: source failed"; return; }
    local raw="-f rawvideo -pix_fmt $pix -s $size -i $src"
    local in="$raw${vf:+ -vf $vf}" loop="-stream_loop $loops $raw${vf:+ -vf $vf}"
    say ""
    say "-- $name: $size $pix, $frames frames, $opts, source: testsrc2${noise:+ + $noise}"
    say "   encode (raw frames in RAM -> packets, null output; $runs frames: the source read $((loops + 1)) times)"
    say "     FFmpeg alone (no encode)   $(timeit "$runs" $loop -c:v wrapped_avframe -f null -)  (reading and passing the frames)"
    say "     prores_ks (FFmpeg)         $(cputime "$slow" $in -frames:v "$slow" -c:v prores_ks $opts -f null -)  ($slow frames)"
    say "     prores_cuda -backend cpu   $(cputime "$slow" $in -frames:v "$slow" -c:v prores_cuda -backend cpu $opts -f null -)  ($slow frames)"
    say "     prores_cuda -backend cuda  $(timeit "$runs" $loop -c:v prores_cuda -backend cuda $opts -f null -)"
    local enc_wall dec_wall
    enc_wall=$(wall_ms "$runs")
    say "       ... -frames_in_flight 1  $(timeit "$runs" $loop -c:v prores_cuda -backend cuda -frames_in_flight 1 $opts -f null -)"
    if [ -n "$ff_cuda" ]; then
        # uploaded as they are: a conversion would add a swscale pass
        local hw="-init_hw_device cuda=cu:0,primary_ctx=1 -filter_hw_device cu -stream_loop $loops $raw -vf ${vf:+$vf,}format=$pix,hwupload"
        say "     FFmpeg alone + hwupload    $(timeit "$runs" $hw -c:v wrapped_avframe -f null -)  (reading and uploading, no encode)"
        say "     prores_cuda, CUDA frames   $(timeit "$runs" $hw -c:v prores_cuda $opts -f null -)  (includes hwupload)"
    fi
    say "     GPU time of that encode:   $(gpu_ms "$frames" "$enc_wall" $in -c:v prores_cuda -backend cuda $opts -f null -)  (nsys, one pass over the source)"
    say "     one-frame wall time (start-up, the frame, drain): FFmpeg alone $(secs $in -frames:v 1 -c:v wrapped_avframe -f null -), prores_cuda $(secs $in -frames:v 1 -c:v prores_cuda -backend cuda $opts -f null -)"
    local elog=$logs/bench-$name.log
    rm -f "$shm/ks.mov" "$shm/nv.mov" "$dec"
    $ff -v error -y $in -frames:v "$slow" -c:v prores_ks $opts "$shm/ks.mov" >"$elog" 2>&1
    if ! $ff -v error -y $in -frames:v "$slow" -c:v prores_cuda -backend cuda $opts "$shm/nv.mov" >>"$elog" 2>&1 ||
       [ ! -s "$shm/nv.mov" ]; then
        say "     packets: not compared (prores_cuda -backend cuda encode failed, see $elog)"
    elif [ "$(pktsum "$shm/ks.mov" 2>>"$elog")" = "$(pktsum "$shm/nv.mov" 2>>"$elog")" ]; then
        say "     packets: identical ($(stat -c %s "$shm/ks.mov") bytes)"
    else
        say "     packets: DIFFER from prores_ks (see $elog)"
    fi
    # The decoders' input: the whole source, or prores_ks's SLOW frames if
    # prores_cuda cannot encode it (at noisy 2160p 4444 the whole source's
    # packets do not fit in /dev/shm next to the source on an 8 GB tmpfs).
    local dn=$frames dl=$loops
    rm -f "$shm/nv.mov"
    if ! $ff -v error -y $in -c:v prores_cuda -backend cuda $opts "$dec" >>"$elog" 2>&1 || [ ! -s "$dec" ]; then
        rm -f "$dec"
        mv "$shm/ks.mov" "$dec"
        dn=$slow
    fi
    rm -f "$src" "$shm/ks.mov"
    say "   decode (packets -> $pix frames, null output; $((dn * (dl + 1))) frames, C decoders $dn)"
    say "     prores (FFmpeg, SIMD)      $(cputime $((dn * (dl + 1))) -stream_loop "$dl" -i "$dec" -f null -)"
    say "     prores -cpuflags 0 (C)     $(cputime "$dn" -cpuflags 0 -i "$dec" -f null -)"
    say "     prores_cuda -backend cpu   $(cputime "$dn" -c:v prores_cuda -backend cpu -i "$dec" -f null -)"
    say "     prores_cuda -backend cuda  $(timeit $((dn * (dl + 1))) -c:v prores_cuda -backend cuda -stream_loop "$dl" -i "$dec" -f null -)"
    dec_wall=$(wall_ms $((dn * (dl + 1))))
    say "     GPU time of that decode:   $(gpu_ms "$dn" "$dec_wall" -c:v prores_cuda -backend cuda -i "$dec" -f null -)  (nsys, one pass over the packets)"
    say "     one-frame wall time (start-up, the frame, drain): prores $(secs -i "$dec" -frames:v 1 -f null -), prores_cuda $(secs -c:v prores_cuda -backend cuda -i "$dec" -frames:v 1 -f null -)"
    rm -f "$dec"
}

say ""
say "== speed: FFmpeg 9.1, prores_cuda vs FFmpeg's own codecs (same binary, same frames)"
# Noisy sources (fresh noise on every pixel of every frame) are a worst case
# for rate control: most slices miss the budget at the profile's top
# quantiser and fall into the overquant search, which re-estimates the slice
# at every quantiser up to 128. The *_clean cases show ordinary content.
noise=noise=alls=8:allf=t
bench_ff hq_1080     1920x1080 yuv422p10le 480 120 9 "-profile:v hq"
bench_ff proxy_1080  1920x1080 yuv422p10le 480 120 9 "-profile:v proxy"
bench_ff hq_2160     3840x2160 yuv422p10le 120 60  4 "-profile:v hq"
bench_ff 4444a_2160  3840x2160 yuva444p10le 60 30  4 "-profile:v 4444"
bench_ff hq_1080i    1920x1080 yuv422p10le 480 120 9 "-profile:v hq -flags +ildct" setfield=tff
noise=
bench_ff hq_1080_clean    1920x1080 yuv422p10le 480 120 9 "-profile:v hq"
bench_ff hq_2160_clean    3840x2160 yuv422p10le 120 60  4 "-profile:v hq"
bench_ff 4444a_2160_clean 3840x2160 yuva444p10le 60 30  4 "-profile:v 4444"

say ""
say "done. logs: $logs"
