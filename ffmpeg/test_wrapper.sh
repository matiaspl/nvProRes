#!/bin/sh
# SPDX-License-Identifier: LGPL-2.1-or-later
#
# Check prores_cuda inside an FFmpeg built with apply.sh against FFmpeg's own
# ProRes codecs, run by the same binary:
#   encode  prores_cuda (each backend) == prores_ks, packet for packet
#   decode  prores_cuda (each backend) == prores -cpuflags 0, sample for
#           sample, with the same reported pixel format and colour tags
#
#   ffmpeg/test_wrapper.sh /path/to/ffmpeg [backends, default "cpu cuda"]
#
# The reference is FFmpeg 9.1, the latest release. Sources go through FFmpeg's
# format negotiation (8-bit, 12-bit, 4:2:0 inputs), so this also checks that
# both encoders are handed the same frames.
set -u
ff=${1:?usage: $0 /path/to/ffmpeg [backends]}
backends=${2:-cpu cuda}
work=$(mktemp -d "${TMPDIR:-/tmp}/nvprores_wrapper.XXXXXX")
trap 'rm -rf "$work"' EXIT
pass=0 fail=0

pkts() { $ff -v error -i "$1" -map 0:v -c copy -f rawvideo - | md5sum | cut -c1-32; }
tags() { $ff $2 -i "$1" -frames:v 1 -f rawvideo -y /dev/null 2>&1 | sed -n 's/.*Stream #0:0.*Video: prores[^,]*, \([^)]*)\).*/\1/p' | head -1; }
pix()  { $ff -v error $2 -i "$1" -f rawvideo - | md5sum | cut -c1-32; }

# case NAME LAVFI_SOURCE FRAMES "encoder options" ["prores_cuda-only options"]
run() {
    name=$1 src=$2 frames=$3 opts=$4 nvopts=${5:-}
    ok=1
    $ff -v error -y -f lavfi -i "$src" -frames:v "$frames" -c:v prores_ks $opts "$work/ks.mov" ||
        { echo "FAIL $name: prores_ks"; fail=$((fail+1)); return; }
    ref=$(pkts "$work/ks.mov")
    for be in $backends; do
        if ! $ff -v error -y -f lavfi -i "$src" -frames:v "$frames" -c:v prores_cuda -backend "$be" \
                $opts $nvopts "$work/nv.mov"; then
            echo "  $be: encode failed"; ok=0; continue
        fi
        [ "$(pkts "$work/nv.mov")" = "$ref" ] || { echo "  $be: packets differ from prores_ks"; ok=0; }
    done
    refpix=$(pix "$work/ks.mov" "-cpuflags 0")
    reftags=$(tags "$work/ks.mov" "-cpuflags 0")
    for be in $backends; do
        [ "$(pix "$work/ks.mov" "-c:v prores_cuda -backend $be")" = "$refpix" ] ||
            { echo "  $be: decoded samples differ"; ok=0; }
        t=$(tags "$work/ks.mov" "-c:v prores_cuda -backend $be")
        [ "$t" = "$reftags" ] || { echo "  $be: stream '$t' vs '$reftags'"; ok=0; }
    done
    if [ $ok = 1 ]; then echo "ok   $name ($reftags)"; pass=$((pass+1)); else echo "FAIL $name"; fail=$((fail+1)); fi
}

N="noise=alls=12:allf=t"
run hq_422p10   "testsrc2=s=1280x720:r=25,format=yuv422p10le,$N" 3 "-profile:v hq"
run proxy_8bit  "testsrc2=s=722x406:r=25,format=yuv420p,$N" 2 "-profile:v proxy"
run lt_12bit    "testsrc2=s=640x360:r=25,format=yuv422p12le,$N" 2 "-profile:v lt -mbs_per_slice 4"
run std_q       "testsrc2=s=640x360:r=25,format=yuv422p10le,$N" 2 "-profile:v standard -q:v 6"
run 4444_rgb    "testsrc2=s=640x360:r=25,format=gbrp10le,$N" 2 "-profile:v 4444"
run xq_a8_bff   "testsrc2=s=720x486:r=25,format=yuva444p10le,$N,setfield=bff" 2 "-profile:v 4444xq -alpha_bits 8 -flags +ildct"
run alpha_tff   "testsrc2=s=720x576:r=25,format=yuva444p12le,$N,setfield=tff" 2 "-profile:v 4444 -flags +ildct"
run colour_709  "testsrc2=s=640x360:r=25,format=yuv422p10le,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709" 2 "-profile:v hq"
run colour_raw  "testsrc2=s=640x360:r=25,format=yuv422p10le,setparams=color_primaries=bt470m:color_trc=bt470m:colorspace=fcc" 2 "-profile:v hq"
run vendor_qmat "testsrc2=s=320x240:r=25,format=yuv422p10le,$N" 2 "-profile:v hq -quant_mat default -vendor apl0 -bits_per_mb 600"
# more frames than are in flight: queue filling, draining at the end, and
# the same with one frame at a time
run long_30     "testsrc2=s=640x360:r=25,format=yuv422p10le,$N" 30 "-profile:v hq"
run long_depth1 "testsrc2=s=640x360:r=25,format=yuv422p10le,$N" 12 "-profile:v hq" "-frames_in_flight 1"
# field order changes mid-stream: frames in flight in two encoders at once
FO="s=720x486:r=25:d=0.24,format=yuv422p10le,$N"
run field_switch "testsrc2=$FO,setfield=tff[a];testsrc2=$FO,setfield=bff[b];[a][b]concat[out0]" 12 "-profile:v hq -flags +ildct"

# CUDA frames (hwupload into the primary context): encoded in device memory,
# same packets. hwupload_cuda would make a context of its own.
run_hw() {   # NAME LAVFI_SOURCE FRAMES "encoder options"
    name=$1 src=$2 frames=$3 opts=$4
    $ff -v error -y -f lavfi -i "$src" -frames:v "$frames" -c:v prores_ks $opts "$work/ks.mov" ||
        { echo "FAIL $name: prores_ks"; fail=$((fail+1)); return; }
    if $ff -v error -y -init_hw_device cuda=cu:0,primary_ctx=1 -filter_hw_device cu \
            -f lavfi -i "$src" -vf hwupload -frames:v "$frames" -c:v prores_cuda $opts "$work/nv.mov" &&
       [ "$(pkts "$work/nv.mov")" = "$(pkts "$work/ks.mov")" ]; then
        echo "ok   $name (CUDA frames)"; pass=$((pass+1))
    else
        echo "FAIL $name (CUDA frames)"; fail=$((fail+1))
    fi
}
# Decoding into CUDA frames (-hwaccel cuda, primary context): downloaded,
# the same samples as prores -cpuflags 0. hwdownload fails on host frames,
# so a decoder that fell back to them fails the case.
HWDEC="-init_hw_device cuda=cu:0,primary_ctx=1 -hwaccel cuda -hwaccel_device cu -hwaccel_output_format cuda"
run_hwdec() {   # NAME LAVFI_SOURCE FRAMES "encoder options" SW_FORMAT ["decoder options"]
    name=$1 src=$2 frames=$3 opts=$4 fmt=$5 dopts=${6:-}
    $ff -v error -y -f lavfi -i "$src" -frames:v "$frames" -c:v prores_ks $opts "$work/ks.mov" ||
        { echo "FAIL $name: prores_ks"; fail=$((fail+1)); return; }
    got=$($ff -v error $HWDEC -c:v prores_cuda $dopts -i "$work/ks.mov" -vf "hwdownload,format=$fmt" \
          -f rawvideo - | md5sum | cut -c1-32)
    if [ "$got" = "$(pix "$work/ks.mov" "-cpuflags 0")" ]; then
        echo "ok   $name (decoded to CUDA frames, $fmt)"; pass=$((pass+1))
    else
        echo "FAIL $name (decoded to CUDA frames, $fmt)"; fail=$((fail+1))
    fi
}
# Transcode on the GPU: decode into CUDA frames, encode them in place. The
# packets are prores_ks's for the frames FFmpeg's own decoder gives.
run_transcode() {   # NAME LAVFI_SOURCE FRAMES "encoder options"
    name=$1 src=$2 frames=$3 opts=$4
    $ff -v error -y -f lavfi -i "$src" -frames:v "$frames" -c:v prores_ks $opts "$work/src.mov" &&
    $ff -v error -y -cpuflags 0 -i "$work/src.mov" -c:v prores_ks $opts "$work/ks.mov" ||
        { echo "FAIL $name: prores_ks"; fail=$((fail+1)); return; }
    if $ff -v error -y $HWDEC -c:v prores_cuda -i "$work/src.mov" -c:v prores_cuda $opts "$work/nv.mov" &&
       [ "$(pkts "$work/nv.mov")" = "$(pkts "$work/ks.mov")" ]; then
        echo "ok   $name (GPU transcode)"; pass=$((pass+1))
    else
        echo "FAIL $name (GPU transcode)"; fail=$((fail+1))
    fi
}
case " $backends " in
*" cuda "*)
    if $ff -hide_banner -filters 2>/dev/null | grep -q ' hwupload ' &&
       $ff -v error -init_hw_device cuda=cu:0 -f lavfi -i testsrc2 -frames:v 1 -f null - 2>/dev/null; then
        # the upload format is named: left to itself FFmpeg may pick
        # yuv422p16, which the encoder does not take. p210 holds the 10-bit
        # samples exactly; FFmpeg's conversion to p216 does not.
        run_hw hw_422     "testsrc2=s=1280x720:r=25,format=yuv422p10le,$N,format=yuv422p10le" 12 "-profile:v hq"
        run_hw hw_422_d1  "testsrc2=s=1280x720:r=25,format=yuv422p10le,$N,format=yuv422p10le" 6 "-profile:v hq -frames_in_flight 1"
        run_hw hw_p210_720 "testsrc2=s=1280x720:r=25,format=yuv422p10le,$N,format=p210le" 10 "-profile:v hq"
        run_hw hw_p210    "testsrc2=s=720x576:r=25,format=yuv422p10le,$N,format=p210le" 6 "-profile:v hq -flags +ildct"
        run_hw hw_4444a   "testsrc2=s=640x360:r=25,format=yuva444p10le,$N,format=yuva444p10le" 6 "-profile:v 4444"
        run_hw hw_xq_a8   "testsrc2=s=720x486:r=25,format=yuva444p10le,$N,setfield=bff,format=yuva444p10le" 6 "-profile:v 4444xq -alpha_bits 8 -flags +ildct"
        run_hwdec hwdec_422   "testsrc2=s=1280x720:r=25,format=yuv422p10le,$N" 12 "-profile:v hq" yuv422p10le
        run_hwdec hwdec_tff   "testsrc2=s=720x486:r=25,format=yuv422p10le,$N,setfield=tff" 6 "-profile:v lt -flags +ildct" yuv422p10le
        run_hwdec hwdec_4444a "testsrc2=s=640x360:r=25,format=yuva444p10le,$N" 6 "-profile:v 4444" yuva444p12le
        run_hwdec hwdec_4444  "testsrc2=s=640x360:r=25,format=yuv444p10le,$N" 6 "-profile:v 4444" yuv444p12le
        run_hwdec hwdec_d1    "testsrc2=s=640x360:r=25,format=yuv422p10le,$N" 5 "-profile:v hq" yuv422p10le "-frames_in_flight 1"
        run_transcode tc_422  "testsrc2=s=1280x720:r=25,format=yuv422p10le,$N" 12 "-profile:v hq"
        # without the primary context: host frames, with a warning
        $ff -v error -y -f lavfi -i "testsrc2=s=320x240:r=25,format=yuv422p10le" -frames:v 2 -c:v prores_ks "$work/ks.mov"
        if [ "$($ff -v error -init_hw_device cuda=cu:0 -hwaccel cuda -hwaccel_device cu -c:v prores_cuda \
                -i "$work/ks.mov" -f rawvideo - 2>/dev/null | md5sum | cut -c1-32)" = "$(pix "$work/ks.mov" "-cpuflags 0")" ]; then
            echo "ok   hwdec_no_primary (host frames)"; pass=$((pass+1))
        else
            echo "FAIL hwdec_no_primary"; fail=$((fail+1))
        fi
    else
        echo "skip CUDA frames: this FFmpeg has no CUDA hwupload"
    fi ;;
esac

echo "wrapper: $pass passed, $fail failed"
[ $fail -eq 0 ]
