#!/bin/sh
# SPDX-License-Identifier: LGPL-2.1-or-later
# Bit-exactness against FFmpeg.
#
#   tests/ffmpeg_parity.sh path/to/prorescli [extra prorescli args, e.g. -backend cuda]
#
# For every case:
#   encode : nvProRes output must equal prores_ks output byte for byte
#   decode : nvProRes must decode FFmpeg's stream to the same samples as
#            FFmpeg's prores decoder
#   cross  : FFmpeg must decode nvProRes's .mov to the same samples
#
# FFMPEG selects the binary (default: ffmpeg in PATH). The reference is
# FFmpeg 9.1 or later (or a git build). With older releases the frame header
# comparison is lenient (see prores_cmp.py) and cases that exercise behaviour
# FFmpeg has since changed (Proxy chroma matrix header, alpha rate control,
# field heights of odd interlaced frames) are skipped.
#
# FFmpeg decodes with -cpuflags 0: its x86 SIMD IDCT is not bit-exact with its
# own C IDCT when int16 intermediates overflow (saturated noisy content). The
# C implementation is the reference this library reproduces.
set -u
cli=${1:?usage: $0 prorescli [args]}
shift
extra="$*"
ff=${FFMPEG:-ffmpeg}
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/nvprores_parity.XXXXXX")
trap 'rm -rf "$work"' EXIT

ver=$($ff -version | head -1 | sed -n 's/^ffmpeg version n\{0,1\}\([0-9]*\)\.\([0-9]*\).*/\1 \2/p')
lenient=--lenient-header
if [ -n "$ver" ]; then
    set -- $ver
    if [ "$1" -gt 9 ] || { [ "$1" -eq 9 ] && [ "$2" -ge 1 ]; }; then lenient=; fi
else
    lenient=   # git builds report a date and hash: assume current
fi
echo "ffmpeg: $($ff -version | head -1)  ${lenient:-(strict header)}"

pass=0
fail=0
skip=0

# case NAME SIZE PIXFMT FRAMES FIELD_ORDER(-|tff|bff) "prorescli opts" DECPIX PREC
run_case() {
    name=$1 size=$2 pix=$3 frames=$4 field=$5 opts=$6 decpix=$7 prec=$8 modern=${9:-}
    if [ -n "$lenient" ] && [ -n "$modern" ]; then
        echo "skip $name (needs FFmpeg >= 9.1)"; skip=$((skip+1)); return
    fi
    src=$work/$name.yuv
    ffpix=${pix}le
    w=${size%x*} h=${size#*x}
    # testsrc2 needs even dimensions; crop to odd sizes afterwards
    $ff -v error -y -f lavfi -i "testsrc2=s=$(( (w+1)/2*2 ))x$(( (h+1)/2*2 )):r=25,format=$ffpix,noise=alls=14:allf=t,crop=$w:$h:0:0" \
        -frames:v "$frames" -f rawvideo "$src" || { echo "FAIL $name: source"; fail=$((fail+1)); return; }
    ffopts=
    [ "$field" != - ] && ffopts="-vf setfield=$field"
    $ff -v error -y -f rawvideo -pix_fmt "$ffpix" -s "$size" -i "$src" $ffopts -c:v prores_ks \
        $( echo "$opts" | sed -e 's/-profile /-profile:v /' -e 's/-qscale \([0-9]*\)/-q:v \1/' \
           -e 's/-interlace tff/-flags +ildct/' -e 's/-interlace bff/-flags +ildct/' ) \
        -f rawvideo "$work/ff.bin" || { echo "FAIL $name: ffmpeg encode"; fail=$((fail+1)); return; }
    $cli encode -i "$src" -s "$size" -pix "$pix" $opts $extra -o "$work/us.bin" 2>/dev/null
    $cli encode -i "$src" -s "$size" -pix "$pix" $opts $extra -o "$work/us.mov" 2>/dev/null
    ok=1
    if ! python3 "$here/prores_cmp.py" "$work/ff.bin" "$work/us.bin" $lenient; then
        echo "  encode mismatch"; ok=0
    fi
    # decode FFmpeg's stream with both decoders
    $ff -v error -y -f rawvideo -pix_fmt "$ffpix" -s "$size" -i "$src" $ffopts -c:v prores_ks \
        $( echo "$opts" | sed -e 's/-profile /-profile:v /' -e 's/-qscale \([0-9]*\)/-q:v \1/' \
           -e 's/-interlace tff/-flags +ildct/' -e 's/-interlace bff/-flags +ildct/' ) \
        "$work/ff.mov"
    $ff -v error -y -cpuflags 0 -i "$work/ff.mov" -f rawvideo -pix_fmt "${decpix}le" "$work/ffdec.yuv"
    $cli decode -i "$work/ff.bin" -pix "$decpix" -precision "$prec" $extra -o "$work/usdec.yuv" 2>/dev/null
    if ! cmp -s "$work/ffdec.yuv" "$work/usdec.yuv"; then echo "  decode mismatch"; ok=0; fi
    # FFmpeg decodes our file
    $ff -v error -y -cpuflags 0 -i "$work/us.mov" -f rawvideo -pix_fmt "${decpix}le" "$work/ffdec2.yuv"
    if ! cmp -s "$work/ffdec.yuv" "$work/ffdec2.yuv"; then echo "  cross decode mismatch"; ok=0; fi
    if [ $ok = 1 ]; then echo "ok   $name"; pass=$((pass+1)); else echo "FAIL $name"; fail=$((fail+1)); fi
}

run_case proxy      640x360  yuv422p10 3 - "-profile 0" yuv422p10 10 modern
run_case lt         640x360  yuv422p10 3 - "-profile 1" yuv422p10 10
run_case standard   640x360  yuv422p10 3 - "-profile 2" yuv422p10 10
run_case hq         640x360  yuv422p10 3 - "-profile 3" yuv422p10 10
run_case hq_1080    1920x1080 yuv422p10 2 - "-profile 3" yuv422p10 10
run_case proxy_odd  722x406  yuv422p10 2 - "-profile 0" yuv422p10 10 modern
run_case tiny       34x19    yuv422p10 2 - "-profile 3" yuv422p10 10
run_case p4444      640x360  yuv444p10 2 - "-profile 4" yuv444p12 12
run_case p4444xq    640x360  yuv444p10 2 - "-profile 5" yuv444p12 12
run_case alpha16    640x360  yuva444p10 2 - "-profile 4" yuva444p12 12 modern
run_case alpha8     640x360  yuva444p10 2 - "-profile 4 -alpha_bits 8" yuva444p12 12 modern
run_case alpha_odd  722x406  yuva444p10 2 - "-profile 5" yuva444p12 12 modern
run_case mbs1       640x360  yuv422p10 2 - "-profile 3 -mbs_per_slice 1" yuv422p10 10
run_case mbs2       722x406  yuv422p10 2 - "-profile 2 -mbs_per_slice 2" yuv422p10 10
run_case mbs4       640x360  yuv422p10 2 - "-profile 1 -mbs_per_slice 4" yuv422p10 10
run_case qscale1    640x360  yuv422p10 2 - "-profile 3 -qscale 1" yuv422p10 10
run_case qscale20   640x360  yuv444p10 2 - "-profile 4 -qscale 20" yuv444p12 12
run_case bpm_low    640x360  yuv422p10 2 - "-profile 0 -bits_per_mb 128" yuv422p10 10 modern
run_case qmat_def   640x360  yuv422p10 2 - "-profile 3 -quant_mat 6" yuv422p10 10
run_case tff        720x576  yuv422p10 2 tff "-profile 3 -interlace tff" yuv422p10 10
run_case bff        720x486  yuv422p10 2 bff "-profile 2 -interlace bff" yuv422p10 10
run_case tff_odd    722x407  yuv422p10 2 tff "-profile 1 -interlace tff" yuv422p10 10 modern
run_case tff_4444   720x576  yuva444p10 2 tff "-profile 4 -interlace tff" yuva444p12 12 modern

echo "parity: $pass passed, $fail failed, $skip skipped"
[ $fail -eq 0 ]
