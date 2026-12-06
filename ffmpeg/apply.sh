#!/bin/sh
# SPDX-License-Identifier: LGPL-2.1-or-later
#
# Add the prores_cuda encoder and decoder (nvProRes) to an FFmpeg source tree.
#
#   ./ffmpeg/apply.sh /path/to/ffmpeg
#   cd /path/to/ffmpeg && ./configure --enable-libnvprores ...
#
# Both codecs use FFmpeg's existing AV_CODEC_ID_PRORES, so mov/mxf muxing and
# demuxing work unchanged. They are registered with the external libraries
# that FFmpeg does not pick by default: select them with -c:v prores_cuda.
# The script is idempotent. libnvprores is found with pkg-config (nvprores.pc,
# installed by the library's CMake install step).
set -e

root=${1:-}
if [ -z "$root" ] || [ ! -f "$root/configure" ] || [ ! -f "$root/libavcodec/allcodecs.c" ]; then
    echo "usage: $0 /path/to/ffmpeg" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)

cp "$here/libnvproresenc.c" "$here/libnvproresdec.c" "$root/libavcodec/"

python3 - "$root" <<'PY'
import sys
from pathlib import Path

root = Path(sys.argv[1])

def patch(rel, check, anchor, text, after=True):
    p = root / rel
    s = p.read_text()
    if check in s:
        return
    if anchor not in s:
        sys.exit(f"{rel}: anchor not found: {anchor!r}")
    i = s.index(anchor)
    if after:
        i = s.index("\n", i) + 1
    s = s[:i] + text + s[i:]
    p.write_text(s)

# codec registrations, in the block of external libraries that are not used
# by default when a native implementation exists
patch("libavcodec/allcodecs.c", "ff_prores_cuda_encoder",
      "extern const FFCodec ff_libopenh264_encoder;",
      "extern const FFCodec ff_prores_cuda_encoder;\n"
      "extern const FFCodec ff_prores_cuda_decoder;\n")

# configure: --enable-libnvprores, codec dependencies, library check
patch("configure", "    libnvprores\n", 'EXTERNAL_LIBRARY_LIST="\n', "    libnvprores\n")
patch("configure", "prores_cuda_encoder_deps=", "libopenh264_decoder_deps=",
      'prores_cuda_encoder_deps="libnvprores"\nprores_cuda_decoder_deps="libnvprores"\n',
      after=False)
patch("configure", "enabled libnvprores ", "enabled libopenh264 ",
      "enabled libnvprores       && require_pkg_config libnvprores nvprores nvprores.h nvprores_version\n",
      after=False)

# build rules
patch("libavcodec/Makefile", "libnvproresenc.o", "OBJS-$(CONFIG_LIBOPENH264_ENCODER)",
      "OBJS-$(CONFIG_PRORES_CUDA_DECODER)       += libnvproresdec.o\n"
      "OBJS-$(CONFIG_PRORES_CUDA_ENCODER)       += libnvproresenc.o\n",
      after=False)
PY

echo "prores_cuda: applied to $root"
echo "next: ./configure --enable-libnvprores ... (PKG_CONFIG_PATH must find nvprores.pc)"
