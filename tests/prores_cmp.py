#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Compare two sequences of raw ProRes frames.

--lenient-header ignores the frame-header fields where FFmpeg releases before
7.1 differ from current FFmpeg (version field, the 0x40 nibble of the alpha
byte, and a chroma matrix that older releases wrote as a copy of luma).
Slice data must match exactly in both modes.
"""
import sys


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    lenient = "--lenient-header" in sys.argv
    a = open(args[0], "rb").read()
    b = open(args[1], "rb").read()
    if len(a) != len(b):
        print("size differs: %d vs %d" % (len(a), len(b)))
        return 1
    pos = n = bad = 0
    while pos < len(a):
        fs = int.from_bytes(a[pos:pos + 4], "big")
        if fs < 8 or pos + fs > len(a):
            print("bad frame size at", pos)
            return 1
        fa = bytearray(a[pos:pos + fs])
        fb = bytearray(b[pos:pos + fs])
        if lenient:
            hs = int.from_bytes(fa[8:10], "big")
            for f in (fa, fb):
                f[10:12] = b"\0\0"
                f[25] &= 0x0F
                if f[27] & 1 and hs >= 148:
                    f[8 + 20 + 64:8 + 20 + 128] = bytes(64)
        if fa != fb:
            bad += 1
            d = [i for i in range(fs) if fa[i] != fb[i]]
            print("frame %d: %d bytes differ, first at %s" % (n, len(d), d[:8]))
        pos += fs
        n += 1
    if bad:
        print("%d of %d frames differ" % (bad, n))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
