// SPDX-License-Identifier: LGPL-2.1-or-later
/*
 * Unit and round-trip tests for the public API (CPU backend; the CUDA
 * backend is checked against it by prores_gpu_tests).
 */
#include "nvprores.h"
#include "pr_core.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int g_fail = 0, g_checks = 0;

#define CHECK(cond, ...)                                                                      \
    do {                                                                                      \
        g_checks++;                                                                           \
        if (!(cond)) {                                                                        \
            std::printf("FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond);                       \
            std::printf(__VA_ARGS__);                                                         \
            std::printf("\n");                                                                \
            g_fail++;                                                                         \
        }                                                                                     \
    } while (0)

struct Buf {
    std::vector<uint8_t> mem;
    NvProResImage img;
    Buf(int format, int w, int h, uint8_t fill = 0)
        : mem(nvprores_image_size(format, w, h), fill)
    {
        nvprores_image_fill(&img, format, w, h, mem.data(), NVPRORES_MEMORY_HOST);
    }
    uint16_t* row16(int plane, int y) { return (uint16_t*)(mem.data() + ((uint8_t*)img.data[plane] - mem.data()) + (size_t)y * img.linesize[plane]); }
};

// Smooth 10-bit planar 4:2:2/4:4:4 picture with mild texture.
void fill_planar(Buf& b, int bits, bool c444, bool alpha, int seed = 0)
{
    int w = b.img.width, h = b.img.height, cw = c444 ? w : (w + 1) / 2;
    int mx = (1 << bits) - 1;
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            double v = 0.5 + 0.35 * std::sin(x * 0.05 + seed) * std::cos(y * 0.07) + ((x + y) % 7) * 0.003;
            b.row16(0, y)[x] = (uint16_t)(v * mx);
            if (alpha) b.row16(3, y)[x] = (uint16_t)(((x / 16 + y / 16) & 1) ? mx : (x * mx / (w > 1 ? w - 1 : 1)));
        }
        for (int x = 0; x < cw; x++) {
            b.row16(1, y)[x] = (uint16_t)((0.5 + 0.2 * std::sin(y * 0.03 + x * 0.02)) * mx);
            b.row16(2, y)[x] = (uint16_t)((0.5 - 0.2 * std::cos(x * 0.04)) * mx);
        }
    }
}

double psnr16(const std::vector<double>& err, double peak)
{
    double s = 0;
    for (double e : err) s += e * e;
    if (s == 0) return 99;
    return 10 * std::log10(peak * peak / (s / (double)err.size()));
}

std::vector<uint8_t> encode(const NvProResEncodeParams& p, const NvProResImage& img, int* err)
{
    int e = 0;
    NvProResEncoder* enc = nvprores_encoder_create(&p, img.format, &e);
    if (!enc) {
        *err = e;
        return {};
    }
    std::vector<uint8_t> out(nvprores_encoder_max_frame_size(enc));
    size_t n = 0;
    *err = nvprores_encode(enc, &img, out.data(), out.size(), &n);
    out.resize(n);
    nvprores_encoder_destroy(enc);
    return out;
}

NvProResEncodeParams params(int w, int h, int profile)
{
    NvProResEncodeParams p;
    nvprores_encode_params_default(&p);
    p.width = w;
    p.height = h;
    p.profile = profile;
    p.backend = NVPRORES_BACKEND_CPU;
    return p;
}

int decode(const std::vector<uint8_t>& pkt, NvProResImage& out, int precision = 0, int threads = 0)
{
    int e = 0;
    NvProResDecoder* dec = nvprores_decoder_create(NVPRORES_BACKEND_CPU, 0, threads, &e);
    if (!dec) return e;
    nvprores_decoder_set_precision(dec, precision);
    e = nvprores_decode(dec, pkt.data(), pkt.size(), &out);
    nvprores_decoder_destroy(dec);
    return e;
}

void test_basics()
{
    CHECK(std::strlen(nvprores_version()) > 0, "version");
    CHECK(std::strcmp(nvprores_error_string(NVPRORES_ERR_BUFFER_TOO_SMALL), "unknown error") != 0, "error string");
    CHECK(nvprores_profile_fourcc(NVPRORES_PROFILE_HQ) == 0x68637061u, "apch: %08x", nvprores_profile_fourcc(3));
    CHECK(nvprores_profile_fourcc(NVPRORES_PROFILE_4444XQ) == 0x78347061u, "ap4x");
    CHECK(nvprores_profile_fourcc(9) == 0, "bad profile fourcc");
    CHECK(nvprores_image_size(NVPRORES_FMT_YUV422P10, 1920, 1080) == 1920u * 1080 * 4, "422 size");
    CHECK(nvprores_image_size(NVPRORES_FMT_V210, 1920, 1080) == 5120u * 1080, "v210 size");
    CHECK(nvprores_image_size(NVPRORES_FMT_UYVY, 3, 2) == 16u, "uyvy odd");
    CHECK(nvprores_image_size(NVPRORES_FMT_NONE, 16, 16) == 0, "bad format");
    std::printf("basics ok\n");
}

void test_params()
{
    int e = 0;
    NvProResEncodeParams p = params(0, 16, 3);
    CHECK(!nvprores_encoder_create(&p, NVPRORES_FMT_YUV422P10, &e) && e == NVPRORES_ERR_INVALID_PARAMETER, "zero width");
    p = params(64, 64, 7);
    CHECK(!nvprores_encoder_create(&p, NVPRORES_FMT_YUV422P10, &e), "bad profile");
    p = params(64, 64, 3);
    p.mbs_per_slice = 3;
    CHECK(!nvprores_encoder_create(&p, NVPRORES_FMT_YUV422P10, &e), "mbs_per_slice 3");
    p = params(64, 64, 3);
    p.bits_per_mb = 50;
    CHECK(!nvprores_encoder_create(&p, NVPRORES_FMT_YUV422P10, &e), "bits_per_mb too small");
    p = params(64, 64, 3);
    p.qscale = 300;
    CHECK(!nvprores_encoder_create(&p, NVPRORES_FMT_YUV422P10, &e), "qscale range");
    p = params(64, 64, 3);
    CHECK(!nvprores_encoder_create(&p, 99, &e), "bad input format");

    // AUTO profile follows the input format
    p = params(64, 64, NVPRORES_PROFILE_AUTO);
    NvProResEncoder* enc = nvprores_encoder_create(&p, NVPRORES_FMT_YUVA444P10, &e);
    CHECK(enc && nvprores_encoder_profile(enc) == NVPRORES_PROFILE_4444, "auto 4444");
    nvprores_encoder_destroy(enc);
    enc = nvprores_encoder_create(&p, NVPRORES_FMT_V210, &e);
    CHECK(enc && nvprores_encoder_profile(enc) == NVPRORES_PROFILE_HQ, "auto hq");

    // wrong image for this encoder
    Buf other(NVPRORES_FMT_YUV422P10, 32, 64);
    uint8_t out[1 << 16];
    size_t n = 0;
    CHECK(nvprores_encode(enc, &other.img, out, sizeof(out), &n) == NVPRORES_ERR_INVALID_PARAMETER, "size mismatch");
    Buf c444(NVPRORES_FMT_YUV444P10, 64, 64);
    CHECK(nvprores_encode(enc, &c444.img, out, sizeof(out), &n) == NVPRORES_ERR_UNSUPPORTED_FORMAT, "444 into 422 encoder");
    Buf ok(NVPRORES_FMT_YUV422P10, 64, 64);
    CHECK(nvprores_encode(enc, &ok.img, out, 100, &n) == NVPRORES_ERR_BUFFER_TOO_SMALL && n > 100, "buffer too small");
    ok.img.memory = NVPRORES_MEMORY_DEVICE;
    CHECK(nvprores_encode(enc, &ok.img, out, sizeof(out), &n) == NVPRORES_ERR_NOT_IMPLEMENTED, "device image on cpu");
    CHECK(nvprores_encode_to_device(enc, &c444.img, out, sizeof(out), &n) != NVPRORES_OK, "to_device on cpu");
    nvprores_encoder_destroy(enc);

    // CUDA requested explicitly without a device
    if (nvprores_cuda_device_count() == 0) {
        p.backend = NVPRORES_BACKEND_CUDA;
        CHECK(!nvprores_encoder_create(&p, NVPRORES_FMT_YUV422P10, &e) && e == NVPRORES_ERR_NO_DEVICE, "cuda w/o device");
        p.backend = NVPRORES_BACKEND_AUTO;
        enc = nvprores_encoder_create(&p, NVPRORES_FMT_YUV422P10, &e);
        CHECK(enc && nvprores_encoder_backend(enc) == NVPRORES_BACKEND_CPU, "auto falls back to cpu");
        nvprores_encoder_destroy(enc);
        void* ptr = (void*)1;
        CHECK(nvprores_device_alloc(0, 16, &ptr) == NVPRORES_ERR_NO_DEVICE && !ptr, "device alloc w/o device");
        CHECK(nvprores_host_register(0, out, sizeof(out)) == NVPRORES_ERR_NO_DEVICE, "register w/o device");
        CHECK(nvprores_host_unregister(out) == NVPRORES_ERR_NO_DEVICE, "unregister w/o device");
    }
    CHECK(nvprores_host_register(0, nullptr, 16) == NVPRORES_ERR_INVALID_PARAMETER, "register null");
    CHECK(nvprores_host_register(0, out, 0) == NVPRORES_ERR_INVALID_PARAMETER, "register 0 bytes");
    CHECK(nvprores_host_unregister(nullptr) == NVPRORES_ERR_INVALID_PARAMETER, "unregister null");
    std::printf("params ok\n");
}

struct RoundTrip {
    const char* name;
    int w, h, in_fmt, profile, interlace, alpha_bits;
    double min_psnr;
};

void test_roundtrip()
{
    const RoundTrip cases[] = {
        { "hq",        320, 240, NVPRORES_FMT_YUV422P10, 3, 0, 16, 50 },
        { "proxy",     320, 240, NVPRORES_FMT_YUV422P10, 0, 0, 16, 36 },
        { "lt_odd",    333, 199, NVPRORES_FMT_YUV422P12, 1, 0, 16, 44 },
        { "hq_tff",    320, 243, NVPRORES_FMT_YUV422P10, 3, 1, 16, 50 },
        { "std_bff",   320, 240, NVPRORES_FMT_YUV422P10, 2, 2, 16, 46 },
        { "4444",      256, 144, NVPRORES_FMT_YUV444P12, 4, 0, 16, 50 },
        { "4444_a16",  256, 144, NVPRORES_FMT_YUVA444P10, 4, 0, 16, 50 },
        { "xq_a8",     256, 144, NVPRORES_FMT_YUVA444P12, 5, 0, 8, 50 },
        { "4444_a_tff",256, 145, NVPRORES_FMT_YUVA444P10, 4, 1, 16, 50 },
    };
    for (const RoundTrip& c : cases) {
        bool c444 = c.in_fmt == NVPRORES_FMT_YUV444P12 || c.in_fmt == NVPRORES_FMT_YUVA444P10 ||
                    c.in_fmt == NVPRORES_FMT_YUVA444P12;
        bool alpha = c.in_fmt == NVPRORES_FMT_YUVA444P10 || c.in_fmt == NVPRORES_FMT_YUVA444P12;
        int bits = (c.in_fmt == NVPRORES_FMT_YUV422P12 || c.in_fmt == NVPRORES_FMT_YUV444P12 ||
                    c.in_fmt == NVPRORES_FMT_YUVA444P12) ? 12 : 10;
        Buf src(c.in_fmt, c.w, c.h);
        fill_planar(src, bits, c444, alpha);
        NvProResEncodeParams p = params(c.w, c.h, c.profile);
        p.interlace = c.interlace;
        p.alpha_bits = c.alpha_bits;
        int e = 0;
        std::vector<uint8_t> pkt = encode(p, src.img, &e);
        CHECK(e == 0 && !pkt.empty(), "%s: encode %d", c.name, e);
        if (pkt.empty()) continue;

        NvProResFrameInfo fi;
        CHECK(nvprores_probe(pkt.data(), pkt.size(), &fi) == 0, "%s probe", c.name);
        CHECK(fi.width == c.w && fi.height == c.h, "%s probe size %dx%d", c.name, fi.width, fi.height);
        CHECK(fi.chroma_444 == (c444 ? 1 : 0), "%s probe chroma", c.name);
        CHECK(fi.interlace == c.interlace, "%s probe interlace %d", c.name, fi.interlace);
        CHECK(fi.alpha_bits == (alpha ? c.alpha_bits : 0), "%s probe alpha %d", c.name, fi.alpha_bits);
        CHECK(fi.frame_size == (int)pkt.size(), "%s frame size", c.name);
        CHECK(std::memcmp(fi.vendor, "Lavc", 4) == 0, "%s vendor", c.name);

        Buf dst(c.in_fmt, c.w, c.h, 0xEE);
        e = decode(pkt, dst.img, bits);
        CHECK(e == 0, "%s decode %d", c.name, e);
        int cw = c444 ? c.w : (c.w + 1) / 2;
        std::vector<double> ey, ec, ea;
        double amax = 0;
        for (int y = 0; y < c.h; y++) {
            for (int x = 0; x < c.w; x++) {
                ey.push_back((double)src.row16(0, y)[x] - dst.row16(0, y)[x]);
                if (alpha) {
                    double d = std::fabs((double)src.row16(3, y)[x] - dst.row16(3, y)[x]);
                    ea.push_back(d);
                    if (d > amax) amax = d;
                }
            }
            for (int x = 0; x < cw; x++) {
                ec.push_back((double)src.row16(1, y)[x] - dst.row16(1, y)[x]);
                ec.push_back((double)src.row16(2, y)[x] - dst.row16(2, y)[x]);
            }
        }
        double peak = (1 << bits) - 1;
        double py = psnr16(ey, peak), pc = psnr16(ec, peak);
        CHECK(py >= c.min_psnr && pc >= c.min_psnr, "%s psnr y %.2f c %.2f", c.name, py, pc);
        // 16-bit alpha is lossless (bar precision); 8-bit loses the low bits
        double alim = c.alpha_bits == 16 ? 0 : (bits == 12 ? 16 : 4);
        if (alpha) CHECK(amax <= alim, "%s alpha max error %.0f", c.name, amax);
        std::printf("roundtrip %-10s %6zu bytes  psnr y %.2f c %.2f%s\n", c.name, pkt.size(), py, pc,
                    alpha ? " alpha ok" : "");
    }
}

void test_packed_formats()
{
    // the same picture through every input format must give the same stream
    // where the formats carry the same information
    const int w = 190, h = 64;
    Buf planar(NVPRORES_FMT_YUV422P10, w, h);
    fill_planar(planar, 10, false, false);
    Buf p210(NVPRORES_FMT_P210, w, h), v210(NVPRORES_FMT_V210, w, h), p12(NVPRORES_FMT_YUV422P12, w, h);
    int cw = (w + 1) / 2;
    for (int y = 0; y < h; y++) {
        uint16_t* py = planar.row16(0, y);
        uint16_t* pu = planar.row16(1, y);
        uint16_t* pv = planar.row16(2, y);
        for (int x = 0; x < w; x++) {
            p210.row16(0, y)[x] = (uint16_t)(py[x] << 6);
            p12.row16(0, y)[x] = (uint16_t)((py[x] << 2) | 3);
        }
        for (int x = 0; x < cw; x++) {
            p210.row16(1, y)[2 * x] = (uint16_t)(pu[x] << 6);
            p210.row16(1, y)[2 * x + 1] = (uint16_t)(pv[x] << 6);
            p12.row16(1, y)[x] = (uint16_t)(pu[x] << 2);
            p12.row16(2, y)[x] = (uint16_t)(pv[x] << 2);
        }
        uint32_t* d = (uint32_t*)(v210.mem.data() + (size_t)y * v210.img.linesize[0]);
        for (int g = 0; g < (w + 5) / 6; g++) {
            auto Y = [&](int i) { int x = g * 6 + i; return (uint32_t)py[x < w ? x : w - 1]; };
            auto U = [&](int i) { int x = g * 3 + i; return (uint32_t)pu[x < cw ? x : cw - 1]; };
            auto V = [&](int i) { int x = g * 3 + i; return (uint32_t)pv[x < cw ? x : cw - 1]; };
            d[4 * g + 0] = U(0) | (Y(0) << 10) | (V(0) << 20);
            d[4 * g + 1] = Y(1) | (U(1) << 10) | (Y(2) << 20);
            d[4 * g + 2] = V(1) | (Y(3) << 10) | (U(2) << 20);
            d[4 * g + 3] = Y(4) | (V(2) << 10) | (Y(5) << 20);
        }
    }
    NvProResEncodeParams p = params(w, h, 3);
    int e1, e2, e3, e4;
    std::vector<uint8_t> a = encode(p, planar.img, &e1);
    std::vector<uint8_t> b = encode(p, p210.img, &e2);
    std::vector<uint8_t> c = encode(p, v210.img, &e3);
    std::vector<uint8_t> d = encode(p, p12.img, &e4);
    CHECK(!e1 && !e2 && !e3 && !e4, "encode %d %d %d %d", e1, e2, e3, e4);
    CHECK(a == b, "p210 differs from yuv422p10");
    CHECK(a == c, "v210 differs from yuv422p10");
    CHECK(a == d, "yuv422p12 differs from yuv422p10");

    // decoding to packed formats equals the planar decode, converted
    Buf ref(NVPRORES_FMT_YUV422P10, w, h), o210(NVPRORES_FMT_V210, w, h), uy(NVPRORES_FMT_UYVY, w, h),
        p16(NVPRORES_FMT_P216, w, h);
    CHECK(decode(a, ref.img, 10) == 0 && decode(a, o210.img, 10) == 0 && decode(a, uy.img, 10) == 0 &&
          decode(a, p16.img, 10) == 0, "decodes");
    int bad = 0;
    for (int y = 0; y < h; y++) {
        const uint32_t* v = (const uint32_t*)(o210.mem.data() + (size_t)y * o210.img.linesize[0]);
        const uint8_t* u = uy.mem.data() + (size_t)y * uy.img.linesize[0];
        for (int x = 0; x < w; x++) {
            int Y = ref.row16(0, y)[x];
            int g = x / 6, i = x % 6;
            static const int word[6] = { 0, 1, 1, 2, 3, 3 }, shift[6] = { 10, 0, 20, 10, 0, 20 };
            if ((int)((v[4 * g + word[i]] >> shift[i]) & 0x3ff) != Y) bad++;
            int y8 = u[(x / 2) * 4 + 1 + 2 * (x & 1)];
            if (y8 != ((Y + 2) >> 2 > 255 ? 255 : (Y + 2) >> 2)) bad++;
            int y16 = p16.row16(0, y)[x];
            if (y16 != ((Y << 6) | (Y >> 4))) bad++;
        }
    }
    CHECK(bad == 0, "%d packed output samples differ", bad);
    std::printf("formats ok\n");
}

void test_controls()
{
    const int w = 256, h = 128;
    Buf src(NVPRORES_FMT_YUV422P10, w, h);
    fill_planar(src, 10, false, false, 3);
    // fixed quantiser: every slice header carries it
    NvProResEncodeParams p = params(w, h, 2);
    p.qscale = 7;
    int e = 0;
    std::vector<uint8_t> pkt = encode(p, src.img, &e);
    CHECK(e == 0, "qscale encode");
    size_t pos = 8 + (size_t)((pkt[8] << 8) | pkt[9]);
    int ns = (pkt[pos + 5] << 8) | pkt[pos + 6];
    size_t sl = pos + 8 + 2 * (size_t)ns;
    int wrong = 0;
    for (int i = 0; i < ns; i++) {
        if (pkt[sl + 1] != 7) wrong++;
        sl += (size_t)((pkt[pos + 8 + 2 * i] << 8) | pkt[pos + 9 + 2 * i]);
    }
    CHECK(ns == 16 * 8 / 8 && wrong == 0, "%d slices, %d with another quantiser", ns, wrong);

    // more bits per MB, larger frame; thread count does not change output
    p = params(w, h, 1);
    std::vector<uint8_t> lo = encode(p, src.img, &e);
    p.bits_per_mb = 4000;
    std::vector<uint8_t> hi = encode(p, src.img, &e);
    CHECK(hi.size() > lo.size(), "bits_per_mb: %zu vs %zu", hi.size(), lo.size());
    p.threads = 1;
    std::vector<uint8_t> t1 = encode(p, src.img, &e);
    p.threads = 7;
    std::vector<uint8_t> t7 = encode(p, src.img, &e);
    CHECK(t1 == t7 && t1 == hi, "thread count changes output");
    for (int mbs : { 1, 2, 4, 8 }) {
        p = params(w, h, 3);
        p.mbs_per_slice = mbs;
        std::vector<uint8_t> s = encode(p, src.img, &e);
        Buf d(NVPRORES_FMT_YUV422P10, w, h);
        CHECK(e == 0 && decode(s, d.img) == 0, "mbs_per_slice %d", mbs);
    }
    // colour and vendor fields
    p = params(w, h, 3);
    p.color_primaries = 9;
    p.color_trc = 16;
    p.color_matrix = 9;
    std::memcpy(p.vendor, "nvpr", 4);
    pkt = encode(p, src.img, &e);
    NvProResFrameInfo fi;
    CHECK(nvprores_probe(pkt.data(), pkt.size(), &fi) == 0 && std::memcmp(fi.vendor, "nvpr", 4) == 0,
          "vendor");
    CHECK(fi.color_primaries == 9 && fi.color_trc == 16 && fi.color_matrix == 9, "colours %d %d %d",
          fi.color_primaries, fi.color_trc, fi.color_matrix);
    // codes ProRes does not define are written unchanged (FFmpeg 9.1)
    p.color_primaries = 4;
    p.color_trc = 4;
    p.color_matrix = 4;
    pkt = encode(p, src.img, &e);
    CHECK(nvprores_probe(pkt.data(), pkt.size(), &fi) == 0 && fi.color_primaries == 4 &&
          fi.color_trc == 4 && fi.color_matrix == 4, "raw colours %d %d %d", fi.color_primaries,
          fi.color_trc, fi.color_matrix);
    p.color_trc = 256;
    pkt = encode(p, src.img, &e);
    CHECK(e == NVPRORES_ERR_INVALID_PARAMETER, "colour code 256 accepted");
    std::printf("controls ok\n");
}

void test_damage()
{
    const int w = 128, h = 64;
    Buf src(NVPRORES_FMT_YUV422P10, w, h);
    fill_planar(src, 10, false, false);
    int e = 0;
    std::vector<uint8_t> pkt = encode(params(w, h, 3), src.img, &e);
    Buf d(NVPRORES_FMT_YUV422P10, w, h);
    std::vector<uint8_t> cut(pkt.begin(), pkt.begin() + 20);
    CHECK(decode(cut, d.img) == NVPRORES_ERR_INVALID_DATA, "truncated header");
    std::vector<uint8_t> junk(pkt.size(), 0x55);
    CHECK(decode(junk, d.img) == NVPRORES_ERR_INVALID_DATA, "junk");
    std::vector<uint8_t> half(pkt.begin(), pkt.begin() + (long)pkt.size() / 2);
    e = decode(half, d.img);
    CHECK(e == NVPRORES_ERR_INVALID_DATA || e == NVPRORES_ERR_SLICE_ERRORS, "half packet: %d", e);
    // flip bits everywhere: must never crash, may report errors
    uint32_t s = 1;
    for (int i = 0; i < 200; i++) {
        std::vector<uint8_t> b = pkt;
        s = s * 1103515245u + 12345u;
        b[(s >> 8) % b.size()] ^= (uint8_t)(1u << (s % 8));
        e = decode(b, d.img);
        CHECK(e == 0 || e == NVPRORES_ERR_INVALID_DATA || e == NVPRORES_ERR_SLICE_ERRORS, "flip %d: %d", i, e);
    }
    Buf wrong(NVPRORES_FMT_YUV444P10, w, h);
    CHECK(decode(pkt, wrong.img) == NVPRORES_ERR_UNSUPPORTED_FORMAT, "444 output for 422 stream");
    Buf small(NVPRORES_FMT_YUV422P10, w, h - 2);
    CHECK(decode(pkt, small.img) == NVPRORES_ERR_INVALID_PARAMETER, "size mismatch");
    std::printf("damage ok\n");
}

} // namespace

// QDiv against the hardware divide: every divisor up to 2^15 (quantisers
// reach 63 * 128) and every numerator magnitude below 2^16, then signed
// numerators and divisors over a sample.
void test_qdiv()
{
    long long bad = 0;
    for (int d = 1; d <= 32768; d++) {
        nvpr::QDiv qd;
        qd.init(d);
        for (uint32_t x = 0; x < 65536; x++)
            if (qd.uquot(x) != x / (uint32_t)d) bad++;
    }
    CHECK(bad == 0, "qdiv unsigned: %lld mismatches", bad);
    bad = 0;
    for (int d = -300; d <= 300; d++) {
        if (!d) continue;
        nvpr::QDiv qd;
        qd.init(d);
        for (int x = -65535; x <= 65535; x++)
            if (qd.quot(x) != x / d || qd.abs_rem(x) != (x < 0 ? -x : x) % d) bad++;
    }
    for (int d = 1; d <= 32768; d += 97) {
        nvpr::QDiv qd;
        qd.init(d);
        for (int x = -65535; x <= 65535; x++)
            if (qd.quot(x) != x / d || qd.abs_rem(x) != (x < 0 ? -x : x) % d) bad++;
    }
    CHECK(bad == 0, "qdiv signed: %lld mismatches", bad);
}

// The coder's two coefficient layouts (BlockMajor on the CPU, ScanMajor on
// the GPU) must give the same estimates and bitstreams, the overquant lower
// bounds must never exceed the estimate, and the packed codebook lookups
// must match proresdata.c.
void test_coder_paths()
{
    using namespace nvpr;
    static const uint8_t scan[64] = {
         0,  1,  8,  9,  2,  3, 10, 11, 16, 17, 24, 25, 18, 19, 26, 27,
         4,  5, 12, 20, 13,  6,  7, 14, 21, 28, 29, 22, 15, 23, 30, 31,
        32, 33, 40, 48, 41, 34, 35, 42, 49, 56, 57, 50, 43, 36, 37, 44,
        51, 58, 59, 52, 45, 38, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63 };
    static const uint8_t run_ref[16] = { 0x06, 0x06, 0x05, 0x05, 0x04, 0x29, 0x29, 0x29,
                                         0x29, 0x28, 0x28, 0x28, 0x28, 0x28, 0x28, 0x4C };
    static const uint8_t lev_ref[10] = { 0x04, 0x0A, 0x05, 0x06, 0x04, 0x28, 0x28, 0x28, 0x28, 0x4C };
    static const uint8_t dc_ref[7] = { 0x04, 0x28, 0x28, 0x4D, 0x4D, 0x70, 0x70 };
    int bad = 0;
    for (int i = 0; i < 16; i++) bad += run_to_cb(i) != run_ref[i];
    for (int i = 0; i < 10; i++) bad += lev_to_cb(i) != lev_ref[i];
    for (int i = 0; i < 7; i++) bad += dc_codebook(i) != dc_ref[i];
    CHECK(bad == 0, "codebook tables: %d mismatches", bad);

    // vlc_codeword (the GPU warp coder's form) writes what encode_vlc writes
    // and is as long as estimate_vlc says, for every codebook in use.
    {
        std::vector<uint32_t> books = { FIRST_DC_CB };
        for (int i = 0; i < 8; i++) books.push_back(dc_codebook(i));
        for (int i = 0; i < 16; i++) books.push_back(run_to_cb(i));
        for (int i = 0; i < 10; i++) books.push_back(lev_to_cb(i));
        long long cw_bad = 0;
        for (uint32_t cb : books) {
            for (int val = 0; val < (1 << 17); val++) {
                uint8_t o1[16] = { 0 }, o2[16] = { 0 };
                BitWriter w1, w2;
                w1.init(o1, sizeof(o1));
                w2.init(o2, sizeof(o2));
                w1.put(3, 5);   // start off byte alignment
                w2.put(3, 5);
                encode_vlc(w1, cb, val);
                int len = 0;
                const uint32_t v = vlc_codeword(cb, val, &len);
                if (len > 32) {
                    w2.put(len - 32, 0);
                    w2.put(32, v);
                } else {
                    w2.put(len, v);
                }
                w1.flush();
                w2.flush();
                cw_bad += len != estimate_vlc(cb, val) || v >= (1u << 18) || w1.pos != w2.pos ||
                          std::memcmp(o1, o2, w1.pos) != 0 || (len < 32 && (v >> len));
            }
        }
        CHECK(cw_bad == 0, "vlc_codeword vs encode_vlc: %lld mismatches", cw_bad);
    }

    // alpha_diff_code / alpha_run_code write what put_alpha_diff /
    // put_alpha_run write; the diff code is as long as est_alpha_diff.
    {
        long long a_bad = 0;
        auto same = [&](auto put_ref, uint32_t v, int len) {
            uint8_t o1[8] = { 0 }, o2[8] = { 0 };
            BitWriter w1, w2;
            w1.init(o1, sizeof(o1));
            w2.init(o2, sizeof(o2));
            w1.put(3, 5);
            w2.put(3, 5);
            put_ref(w1);
            w2.put(len, v);
            w1.flush();
            w2.flush();
            return w1.pos == w2.pos && std::memcmp(o1, o2, w1.pos) == 0 && (len >= 32 || !(v >> len));
        };
        for (int abits : { 8, 16 }) {
            const int mask = (1 << abits) - 1;
            const int step = abits == 8 ? 1 : 97;   // 16-bit: a sample of pairs
            for (int cur = 0; cur <= mask; cur += step)
                for (int prev = 0; prev <= mask; prev += step) {
                    for (int pv : { prev, (cur + 1) & mask, (cur - 1) & mask, (cur + 64) & mask }) {
                        int len = 0;
                        const uint32_t v = alpha_diff_code(cur, pv, abits, &len);
                        a_bad += len != est_alpha_diff(cur, pv, abits) ||
                                 !same([&](BitWriter& w) { put_alpha_diff(w, cur, pv, abits); }, v, len);
                    }
                }
        }
        for (int run = 0; run < 0x8000; run++) {
            int len = 0;
            const uint32_t v = alpha_run_code(run, &len);
            a_bad += !same([&](BitWriter& w) { put_alpha_run(w, run); }, v, len);
        }
        CHECK(a_bad == 0, "alpha codewords vs put_alpha_*: %lld mismatches", a_bad);
    }

    uint8_t mat[64];
    for (int k = 0; k < 64; k++) mat[k] = (uint8_t)(4 + (k * 7) % 60);
    mat[5] = 1;     // the extremes a byte allows
    mat[60] = 255;
    uint32_t seed = 12345;
    auto rnd = [&seed]() { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
    int layout_bad = 0, bound_bad = 0, upto_bad = 0, nz_bad = 0, cases = 0;
    for (int bps : { 2, 4, 6, 8, 12, 16, 32 }) {
        const int n = bps <= 8 ? 8 : (bps <= 16 ? 16 : 32);   // slot size, as on the GPU
        for (int amp : { 0, 3, 40, 600, 9000, 32767 }) {
            std::vector<int16_t> bm((size_t)bps * 64), sm((size_t)n * 64, 0);
            for (int b = 0; b < bps; b++)
                for (int k = 0; k < 64; k++) {
                    int v = amp ? (int)(rnd() % (2u * amp + 1)) - amp : 0;
                    if (k == 0) v = 0x4000 + (int)(rnd() % 8192) - 4096;   // DC around mid grey
                    if (rnd() % 4 == 0 && k) v = 0;                         // runs of zeros
                    bm[(size_t)b * 64 + k] = sm[(size_t)k * n + b] = (int16_t)v;
                }
            const BlockMajor cb{ bm.data() };
            const ScanMajor cs{ sm.data(), n };
            int est[129];
            for (int q = 1; q <= 128; q++) {
                int e1 = 0, e2 = 0;
                est[q] = estimate_plane(&e1, cb, bps, scan, mat, q);
                layout_bad += estimate_plane(&e2, cs, bps, scan, mat, q) != est[q] || e1 != e2;
                uint8_t o1[16384], o2[16384];
                BitWriter w1, w2;
                w1.init(o1, sizeof(o1));
                w2.init(o2, sizeof(o2));
                encode_plane(w1, cb, bps, scan, mat, q);
                encode_plane(w2, cs, bps, scan, mat, q);
                layout_bad += w1.pos != w2.pos || std::memcmp(o1, o2, w1.pos) != 0 ||
                              (int)w1.pos * 8 != est[q];
                bound_bad += bound_plane(cs, bps, scan, mat, q) > est[q];
                cases++;
            }
            // nonzero_upto: one pass gives count_nonzero_ac at every q, and
            // the GPU's bound from those counts (ac_bound_counts)
            {
                int hist[NZ_ALWAYS + 1] = { 0 }, z = 0;
                for (int i = 1; i < 64; i++)
                    for (int b = 0; b < bps; b++) {
                        hist[nonzero_upto(cs.at(b, scan[i]), mat[scan[i]])]++;
                        z += mat[scan[i]] == 0;
                    }
                int above[NZ_ALWAYS + 2] = { 0 };
                for (int q = NZ_ALWAYS; q >= 1; q--) {
                    above[q] = above[q + 1] + hist[q];
                    if (q <= 128) nz_bad += above[q] != count_nonzero_ac(cs, bps, scan, mat, q);
                }
                struct Above {
                    const int* a;
                    int operator()(int b) const { return a[b]; }
                } ab{ above };
                for (int q = 1; q <= 128; q++) {
                    int dummy = 0;
                    const int acb = ac_bound_counts(ab, z, q);
                    const int dc = estimate_dcs(&dummy, cs, bps, qm_at(mat, 0, q));
                    bound_bad += acb > ac_bound_bits(cs, bps, scan, mat, q) ||
                                 ((dc + acb + 7) & ~7) > est[q];
                }
            }
            for (int q = 1; q <= 128; q++) {
                const int ub = bound_plane_upto(cs, bps, scan, mat, q);
                for (int q2 = 1; q2 <= q; q2++) upto_bad += ub > est[q2];
            }
        }
    }
    int lev_bad = 0;
    for (int level = 1; level < 65536; level++) {
        int m = 1 << 30;
        for (int i = 0; i < 12; i++) m = pr_min(m, estimate_vlc(lev_to_cb(i), level - 1));
        lev_bad += level_bits_min(level) != m;
    }
    CHECK(lev_bad == 0, "level_bits_min vs the level codebooks: %d differ", lev_bad);
    CHECK(layout_bad == 0, "block-major vs scan-major coder: %d of %d differ", layout_bad, cases);
    CHECK(bound_bad == 0, "bound_plane over the estimate: %d of %d", bound_bad, cases);
    CHECK(upto_bad == 0, "bound_plane_upto over an estimate: %d", upto_bad);
    CHECK(nz_bad == 0, "nonzero_upto counts vs count_nonzero_ac: %d differ", nz_bad);
}

// submit/retrieve on the CPU backend: same packets as nvprores_encode, in
// order, with the queue rules of the header.
void test_async()
{
    const int w = 96, h = 64, n = 5;
    std::vector<Buf> src;
    for (int i = 0; i < n; i++) {
        src.emplace_back(NVPRORES_FMT_YUV422P10, w, h);
        fill_planar(src.back(), 10, false, false, i);
    }
    NvProResEncodeParams p = params(w, h, NVPRORES_PROFILE_HQ);
    std::vector<std::vector<uint8_t>> ref;
    for (int i = 0; i < n; i++) {
        int e = 0;
        ref.push_back(encode(p, src[i].img, &e));
        CHECK(e == 0, "sync encode %d: %d", i, e);
    }
    for (int depth : { 0, 1, 2, 3, 9 }) {
        p.queue_depth = depth;
        int e = 0;
        NvProResEncoder* enc = nvprores_encoder_create(&p, NVPRORES_FMT_YUV422P10, &e);
        CHECK(enc, "create depth %d: %d", depth, e);
        if (!enc) continue;
        const int d = depth < 1 ? 1 : depth > 8 ? 8 : depth;
        NvProResPacket pk;
        CHECK(nvprores_encode_retrieve(enc, 1, &pk) == NVPRORES_ERR_INVALID_PARAMETER, "retrieve empty");
        int next = 0, got = 0;
        while (got < n) {
            // fill the queue, then check it is full
            while (next < n && nvprores_encode_pending(enc) < d) {
                e = nvprores_encode_submit(enc, &src[next].img, (void*)(intptr_t)(next + 1));
                CHECK(e == 0, "submit %d: %d", next, e);
                next++;
            }
            if (next < n) {
                e = nvprores_encode_submit(enc, &src[next].img, nullptr);
                CHECK(e == NVPRORES_ERR_AGAIN, "submit on a full queue: %d", e);
                std::vector<uint8_t> tmp(nvprores_encoder_max_frame_size(enc));
                size_t bytes = 0;
                e = nvprores_encode(enc, &src[0].img, tmp.data(), tmp.size(), &bytes);
                CHECK(e == NVPRORES_ERR_INVALID_PARAMETER, "sync encode while queued: %d", e);
            }
            e = nvprores_encode_retrieve(enc, got & 1, &pk);
            if (e == NVPRORES_ERR_AGAIN) continue;
            CHECK(e == 0, "retrieve %d: %d", got, e);
            CHECK(pk.opaque == (void*)(intptr_t)(got + 1), "frame order at %d", got);
            CHECK(pk.size == ref[got].size() && std::memcmp(pk.data, ref[got].data(), pk.size) == 0,
                  "depth %d frame %d differs from nvprores_encode", depth, got);
            got++;
        }
        CHECK(nvprores_encode_pending(enc) == 0, "pending after drain");
        // sync encoding works again once drained
        std::vector<uint8_t> tmp(nvprores_encoder_max_frame_size(enc));
        size_t bytes = 0;
        CHECK(nvprores_encode(enc, &src[1].img, tmp.data(), tmp.size(), &bytes) == 0 &&
                  bytes == ref[1].size() && std::memcmp(tmp.data(), ref[1].data(), bytes) == 0,
              "sync encode after async");
        // destroy with frames still queued
        nvprores_encode_submit(enc, &src[0].img, nullptr);
        nvprores_encoder_destroy(enc);
    }
    // packets whose memory the caller keeps, past the encoder's life
    p.queue_depth = 2;
    int e = 0;
    NvProResEncoder* enc = nvprores_encoder_create(&p, NVPRORES_FMT_YUV422P10, &e);
    {
        NvProResPacket pk;
        NvProResPacketBuffer* buf = (NvProResPacketBuffer*)&pk;
        CHECK(nvprores_encode_retrieve_buffer(enc, 1, &pk, &buf) == NVPRORES_ERR_INVALID_PARAMETER &&
                  !buf,
              "retrieve_buffer empty");
        std::vector<std::pair<NvProResPacketBuffer*, NvProResPacket>> held;
        for (int i = 0; i < n; i++) {
            CHECK(nvprores_encode_submit(enc, &src[i].img, (void*)(intptr_t)(i + 1)) == 0, "submit %d", i);
            if (nvprores_encode_pending(enc) == 2 || i == n - 1) {
                while (nvprores_encode_pending(enc)) {
                    e = nvprores_encode_retrieve_buffer(enc, 1, &pk, &buf);
                    CHECK(e == 0 && buf, "retrieve_buffer: %d", e);
                    if (buf) held.push_back({ buf, pk });
                }
            }
        }
        nvprores_encoder_destroy(enc);
        CHECK(held.size() == (size_t)n, "retrieve_buffer: %zu packets", held.size());
        for (size_t i = 0; i < held.size(); i++) {
            const NvProResPacket& q = held[i].second;
            bool pad = true;
            for (int k = 0; k < NVPRORES_PACKET_PADDING; k++) pad = pad && q.data[q.size + k] == 0;
            CHECK(q.opaque == (void*)(intptr_t)(i + 1) && q.size == ref[i].size() &&
                      std::memcmp(q.data, ref[i].data(), q.size) == 0 && pad,
                  "retrieve_buffer frame %zu", i);
            nvprores_packet_buffer_release(held[i].first);
        }
    }
    // decode frames in flight on the CPU backend (emulated): same frames,
    // same order, the queue rules
    {
        NvProResDecoder* dec = nvprores_decoder_create(NVPRORES_BACKEND_CPU, 0, 0, &e);
        CHECK(nvprores_decoder_set_queue_depth(dec, 0) == NVPRORES_ERR_INVALID_PARAMETER &&
                  nvprores_decoder_set_queue_depth(dec, 9) == NVPRORES_ERR_INVALID_PARAMETER &&
                  nvprores_decoder_set_queue_depth(dec, 2) == 0,
              "decoder queue depth");
        CHECK(nvprores_decode_retrieve(dec, 1, nullptr) == NVPRORES_ERR_INVALID_PARAMETER,
              "decode retrieve empty");
        std::vector<Buf> outs;
        outs.reserve(n);   // images point into each Buf
        for (int i = 0; i < n; i++) outs.emplace_back(NVPRORES_FMT_YUV422P10, w, h);
        int got = 0;
        for (int i = 0; i < n; i++) {
            if (nvprores_decode_pending(dec) == 2) {
                void* op = nullptr;
                CHECK(nvprores_decode_retrieve(dec, 1, &op) == 0 && op == (void*)(intptr_t)(got + 1),
                      "decode retrieve %d", got);
                got++;
            }
            CHECK(nvprores_decode_submit(dec, ref[i].data(), ref[i].size(), &outs[i].img,
                                         (void*)(intptr_t)(i + 1)) == 0,
                  "decode submit %d", i);
            if (nvprores_decode_pending(dec) == 2) {
                CHECK(nvprores_decode_submit(dec, ref[i].data(), ref[i].size(), &outs[i].img, nullptr) ==
                          NVPRORES_ERR_AGAIN,
                      "decode submit on a full queue");
                CHECK(nvprores_decode(dec, ref[i].data(), ref[i].size(), &outs[i].img) ==
                          NVPRORES_ERR_INVALID_PARAMETER,
                      "sync decode while queued");
                CHECK(nvprores_decoder_set_queue_depth(dec, 3) == NVPRORES_ERR_INVALID_PARAMETER,
                      "depth change while queued");
            }
        }
        while (nvprores_decode_pending(dec)) {
            void* op = nullptr;
            CHECK(nvprores_decode_retrieve(dec, 1, &op) == 0 && op == (void*)(intptr_t)(got + 1),
                  "decode retrieve %d", got);
            got++;
        }
        for (int i = 0; i < n; i++) {
            Buf sync(NVPRORES_FMT_YUV422P10, w, h);
            CHECK(decode(ref[i], sync.img) == 0 && sync.mem == outs[i].mem, "decode async frame %d", i);
        }
        nvprores_decoder_destroy(dec);
    }
    // wrong-size image: rejected without queueing
    enc = nvprores_encoder_create(&p, NVPRORES_FMT_YUV422P10, &e);
    Buf small(NVPRORES_FMT_YUV422P10, w / 2, h);
    CHECK(nvprores_encode_submit(enc, &small.img, nullptr) == NVPRORES_ERR_INVALID_PARAMETER &&
              nvprores_encode_pending(enc) == 0,
          "bad image queued");
    nvprores_encoder_destroy(enc);
    std::printf("async ok\n");
}

int main()
{
    test_qdiv();
    test_coder_paths();
    test_basics();
    test_params();
    test_roundtrip();
    test_packed_formats();
    test_controls();
    test_damage();
    test_async();
    std::printf("%d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
