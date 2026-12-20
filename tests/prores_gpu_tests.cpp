// SPDX-License-Identifier: LGPL-2.1-or-later
/*
 * CUDA backend verification against the CPU backend, and CUDA benchmark.
 *
 *   prores_gpu_tests verify [--quick]   every case must give identical
 *                                       packets (encode) and samples (decode)
 *   prores_gpu_tests bench [WxH] [frames] [yuv422p10|yuva444p10]
 *
 * Needs a CUDA device. tools/gpu_bench.sh also runs `verify` with
 * NVPRORES_CUDA_GRAPHS=0, with NVPRORES_CUDA_PACKET_BYTES=4096 (every
 * encoder then takes the regrow-and-recode path on its first frame) and with
 * NVPRORES_CUDA_DECODE_CHUNK_SLICES=3 (the decoder then works in chunks of 3
 * slices, as it does on its own for frames too large for the L2 cache).
 */
#include "nvprores.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

#define EXPECT(cond, ...)                                                                     \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::printf("  FAIL %s:%d: ", __FILE__, __LINE__);                                \
            std::printf(__VA_ARGS__);                                                         \
            std::printf("\n");                                                                \
            g_fail++;                                                                         \
        }                                                                                     \
    } while (0)

uint32_t lcg(uint32_t& s)
{
    s = s * 1664525u + 1013904223u;
    return s >> 8;
}

// Full-range white noise over the right half (cases with white_noise): no
// quantiser fits the rate budget there, so the overquant search runs to its
// end (q = 128).
bool g_white_noise = false;

// 16-bit test pattern: gradients, a moving hard-edged box, fine checker and
// noise whose strength varies across the frame (exercises every quantiser).
void sample(int x, int y, int frame, int w, int h, uint32_t& seed, int out[4])
{
    if (g_white_noise && 2 * x >= w) {
        for (int c = 0; c < 4; c++) out[c] = (int)(lcg(seed) & 0xffff);
        return;
    }
    int noise_amp = (x * 4 / (w > 0 ? w : 1)) * 2600;
    int n = noise_amp ? (int)(lcg(seed) % (unsigned)(noise_amp + 1)) - noise_amp / 2 : 0;
    int bx = (frame * 13) % (w > 32 ? w - 16 : 1), by = (frame * 7) % (h > 32 ? h - 16 : 1);
    bool box = x >= bx && x < bx + 24 && y >= by && y < by + 20;
    int yv = 6000 + x * 50000 / (w > 1 ? w : 1) + ((x ^ y) & 4 ? 1500 : 0) + n;
    if (box) yv = 62000;
    int u = 32768 + (y * 20000 / (h > 1 ? h : 1)) - 10000 + n / 2;
    int v = 32768 - (x * 16000 / (w > 1 ? w : 1)) + 8000 + ((frame & 1) ? 900 : -900);
    int a = (x + y + frame * 5) % 97 < 40 ? 65535 : (x * 65535 / (w > 1 ? w : 1));
    if ((y / 8) % 5 == 2) a = 0;
    auto clip = [](int t) { return t < 0 ? 0 : (t > 65535 ? 65535 : t); };
    out[0] = clip(yv); out[1] = clip(u); out[2] = clip(v); out[3] = clip(a);
}

bool fmt_444(int f)
{
    return f == NVPRORES_FMT_YUV444P10 || f == NVPRORES_FMT_YUVA444P10 ||
           f == NVPRORES_FMT_YUV444P12 || f == NVPRORES_FMT_YUVA444P12;
}
bool fmt_alpha(int f)
{
    return f == NVPRORES_FMT_YUVA422P10 || f == NVPRORES_FMT_YUVA444P10 ||
           f == NVPRORES_FMT_YUVA422P12 || f == NVPRORES_FMT_YUVA444P12;
}
int fmt_bits(int f) { return f >= NVPRORES_FMT_YUV422P12 && f <= NVPRORES_FMT_YUVA444P12 ? 12 : 10; }

struct Image {
    std::vector<uint8_t> buf;
    NvProResImage img;
};

Image make_image(int format, int w, int h, int frame)
{
    Image im;
    im.buf.assign(nvprores_image_size(format, w, h), 0);
    nvprores_image_fill(&im.img, format, w, h, im.buf.data(), NVPRORES_MEMORY_HOST);
    NvProResImage& I = im.img;
    uint32_t seed = 12345u + (uint32_t)frame * 7919u;
    std::vector<int> s((size_t)w * h * 4);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) sample(x, y, frame, w, h, seed, &s[((size_t)y * w + x) * 4]);
    auto S = [&](int x, int y, int c) { return s[((size_t)y * w + x) * 4 + c]; };
    // chroma at even positions for 4:2:2
    auto C = [&](int cx, int y, int c, bool full) { return S(full ? cx : 2 * cx, y, c); };
    int cw = (w + 1) / 2;
    for (int y = 0; y < h; y++) {
        if (format >= NVPRORES_FMT_YUV422P10 && format <= NVPRORES_FMT_YUVA444P12) {
            int sh = 16 - fmt_bits(format);
            bool full = fmt_444(format);
            uint16_t* py = (uint16_t*)((uint8_t*)I.data[0] + (size_t)y * I.linesize[0]);
            uint16_t* pu = (uint16_t*)((uint8_t*)I.data[1] + (size_t)y * I.linesize[1]);
            uint16_t* pv = (uint16_t*)((uint8_t*)I.data[2] + (size_t)y * I.linesize[2]);
            for (int x = 0; x < w; x++) py[x] = (uint16_t)(S(x, y, 0) >> sh);
            for (int x = 0; x < (full ? w : cw); x++) {
                pu[x] = (uint16_t)(C(x, y, 1, full) >> sh);
                pv[x] = (uint16_t)(C(x, y, 2, full) >> sh);
            }
            if (fmt_alpha(format)) {
                uint16_t* pa = (uint16_t*)((uint8_t*)I.data[3] + (size_t)y * I.linesize[3]);
                for (int x = 0; x < w; x++) pa[x] = (uint16_t)(S(x, y, 3) >> sh);
            }
        } else if (format == NVPRORES_FMT_P210 || format == NVPRORES_FMT_P216) {
            uint16_t mask = format == NVPRORES_FMT_P210 ? 0xffc0 : 0xffff;
            uint16_t* py = (uint16_t*)((uint8_t*)I.data[0] + (size_t)y * I.linesize[0]);
            uint16_t* puv = (uint16_t*)((uint8_t*)I.data[1] + (size_t)y * I.linesize[1]);
            for (int x = 0; x < w; x++) py[x] = (uint16_t)(S(x, y, 0) & mask);
            for (int x = 0; x < cw; x++) {
                puv[2 * x] = (uint16_t)(C(x, y, 1, false) & mask);
                puv[2 * x + 1] = (uint16_t)(C(x, y, 2, false) & mask);
            }
        } else if (format == NVPRORES_FMT_UYVY) {
            uint8_t* p = (uint8_t*)I.data[0] + (size_t)y * I.linesize[0];
            for (int x = 0; x < cw; x++) {
                p[4 * x + 0] = (uint8_t)(C(x, y, 1, false) >> 8);
                p[4 * x + 1] = (uint8_t)(S(2 * x, y, 0) >> 8);
                p[4 * x + 2] = (uint8_t)(C(x, y, 2, false) >> 8);
                p[4 * x + 3] = (uint8_t)(S(2 * x + 1 < w ? 2 * x + 1 : 2 * x, y, 0) >> 8);
            }
        } else if (format == NVPRORES_FMT_V210) {
            uint32_t* p = (uint32_t*)((uint8_t*)I.data[0] + (size_t)y * I.linesize[0]);
            int groups = (w + 5) / 6;
            for (int g = 0; g < groups; g++) {
                uint32_t ys[6], cb[3], cr[3];
                for (int i = 0; i < 6; i++) {
                    int x = g * 6 + i;
                    ys[i] = (uint32_t)(S(x < w ? x : w - 1, y, 0) >> 6);
                }
                for (int i = 0; i < 3; i++) {
                    int x = g * 3 + i;
                    if (x >= cw) x = cw - 1;
                    cb[i] = (uint32_t)(C(x, y, 1, false) >> 6);
                    cr[i] = (uint32_t)(C(x, y, 2, false) >> 6);
                }
                p[4 * g + 0] = cb[0] | (ys[0] << 10) | (cr[0] << 20);
                p[4 * g + 1] = ys[1] | (cb[1] << 10) | (ys[2] << 20);
                p[4 * g + 2] = cr[1] | (ys[3] << 10) | (cb[2] << 20);
                p[4 * g + 3] = ys[4] | (cr[2] << 10) | (ys[5] << 20);
            }
        }
    }
    return im;
}

const char* fmt_name(int f)
{
    static const char* n[] = { "none", "yuv422p10", "yuv444p10", "yuva422p10", "yuva444p10", "yuv422p12",
                               "yuv444p12", "yuva422p12", "yuva444p12", "p210", "p216", "v210",
                               "uyvy" };
    return f >= 0 && f < (int)(sizeof(n) / sizeof(n[0])) ? n[f] : "?";
}

struct Case {
    const char* name;
    int w, h;
    int format;
    int profile;
    int alpha_bits;
    int interlace;
    int mbs;
    int qscale;
    int bits_per_mb;
    int quant_matrix;
    bool quick;
    bool white_noise;
};

// Device copies of a host image, for the device-memory entry points.
struct DeviceImage {
    void* mem = nullptr;
    NvProResImage img;
    ~DeviceImage() { nvprores_device_free(mem); }
    bool init(const NvProResImage& like)
    {
        size_t n = nvprores_image_size(like.format, like.width, like.height);
        if (nvprores_device_alloc(0, n, &mem)) return false;
        nvprores_image_fill(&img, like.format, like.width, like.height, mem, NVPRORES_MEMORY_DEVICE);
        return true;
    }
};

// Page-locked host copies, for the direct DMA paths.
struct PinnedBuffer {
    void* mem = nullptr;
    size_t size = 0;
    ~PinnedBuffer() { nvprores_host_free(mem); }
    bool init(size_t n)
    {
        size = n;
        return nvprores_host_alloc(0, n, &mem) == 0;
    }
    uint8_t* data() const { return static_cast<uint8_t*>(mem); }
};

// Ordinary page-aligned host memory, page-locked with nvprores_host_register
// (whole pages, so two buffers never share one).
struct RegisteredBuffer {
    void* mem = nullptr;
    bool registered = false;
    ~RegisteredBuffer()
    {
        if (registered) nvprores_host_unregister(mem);
        std::free(mem);
    }
    bool init(size_t n)
    {
        const size_t page = 4096;
        mem = std::aligned_alloc(page, (n + page - 1) / page * page);
        registered = mem && nvprores_host_register(0, mem, n) == 0;
        return registered;
    }
    uint8_t* data() const { return static_cast<uint8_t*>(mem); }
};

// Range of slice quantisers used in a packet (to show which rate control
// paths a case exercised).
void quant_range(const std::vector<uint8_t>& pkt, int* lo, int* hi)
{
    *lo = 1000;
    *hi = -1;
    if (pkt.size() < 10) return;
    size_t pos = 8 + (size_t)((pkt[8] << 8) | pkt[9]);
    while (pos + 8 <= pkt.size()) {
        uint32_t pic_size = ((uint32_t)pkt[pos + 1] << 24) | (pkt[pos + 2] << 16) | (pkt[pos + 3] << 8) | pkt[pos + 4];
        int ns = (pkt[pos + 5] << 8) | pkt[pos + 6];
        size_t idx = pos + 8, sl = idx + 2 * (size_t)ns;
        for (int i = 0; i < ns && sl + 2 <= pkt.size(); i++) {
            int q = pkt[sl + 1];
            if (q < *lo) *lo = q;
            if (q > *hi) *hi = q;
            sl += (size_t)((pkt[idx + 2 * i] << 8) | pkt[idx + 2 * i + 1]);
        }
        if (!pic_size) break;
        pos += pic_size;
    }
}

std::vector<uint8_t> encode_one(NvProResEncoder* enc, const NvProResImage& img, int* err)
{
    std::vector<uint8_t> out(nvprores_encoder_max_frame_size(enc));
    size_t n = 0;
    *err = nvprores_encode(enc, &img, out.data(), out.size(), &n);
    out.resize(n);
    return out;
}

std::vector<uint8_t> decode_one(NvProResDecoder* dec, const std::vector<uint8_t>& pkt, int format,
                                int w, int h, int* err)
{
    std::vector<uint8_t> buf(nvprores_image_size(format, w, h), 0x5A);
    NvProResImage img;
    nvprores_image_fill(&img, format, w, h, buf.data(), NVPRORES_MEMORY_HOST);
    *err = nvprores_decode(dec, pkt.data(), pkt.size(), &img);
    return buf;
}

// Frames in flight (nvprores_encode_submit/retrieve): every packet must
// match the CPU backend's, in submission order, for several queue depths,
// with blocking and polling retrieves, host and device input. More frames
// than slots go through, so every slot is reused.
void async_pass(const Case& c, NvProResEncodeParams p, const std::vector<std::vector<uint8_t>>& bufs,
                const std::vector<std::vector<uint8_t>>& refs)
{
    const int nsrc = (int)bufs.size();
    if (!nsrc) return;
    const int frames = std::max(nsrc, 7);
    std::vector<DeviceImage> dev(nsrc);
    // owned: nvprores_encode_retrieve_buffer, every buffer kept until the
    // encoder is gone (more than the pool keeps), then checked and released
    struct Mode {
        int depth;
        bool device, poll, owned;
    };
    for (Mode m : { Mode{ 1, false, false, false }, Mode{ 2, false, true, false },
                    Mode{ 4, false, false, false }, Mode{ 3, true, true, false },
                    Mode{ 3, false, false, true }, Mode{ 2, true, true, true } }) {
        p.queue_depth = m.depth;
        int e = 0;
        NvProResEncoder* enc = nvprores_encoder_create(&p, c.format, &e);
        EXPECT(enc, "async depth %d: create %d", m.depth, e);
        if (!enc) continue;
        std::vector<NvProResImage> imgs(nsrc);
        bool ok = true;
        for (int i = 0; i < nsrc && ok; i++) {
            nvprores_image_fill(&imgs[i], c.format, c.w, c.h, (void*)bufs[i].data(), NVPRORES_MEMORY_HOST);
            if (!m.device) continue;
            ok = dev[i].mem || dev[i].init(imgs[i]);
            if (ok) {
                nvprores_device_copy(dev[i].mem, bufs[i].data(), bufs[i].size(), 1);
                imgs[i] = dev[i].img;
            }
        }
        EXPECT(ok, "async: device alloc failed");
        int next = 0, got = 0, not_ready = 0, bad = 0;
        struct Held {
            NvProResPacketBuffer* buf;
            NvProResPacket pk;
            int frame;
        };
        std::vector<Held> held;
        while (ok && got < frames) {
            while (next < frames && nvprores_encode_pending(enc) < m.depth) {
                e = nvprores_encode_submit(enc, &imgs[next % nsrc], (void*)(intptr_t)(next + 1));
                EXPECT(e == 0, "async depth %d: submit %d: %d", m.depth, next, e);
                if (e) { ok = false; break; }
                next++;
            }
            if (!ok) break;
            if (next < frames) {
                e = nvprores_encode_submit(enc, &imgs[0], nullptr);
                EXPECT(e == NVPRORES_ERR_AGAIN, "async depth %d: submit on a full queue: %d", m.depth, e);
                std::vector<uint8_t> tmp(64);
                size_t n = 0;
                e = nvprores_encode(enc, &imgs[0], tmp.data(), tmp.size(), &n);
                EXPECT(e == NVPRORES_ERR_INVALID_PARAMETER, "sync encode while queued: %d", e);
            }
            NvProResPacket pk;
            NvProResPacketBuffer* buf = nullptr;
            e = m.owned ? nvprores_encode_retrieve_buffer(enc, m.poll ? 0 : 1, &pk, &buf)
                        : nvprores_encode_retrieve(enc, m.poll ? 0 : 1, &pk);
            if (m.owned)
                EXPECT(!buf == (e != 0), "retrieve_buffer: buffer %p with error %d", (void*)buf, e);
            if (e == NVPRORES_ERR_AGAIN) {
                not_ready++;
                continue;
            }
            const std::vector<uint8_t>& r = refs[got % nsrc];
            EXPECT(e == 0, "async depth %d: retrieve %d: %d", m.depth, got, e);
            EXPECT(pk.opaque == (void*)(intptr_t)(got + 1), "async depth %d: frame %d out of order",
                   m.depth, got);
            if (buf) {
                held.push_back({ buf, pk, got });
            } else if (e || pk.size != r.size() || std::memcmp(pk.data, r.data(), r.size()) != 0) {
                size_t at = 0;
                while (!e && at < pk.size && at < r.size() && pk.data[at] == r[at]) at++;
                std::printf("  frame %d: error %d, %zu bytes (expected %zu), first difference at %zu\n",
                            got, e, (size_t)pk.size, r.size(), at);
                bad++;
            }
            got++;
        }
        if (m.owned) {
            // destroy first: the buffers must outlive the encoder
            nvprores_encoder_destroy(enc);
            enc = nullptr;
            for (Held& h : held) {
                const std::vector<uint8_t>& r = refs[h.frame % nsrc];
                bool pad = true;
                for (int i = 0; i < NVPRORES_PACKET_PADDING; i++) pad = pad && h.pk.data[h.pk.size + i] == 0;
                if (h.pk.size != r.size() || std::memcmp(h.pk.data, r.data(), r.size()) != 0 || !pad)
                    bad++;
                nvprores_packet_buffer_release(h.buf);
            }
        }
        EXPECT(bad == 0, "async depth %d%s: %d of %d packets differ", m.depth,
               m.device ? " device input" : "", bad, frames);
        std::printf("  async depth %d%s%s%s: %d frames%s", m.depth, m.device ? " device" : "",
                    m.poll ? " polled" : "", m.owned ? " owned buffers" : "", got,
                    bad ? " FAIL" : " ok");
        if (m.poll) std::printf(" (%d polls not ready)", not_ready);
        std::printf("\n");
        nvprores_encoder_destroy(enc);
    }
}

// Decode frames in flight (nvprores_decode_submit/retrieve): every frame
// must match the CPU decoder's, in order, for several depths, blocking and
// polled, into host and device memory; more frames than slots.
void decode_async_pass(const Case& c, const std::vector<std::vector<uint8_t>>& pkts)
{
    const int npkt = (int)pkts.size();
    if (!npkt) return;
    const int frames = std::max(npkt, 9);
    const int of = fmt_444(c.format) ? NVPRORES_FMT_YUVA444P12 : NVPRORES_FMT_YUV422P10;
    int e = 0;
    NvProResDecoder* dcpu = nvprores_decoder_create(NVPRORES_BACKEND_CPU, 0, 0, &e);
    std::vector<std::vector<uint8_t>> refs;
    for (int i = 0; i < npkt; i++) refs.push_back(decode_one(dcpu, pkts[i], of, c.w, c.h, &e));
    nvprores_decoder_destroy(dcpu);
    struct Mode {
        int depth;
        bool device, poll;
    };
    for (Mode m : { Mode{ 1, false, false }, Mode{ 3, false, true }, Mode{ 4, false, false },
                    Mode{ 3, true, true } }) {
        NvProResDecoder* dec = nvprores_decoder_create(NVPRORES_BACKEND_CUDA, 0, 0, &e);
        EXPECT(dec && nvprores_decoder_set_queue_depth(dec, m.depth) == 0, "decode depth %d: create",
               m.depth);
        if (!dec) continue;
        // one output per frame, kept to the end
        std::vector<std::vector<uint8_t>> outs(frames);
        std::vector<DeviceImage> dev(frames);
        std::vector<NvProResImage> imgs(frames);
        bool ok = true;
        for (int f = 0; f < frames && ok; f++) {
            outs[f].assign(refs[0].size(), 0x5A);
            nvprores_image_fill(&imgs[f], of, c.w, c.h, outs[f].data(), NVPRORES_MEMORY_HOST);
            if (m.device) {
                ok = dev[f].init(imgs[f]);
                if (ok) imgs[f] = dev[f].img;
            }
        }
        EXPECT(ok, "decode async: device alloc failed");
        int next = 0, got = 0, not_ready = 0, bad = 0;
        while (ok && got < frames) {
            while (next < frames && nvprores_decode_pending(dec) < m.depth) {
                const std::vector<uint8_t>& pk = pkts[next % npkt];
                e = nvprores_decode_submit(dec, pk.data(), pk.size(), &imgs[next],
                                           (void*)(intptr_t)(next + 1));
                EXPECT(e == 0, "decode depth %d: submit %d: %d", m.depth, next, e);
                if (e) { ok = false; break; }
                next++;
            }
            if (!ok) break;
            if (next < frames) {
                const std::vector<uint8_t>& pk = pkts[0];
                e = nvprores_decode_submit(dec, pk.data(), pk.size(), &imgs[0], nullptr);
                EXPECT(e == NVPRORES_ERR_AGAIN, "decode depth %d: submit on a full queue: %d", m.depth, e);
                e = nvprores_decode(dec, pk.data(), pk.size(), &imgs[0]);
                EXPECT(e == NVPRORES_ERR_INVALID_PARAMETER, "sync decode while queued: %d", e);
            }
            void* op = nullptr;
            e = nvprores_decode_retrieve(dec, m.poll ? 0 : 1, &op);
            if (e == NVPRORES_ERR_AGAIN) {
                not_ready++;
                continue;
            }
            EXPECT(e == 0, "decode depth %d: retrieve %d: %d", m.depth, got, e);
            EXPECT(op == (void*)(intptr_t)(got + 1), "decode depth %d: frame %d out of order", m.depth, got);
            if (m.device) nvprores_device_copy(outs[got].data(), dev[got].mem, outs[got].size(), 0);
            if (e || outs[got] != refs[got % npkt]) bad++;
            got++;
        }
        EXPECT(bad == 0, "decode depth %d%s: %d of %d frames differ", m.depth,
               m.device ? " device output" : "", bad, frames);
        std::printf("  decode async depth %d%s%s: %d frames%s", m.depth, m.device ? " device" : "",
                    m.poll ? " polled" : "", got, bad ? " FAIL" : " ok");
        if (m.poll) std::printf(" (%d polls not ready)", not_ready);
        std::printf("\n");
        // destroy with a frame queued
        const std::vector<uint8_t>& pk = pkts[0];
        nvprores_decode_submit(dec, pk.data(), pk.size(), &imgs[0], nullptr);
        nvprores_decoder_destroy(dec);
    }
}

void run_case(const Case& c, int frames)
{
    std::printf("case %-14s %dx%d %s profile %d%s\n", c.name, c.w, c.h, fmt_name(c.format), c.profile,
                c.interlace ? (c.interlace == 1 ? " tff" : " bff") : "");
    NvProResEncodeParams p;
    nvprores_encode_params_default(&p);
    p.width = c.w;
    p.height = c.h;
    p.profile = c.profile;
    if (c.alpha_bits >= 0) p.alpha_bits = c.alpha_bits;
    p.interlace = c.interlace;
    if (c.mbs) p.mbs_per_slice = c.mbs;
    p.qscale = c.qscale;
    p.bits_per_mb = c.bits_per_mb;
    if (c.quant_matrix != -2) p.quant_matrix = c.quant_matrix;

    int e1 = 0, e2 = 0;
    p.backend = NVPRORES_BACKEND_CPU;
    NvProResEncoder* cpu = nvprores_encoder_create(&p, c.format, &e1);
    p.backend = NVPRORES_BACKEND_CUDA;
    NvProResEncoder* gpu = nvprores_encoder_create(&p, c.format, &e2);
    EXPECT(cpu && gpu, "encoder create cpu=%d cuda=%d", e1, e2);
    if (!cpu || !gpu) {
        nvprores_encoder_destroy(cpu);
        nvprores_encoder_destroy(gpu);
        return;
    }
    EXPECT(nvprores_encoder_backend(gpu) == NVPRORES_BACKEND_CUDA, "cuda encoder fell back");
    NvProResDecoder* dcpu = nvprores_decoder_create(NVPRORES_BACKEND_CPU, 0, 0, &e1);
    NvProResDecoder* dgpu = nvprores_decoder_create(NVPRORES_BACKEND_CUDA, 0, 0, &e2);
    EXPECT(dcpu && dgpu, "decoder create cpu=%d cuda=%d", e1, e2);

    DeviceImage dsrc;
    void* dpkt = nullptr;
    const size_t max_pkt = nvprores_encoder_max_frame_size(gpu);
    std::vector<std::vector<uint8_t>> src_bufs, cpu_pkts;   // for async_pass
    for (int f = 0; f < frames; f++) {
        g_white_noise = c.white_noise;
        Image im = make_image(c.format, c.w, c.h, f);
        g_white_noise = false;
        std::vector<uint8_t> a = encode_one(cpu, im.img, &e1);
        std::vector<uint8_t> b = encode_one(gpu, im.img, &e2);
        src_bufs.push_back(im.buf);
        cpu_pkts.push_back(a);
        EXPECT(e1 == 0 && e2 == 0, "frame %d encode cpu=%d cuda=%d", f, e1, e2);
        EXPECT(a == b, "frame %d: packets differ (%zu vs %zu bytes)", f, a.size(), b.size());
        if (f == 0) {
            int lo, hi;
            quant_range(a, &lo, &hi);
            std::printf("  %zu bytes, slice quantisers %d..%d\n", a.size(), lo, hi);
        }
        if (a != b && a.size() == b.size()) {
            for (size_t i = 0; i < a.size(); i++)
                if (a[i] != b[i]) {
                    std::printf("    first difference at byte %zu\n", i);
                    break;
                }
        }

        // device input, device output
        if (f == 0) {
            if (dsrc.init(im.img)) {
                nvprores_device_copy(dsrc.mem, im.buf.data(), im.buf.size(), 1);
                std::vector<uint8_t> d(max_pkt);
                size_t n = 0;
                int e = nvprores_encode(gpu, &dsrc.img, d.data(), d.size(), &n);
                d.resize(n);
                EXPECT(e == 0 && d == a, "device-input encode differs (err %d)", e);
                if (nvprores_device_alloc(0, max_pkt, &dpkt) == 0) {
                    e = nvprores_encode_to_device(gpu, &dsrc.img, (uint8_t*)dpkt, max_pkt, &n);
                    std::vector<uint8_t> back(n);
                    nvprores_device_copy(back.data(), dpkt, n, 0);
                    EXPECT(e == 0 && back == a, "encode_to_device differs (err %d)", e);
                    // too small a device buffer must fail cleanly
                    e = nvprores_encode_to_device(gpu, &dsrc.img, (uint8_t*)dpkt, 16, &n);
                    EXPECT(e == NVPRORES_ERR_BUFFER_TOO_SMALL && n == a.size(),
                           "small device buffer: err %d bytes %zu", e, n);
                }
            } else {
                EXPECT(false, "device alloc failed");
            }
            // page-locked input image and packet
            PinnedBuffer pin_img, pin_pkt;
            if (pin_img.init(im.buf.size()) && pin_pkt.init(max_pkt)) {
                std::memcpy(pin_img.data(), im.buf.data(), im.buf.size());
                NvProResImage pi;
                nvprores_image_fill(&pi, c.format, c.w, c.h, pin_img.data(), NVPRORES_MEMORY_HOST);
                size_t n = 0;
                int e = nvprores_encode(gpu, &pi, pin_pkt.data(), max_pkt, &n);
                EXPECT(e == 0 && n == a.size() && std::memcmp(pin_pkt.data(), a.data(), n) == 0,
                       "pinned encode differs (err %d)", e);
            } else {
                EXPECT(false, "host alloc failed");
            }
            // registered input image and packet, also with a frame in flight
            if (f == 0) {
                RegisteredBuffer reg_img, reg_pkt;
                if (reg_img.init(im.buf.size()) && reg_pkt.init(max_pkt)) {
                    std::memcpy(reg_img.data(), im.buf.data(), im.buf.size());
                    NvProResImage ri;
                    nvprores_image_fill(&ri, c.format, c.w, c.h, reg_img.data(), NVPRORES_MEMORY_HOST);
                    size_t n = 0;
                    int e = nvprores_encode(gpu, &ri, reg_pkt.data(), max_pkt, &n);
                    EXPECT(e == 0 && n == a.size() && std::memcmp(reg_pkt.data(), a.data(), n) == 0,
                           "registered encode differs (err %d)", e);
                    NvProResPacket out;
                    e = nvprores_encode_submit(gpu, &ri, nullptr);
                    if (e == 0) e = nvprores_encode_retrieve(gpu, 1, &out);
                    EXPECT(e == 0 && out.size == a.size() && std::memcmp(out.data, a.data(), a.size()) == 0,
                           "registered submit differs (err %d)", e);
                    e = nvprores_host_register(0, reg_img.data(), im.buf.size());
                    EXPECT(e == NVPRORES_ERR_INVALID_PARAMETER, "register twice: err %d", e);
                    e = nvprores_host_unregister(reg_img.data());
                    reg_img.registered = false;
                    EXPECT(e == 0, "unregister: err %d", e);
                    e = nvprores_host_unregister(reg_img.data());
                    EXPECT(e == NVPRORES_ERR_INVALID_PARAMETER, "unregister twice: err %d", e);
                } else {
                    EXPECT(false, "host register failed");
                }
            }
            // too small a host buffer
            std::vector<uint8_t> small(64);
            size_t n = 0;
            int e = nvprores_encode(gpu, &im.img, small.data(), small.size(), &n);
            EXPECT(e == NVPRORES_ERR_BUFFER_TOO_SMALL && n == a.size(), "small host buffer: err %d", e);
        }

        if (!dcpu || !dgpu || a.empty()) continue;
        // decode with both backends into several layouts and precisions
        std::vector<int> outs;
        bool is444 = fmt_444(c.format);
        if (is444) {
            outs = { NVPRORES_FMT_YUVA444P12, NVPRORES_FMT_YUV444P10 };
        } else {
            outs = { NVPRORES_FMT_YUV422P10, NVPRORES_FMT_YUVA422P12, NVPRORES_FMT_V210,
                     NVPRORES_FMT_UYVY, NVPRORES_FMT_P216 };
        }
        for (int prec : { 0, 10, 12 }) {
            if (f > 0 && prec == 12) continue;
            nvprores_decoder_set_precision(dcpu, prec);
            nvprores_decoder_set_precision(dgpu, prec);
            for (int of : outs) {
                std::vector<uint8_t> x = decode_one(dcpu, a, of, c.w, c.h, &e1);
                std::vector<uint8_t> y = decode_one(dgpu, a, of, c.w, c.h, &e2);
                EXPECT(e1 == 0 && e2 == 0, "decode %s prec %d: cpu=%d cuda=%d", fmt_name(of), prec, e1, e2);
                EXPECT(x == y, "frame %d decode to %s prec %d differs", f, fmt_name(of), prec);
            }
        }
        if (f == 0) {   // decode into device memory
            nvprores_decoder_set_precision(dgpu, 0);
            nvprores_decoder_set_precision(dcpu, 0);
            int of = outs[0];
            std::vector<uint8_t> x = decode_one(dcpu, a, of, c.w, c.h, &e1);
            Image like;
            like.buf.assign(x.size(), 0);
            nvprores_image_fill(&like.img, of, c.w, c.h, like.buf.data(), NVPRORES_MEMORY_HOST);
            DeviceImage dout;
            if (dout.init(like.img)) {
                int e = nvprores_decode(dgpu, a.data(), a.size(), &dout.img);
                nvprores_device_copy(like.buf.data(), dout.mem, like.buf.size(), 0);
                EXPECT(e == 0 && like.buf == x, "device-output decode differs (err %d)", e);
            }
            // page-locked packet and output image
            PinnedBuffer pin_pkt, pin_out;
            if (pin_pkt.init(a.size()) && pin_out.init(x.size())) {
                std::memcpy(pin_pkt.data(), a.data(), a.size());
                std::memset(pin_out.data(), 0x5A, x.size());
                NvProResImage po;
                nvprores_image_fill(&po, of, c.w, c.h, pin_out.data(), NVPRORES_MEMORY_HOST);
                int e = nvprores_decode(dgpu, pin_pkt.data(), a.size(), &po);
                EXPECT(e == 0 && std::memcmp(pin_out.data(), x.data(), x.size()) == 0,
                       "pinned decode differs (err %d)", e);
            }
        }
    }
    nvprores_device_free(dpkt);
    nvprores_encoder_destroy(cpu);
    nvprores_encoder_destroy(gpu);
    nvprores_decoder_destroy(dcpu);
    nvprores_decoder_destroy(dgpu);
    p.backend = NVPRORES_BACKEND_CUDA;
    async_pass(c, p, src_bufs, cpu_pkts);
    decode_async_pass(c, cpu_pkts);
}

// Corrupt packets: both decoders must report the same status and produce the
// same samples.
void damaged_streams()
{
    std::printf("case damaged\n");
    NvProResEncodeParams p;
    nvprores_encode_params_default(&p);
    p.width = 256;
    p.height = 128;
    p.profile = NVPRORES_PROFILE_4444;
    p.backend = NVPRORES_BACKEND_CPU;
    int e = 0;
    NvProResEncoder* enc = nvprores_encoder_create(&p, NVPRORES_FMT_YUVA444P10, &e);
    Image im = make_image(NVPRORES_FMT_YUVA444P10, p.width, p.height, 0);
    std::vector<uint8_t> pkt = encode_one(enc, im.img, &e);
    nvprores_encoder_destroy(enc);
    uint32_t seed = 99;
    for (int trial = 0; trial < 12; trial++) {
        std::vector<uint8_t> bad = pkt;
        int flips = 1 + trial % 4;
        for (int k = 0; k < flips; k++) {
            size_t pos = 200 + lcg(seed) % (bad.size() - 200);
            bad[pos] ^= (uint8_t)(1u << (lcg(seed) % 8));
        }
        if (trial == 11) bad.resize(bad.size() - 300);   // truncated
        // fresh decoders: damaged slices leave earlier content in place
        NvProResDecoder* dc = nvprores_decoder_create(NVPRORES_BACKEND_CPU, 0, 0, &e);
        NvProResDecoder* dg = nvprores_decoder_create(NVPRORES_BACKEND_CUDA, 0, 0, &e);
        int e1, e2;
        std::vector<uint8_t> x = decode_one(dc, bad, NVPRORES_FMT_YUVA444P12, p.width, p.height, &e1);
        std::vector<uint8_t> y = decode_one(dg, bad, NVPRORES_FMT_YUVA444P12, p.width, p.height, &e2);
        EXPECT(e1 == e2, "trial %d: status cpu=%d cuda=%d", trial, e1, e2);
        EXPECT(x == y, "trial %d: samples differ (status %d)", trial, e1);
        nvprores_decoder_destroy(dc);
        nvprores_decoder_destroy(dg);
    }
}

int verify(bool quick)
{
    if (nvprores_cuda_device_count() <= 0) {
        std::printf("no CUDA device\n");
        return 77;
    }
    const Case cases[] = {
        // name          w     h     format                    prof a   il mbs q  bpm  qm  quick
        { "hq_1080",     1920, 1080, NVPRORES_FMT_YUV422P10,   3, -1, 0, 0, 0, 0,   -2, false },
        { "hq",          640,  360,  NVPRORES_FMT_YUV422P10,   3, -1, 0, 0, 0, 0,   -2, true },
        { "proxy_tff",   722,  407,  NVPRORES_FMT_YUV422P10,   0, -1, 1, 0, 0, 0,   -2, true },
        { "lt_v210",     500,  282,  NVPRORES_FMT_V210,        1, -1, 0, 4, 0, 0,   -2, true },
        { "std_uyvy_q",  352,  288,  NVPRORES_FMT_UYVY,        2, -1, 0, 0, 4, 0,   -2, true },
        { "hq_p210_low", 400,  224,  NVPRORES_FMT_P210,        3, -1, 0, 0, 0, 128,  -2, true },
        { "proxy_p216",  320,  240,  NVPRORES_FMT_P216,        0, -1, 2, 2, 0, 128,  -2, true },
        { "tiny_p12",    33,   17,   NVPRORES_FMT_YUV422P12,   3, -1, 0, 1, 0, 0,   -2, true },
        { "one_pixel",   1,    1,    NVPRORES_FMT_YUV422P10,   3, -1, 0, 0, 0, 0,   -2, true },
        { "4444_a16",    640,  360,  NVPRORES_FMT_YUVA444P12,  4, 16, 0, 0, 0, 0,   -2, true },
        { "4444_a8_bff", 360,  243,  NVPRORES_FMT_YUVA444P10,  4, 8,  2, 0, 0, 0,   -2, true },
        { "xq_tff_mbs2", 720,  486,  NVPRORES_FMT_YUV444P12,   5, -1, 1, 2, 0, 0,   -2, false },
        { "xq_a16_q1",   200,  120,  NVPRORES_FMT_YUVA444P10,  5, 16, 0, 0, 1, 0,   -2, true },
        { "a422_tff",    352,  241,  NVPRORES_FMT_YUVA422P12,  4, 16, 1, 0, 0, 0,   -2, true },
        { "4444_noalpha",256,  144,  NVPRORES_FMT_YUVA444P10,  4, 0,  0, 0, 0, 0,   -2, true },
        { "hq_qmat_def", 320,  180,  NVPRORES_FMT_YUV422P10,   3, -1, 0, 0, 0, 0,   6,  true },
        { "uhd_hq",      3840, 2160, NVPRORES_FMT_YUV422P10,   3, -1, 0, 0, 0, 0,   -2, false },
        { "noise_hq",    640,  360,  NVPRORES_FMT_YUV422P10,   3, -1, 0, 0, 0, 0,   -2, true, true },
        { "noise_a_mbs1",256,  144,  NVPRORES_FMT_YUVA444P10,  4, 16, 1, 1, 0, 400, -2, true, true },
        // the longest codewords and the most output words per warp step
        { "noise_xq_q1", 512,  288,  NVPRORES_FMT_YUV444P12,   5, -1, 0, 0, 1, 0,   -2, true, true },
    };
    for (const Case& c : cases) {
        if (quick && !c.quick) continue;
        run_case(c, quick ? 2 : 3);
    }
    damaged_streams();
    std::printf(g_fail ? "verify: %d failures\n" : "verify: all cases identical\n", g_fail);
    return g_fail ? 1 : 0;
}

double now()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// fmt: yuv422p10 (HQ) or yuva444p10 (4444 with 16-bit alpha)
int bench(int w, int h, int frames, int fmt)
{
    const bool alpha = fmt == NVPRORES_FMT_YUVA444P10;
    std::printf("bench %dx%d %s %s, %d frames\n", w, h, fmt_name(fmt), alpha ? "4444" : "HQ", frames);
    std::vector<Image> imgs;
    for (int f = 0; f < 4; f++) imgs.push_back(make_image(fmt, w, h, f));
    // CUDA only: the CPU backend is a test reference, and the comparison that
    // matters, against FFmpeg's own codecs, is gpu_bench.sh's.
    for (int backend : { NVPRORES_BACKEND_CUDA }) {
        if (backend == NVPRORES_BACKEND_CUDA && nvprores_cuda_device_count() <= 0) {
            std::printf("  cuda: no device\n");
            continue;
        }
        NvProResEncodeParams p;
        nvprores_encode_params_default(&p);
        p.width = w;
        p.height = h;
        p.profile = alpha ? NVPRORES_PROFILE_4444 : NVPRORES_PROFILE_HQ;
        p.backend = backend;
        int e = 0;
        NvProResEncoder* enc = nvprores_encoder_create(&p, fmt, &e);
        NvProResDecoder* dec = nvprores_decoder_create(backend, 0, 0, &e);
        if (!enc || !dec) {
            std::printf("  %s: create failed (%d)\n", nvprores_backend_name(backend), e);
            continue;
        }
        // Host memory as pageable vectors, then (CUDA only) page-locked.
        for (int pinned = 0; pinned < (backend == NVPRORES_BACKEND_CUDA ? 2 : 1); pinned++) {
            const size_t max_pkt = nvprores_encoder_max_frame_size(enc);
            const size_t img_bytes = nvprores_image_size(fmt, w, h);
            std::vector<uint8_t> pkt_v, out_v;
            std::vector<std::vector<uint8_t>> src_v;
            PinnedBuffer pkt_p, out_p, src_p[4];
            uint8_t* pkt = nullptr;
            uint8_t* out = nullptr;
            NvProResImage src[4];
            if (pinned) {
                bool ok = pkt_p.init(max_pkt) && out_p.init(img_bytes);
                for (int i = 0; ok && i < 4; i++) ok = src_p[i].init(img_bytes);
                if (!ok) {
                    std::printf("  cuda: host alloc failed\n");
                    break;
                }
                pkt = pkt_p.data();
                out = out_p.data();
            } else {
                pkt_v.resize(max_pkt);
                out_v.resize(img_bytes);
                src_v.resize(4);
                pkt = pkt_v.data();
                out = out_v.data();
            }
            for (int i = 0; i < 4; i++) {
                uint8_t* b = pinned ? src_p[i].data() : (src_v[i] = imgs[i].buf, src_v[i].data());
                if (pinned) std::memcpy(b, imgs[i].buf.data(), img_bytes);
                nvprores_image_fill(&src[i], fmt, w, h, b, NVPRORES_MEMORY_HOST);
            }
            size_t n = 0, total = 0;
            nvprores_encode(enc, &src[0], pkt, max_pkt, &n);   // warm up
            double t0 = now();
            for (int f = 0; f < frames; f++) {
                nvprores_encode(enc, &src[f % 4], pkt, max_pkt, &n);
                total += n;
            }
            double te = now() - t0;
            // the same through submit/retrieve with frames in flight (CUDA):
            // packets copied out, or handed over (retrieve_buffer, released
            // at once, as FFmpeg's null muxer does)
            double te_async[2] = { 0, 0 };
            const int async_depth = 3;
            for (int owned = 0; owned < 2 && backend == NVPRORES_BACKEND_CUDA; owned++) {
                NvProResEncodeParams pa = p;
                pa.queue_depth = async_depth;
                NvProResEncoder* ea = nvprores_encoder_create(&pa, fmt, &e);
                if (!ea) continue;
                NvProResPacket pk;
                auto take = [&] {
                    if (owned) {
                        NvProResPacketBuffer* b = nullptr;
                        if (nvprores_encode_retrieve_buffer(ea, 1, &pk, &b) == 0)
                            nvprores_packet_buffer_release(b);
                    } else if (nvprores_encode_retrieve(ea, 1, &pk) == 0) {
                        std::memcpy(pkt, pk.data, pk.size);
                    }
                };
                for (int i = 0; i < async_depth; i++) nvprores_encode_submit(ea, &src[i % 4], nullptr);
                while (nvprores_encode_pending(ea)) take();   // warm up every slot
                t0 = now();
                for (int f = 0; f < frames; f++) {
                    if (nvprores_encode_pending(ea) == async_depth) take();
                    nvprores_encode_submit(ea, &src[f % 4], nullptr);
                }
                while (nvprores_encode_pending(ea)) take();
                te_async[owned] = now() - t0;
                nvprores_encoder_destroy(ea);
            }
            NvProResImage oi;
            nvprores_image_fill(&oi, fmt, w, h, out, NVPRORES_MEMORY_HOST);
            nvprores_decode(dec, pkt, n, &oi);
            t0 = now();
            for (int f = 0; f < frames; f++) nvprores_decode(dec, pkt, n, &oi);
            double td = now() - t0;
            // decode with frames in flight (CUDA), one output per frame in
            // flight, in the same kind of memory
            double td_async = 0;
            const int dec_depth = 3;
            if (backend == NVPRORES_BACKEND_CUDA) {
                NvProResDecoder* da = nvprores_decoder_create(backend, 0, 0, &e);
                std::vector<std::vector<uint8_t>> ov;
                PinnedBuffer op[dec_depth];
                NvProResImage oimg[dec_depth];
                bool ok = da && nvprores_decoder_set_queue_depth(da, dec_depth) == 0;
                for (int i = 0; ok && i < dec_depth; i++) {
                    uint8_t* b;
                    if (pinned) {
                        ok = op[i].init(img_bytes);
                        b = op[i].data();
                    } else {
                        ov.emplace_back(img_bytes);
                        b = ov.back().data();
                    }
                    if (ok) nvprores_image_fill(&oimg[i], fmt, w, h, b, NVPRORES_MEMORY_HOST);
                }
                if (ok) {
                    for (int i = 0; i < dec_depth; i++) nvprores_decode_submit(da, pkt, n, &oimg[i], nullptr);
                    while (nvprores_decode_pending(da)) nvprores_decode_retrieve(da, 1, nullptr);
                    t0 = now();
                    for (int f = 0; f < frames; f++) {
                        if (nvprores_decode_pending(da) == dec_depth) nvprores_decode_retrieve(da, 1, nullptr);
                        nvprores_decode_submit(da, pkt, n, &oimg[f % dec_depth], nullptr);
                    }
                    while (nvprores_decode_pending(da)) nvprores_decode_retrieve(da, 1, nullptr);
                    td_async = now() - t0;
                }
                nvprores_decoder_destroy(da);
            }
            std::printf("  %-4s encode %7.1f fps (%.1f Mbit/frame)  decode %7.1f fps  (%s host memory)\n",
                        nvprores_backend_name(backend), frames / te, total * 8.0 / frames / 1e6,
                        frames / td, pinned ? "page-locked" : "pageable");
            if (td_async > 0)
                std::printf("  %-4s decode %7.1f fps with %d frames in flight (%s host memory)\n",
                            nvprores_backend_name(backend), frames / td_async, dec_depth,
                            pinned ? "page-locked" : "pageable");
            for (int owned = 0; owned < 2; owned++)
                if (te_async[owned] > 0)
                    std::printf("  %-4s encode %7.1f fps with %d frames in flight, packets %s (%s host "
                                "memory)\n",
                                nvprores_backend_name(backend), frames / te_async[owned], async_depth,
                                owned ? "handed over" : "copied", pinned ? "page-locked" : "pageable");
        }
        nvprores_encoder_destroy(enc);
        nvprores_decoder_destroy(dec);
    }
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    std::string cmd = argc > 1 ? argv[1] : "verify";
    if (cmd == "verify") {
        bool quick = argc > 2 && std::string(argv[2]) == "--quick";
        return verify(quick);
    }
    if (cmd == "bench") {
        int w = 1920, h = 1080, frames = 30;
        if (argc > 2) std::sscanf(argv[2], "%dx%d", &w, &h);
        if (argc > 3) frames = std::atoi(argv[3]);
        int fmt = NVPRORES_FMT_YUV422P10;
        if (argc > 4) {
            if (std::string(argv[4]) == "yuva444p10") {
                fmt = NVPRORES_FMT_YUVA444P10;
            } else if (std::string(argv[4]) != "yuv422p10") {
                std::fprintf(stderr, "bench format: yuv422p10 or yuva444p10\n");
                return 2;
            }
        }
        return bench(w, h, frames, fmt);
    }
    std::fprintf(stderr, "usage: %s verify [--quick] | bench [WxH] [frames] [yuv422p10|yuva444p10]\n", argv[0]);
    return 2;
}
