// SPDX-License-Identifier: LGPL-2.1-or-later
/*
 * prorescli -- encode raw video to ProRes and decode ProRes to raw video.
 *
 *   prorescli encode -i in.yuv -s 1920x1080 -pix yuv422p10 -o out.mov [options]
 *   prorescli decode -i in.prores -pix yuv422p10 -o out.yuv [options]
 *
 * Encoder output is a QuickTime file when the name ends in .mov, otherwise
 * concatenated raw ProRes frames (each starts with its size and 'icpf').
 * Decoder input is a raw frame sequence (e.g. `ffmpeg -i x.mov -c copy -f data`).
 */
#include "nvprores.h"
#include "mov_writer.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct FmtName { const char* name; int fmt; };
const FmtName kFormats[] = {
    { "yuv422p10", NVPRORES_FMT_YUV422P10 }, { "yuv444p10", NVPRORES_FMT_YUV444P10 },
    { "yuva422p10", NVPRORES_FMT_YUVA422P10 }, { "yuva444p10", NVPRORES_FMT_YUVA444P10 },
    { "yuv422p12", NVPRORES_FMT_YUV422P12 }, { "yuv444p12", NVPRORES_FMT_YUV444P12 },
    { "yuva422p12", NVPRORES_FMT_YUVA422P12 }, { "yuva444p12", NVPRORES_FMT_YUVA444P12 },
    { "p210", NVPRORES_FMT_P210 }, { "p216", NVPRORES_FMT_P216 },
    { "v210", NVPRORES_FMT_V210 }, { "uyvy", NVPRORES_FMT_UYVY },
};

int parse_format(const char* s)
{
    for (const auto& f : kFormats)
        if (!strcmp(f.name, s)) return f.fmt;
    return 0;
}

int parse_profile(const char* s)
{
    const char* names[] = { "proxy", "lt", "standard", "hq", "4444", "4444xq" };
    for (int i = 0; i < 6; i++)
        if (!strcmp(names[i], s)) return i;
    if (!strcmp(s, "auto")) return -1;
    return atoi(s);
}

int parse_backend(const char* s)
{
    if (!strcmp(s, "cpu")) return NVPRORES_BACKEND_CPU;
    if (!strcmp(s, "cuda")) return NVPRORES_BACKEND_CUDA;
    return NVPRORES_BACKEND_AUTO;
}

void usage()
{
    fprintf(stderr,
            "usage:\n"
            "  prorescli encode -i in.raw -s WxH -pix FMT -o out.(mov|prores)\n"
            "        [-profile proxy|lt|standard|hq|4444|4444xq|auto] [-qscale N]\n"
            "        [-bits_per_mb N] [-mbs_per_slice N] [-quant_mat N] [-alpha_bits 0|8|16]\n"
            "        [-interlace tff|bff] [-vendor XXXX] [-frames N] [-fps N/D]\n"
            "        [-backend auto|cpu|cuda] [-threads N]\n"
            "  prorescli decode -i in.prores -pix FMT -o out.raw [-precision 10|12]\n"
            "        [-backend auto|cpu|cuda] [-threads N]\n"
            "  prorescli probe -i in.prores\n"
            "formats: yuv422p10 yuv444p10 yuva422p10 yuva444p10 yuv422p12 yuv444p12\n"
            "         yuva422p12 yuva444p12 p210 p216 v210 uyvy\n");
}

bool read_file(const char* path, std::vector<uint8_t>& out)
{
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    out.resize((size_t)n);
    bool ok = fread(out.data(), 1, (size_t)n, f) == (size_t)n;
    fclose(f);
    return ok;
}

double now()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Args {
    int argc; char** argv;
    const char* get(const char* k, const char* d = nullptr) const
    {
        for (int i = 2; i + 1 < argc; i++) if (!strcmp(argv[i], k)) return argv[i + 1];
        return d;
    }
};

int cmd_encode(const Args& a)
{
    const char* in = a.get("-i");
    const char* out = a.get("-o");
    const char* size = a.get("-s");
    int fmt = parse_format(a.get("-pix", "yuv422p10"));
    int w = 0, h = 0;
    if (!in || !out || !size || sscanf(size, "%dx%d", &w, &h) != 2 || !fmt) { usage(); return 2; }

    NvProResEncodeParams p;
    nvprores_encode_params_default(&p);
    p.width = w;
    p.height = h;
    p.profile = parse_profile(a.get("-profile", "auto"));
    p.qscale = atoi(a.get("-qscale", "0"));
    p.bits_per_mb = atoi(a.get("-bits_per_mb", "0"));
    p.mbs_per_slice = atoi(a.get("-mbs_per_slice", "8"));
    p.quant_matrix = atoi(a.get("-quant_mat", "-1"));
    p.alpha_bits = atoi(a.get("-alpha_bits", "16"));
    p.backend = parse_backend(a.get("-backend", "auto"));
    p.threads = atoi(a.get("-threads", "0"));
    p.color_primaries = atoi(a.get("-color_primaries", "2"));
    p.color_trc = atoi(a.get("-color_trc", "2"));
    p.color_matrix = atoi(a.get("-colorspace", "2"));
    const char* il = a.get("-interlace", "");
    p.interlace = !strcmp(il, "tff") ? NVPRORES_INTERLACED_TFF
                  : !strcmp(il, "bff") ? NVPRORES_INTERLACED_BFF : NVPRORES_PROGRESSIVE;
    if (const char* v = a.get("-vendor")) memcpy(p.vendor, v, strlen(v) >= 4 ? 4 : strlen(v));
    int max_frames = atoi(a.get("-frames", "0"));
    int fps_num = 25, fps_den = 1;
    sscanf(a.get("-fps", "25/1"), "%d/%d", &fps_num, &fps_den);

    int err = 0;
    NvProResEncoder* enc = nvprores_encoder_create(&p, fmt, &err);
    if (!enc) { fprintf(stderr, "encoder: %s\n", nvprores_error_string(err)); return 1; }
    fprintf(stderr, "encoder: %s backend, profile %d\n",
            nvprores_backend_name(nvprores_encoder_backend(enc)), nvprores_encoder_profile(enc));

    size_t frame_bytes = nvprores_image_size(fmt, w, h);
    std::vector<uint8_t> frame(frame_bytes);
    std::vector<uint8_t> packet(nvprores_encoder_max_frame_size(enc));
    FILE* fin = fopen(in, "rb");
    if (!fin) { fprintf(stderr, "cannot open %s\n", in); return 1; }

    std::string outs(out);
    bool mov = outs.size() > 4 && outs.substr(outs.size() - 4) == ".mov";
    MovWriter mw;
    FILE* fout = nullptr;
    int prof = nvprores_encoder_profile(enc);
    bool alpha = (fmt == NVPRORES_FMT_YUVA444P10 || fmt == NVPRORES_FMT_YUVA422P10 ||
                  fmt == NVPRORES_FMT_YUVA444P12 || fmt == NVPRORES_FMT_YUVA422P12) &&
                 prof >= NVPRORES_PROFILE_4444 && p.alpha_bits;
    if (mov) {
        if (!mw.open(out, w, h, nvprores_profile_fourcc(prof), fps_num, fps_den, alpha, p.interlace)) {
            fprintf(stderr, "cannot create %s\n", out);
            return 1;
        }
    } else if (!(fout = fopen(out, "wb"))) {
        fprintf(stderr, "cannot create %s\n", out);
        return 1;
    }

    int frames = 0;
    double t = 0;
    size_t total = 0;
    while ((max_frames <= 0 || frames < max_frames) && fread(frame.data(), 1, frame_bytes, fin) == frame_bytes) {
        NvProResImage img;
        nvprores_image_fill(&img, fmt, w, h, frame.data(), NVPRORES_MEMORY_HOST);
        size_t n = 0;
        double t0 = now();
        err = nvprores_encode(enc, &img, packet.data(), packet.size(), &n);
        t += now() - t0;
        if (err) { fprintf(stderr, "encode frame %d: %s\n", frames, nvprores_error_string(err)); return 1; }
        if (mov) mw.write(packet.data(), n);
        else fwrite(packet.data(), 1, n, fout);
        total += n;
        frames++;
    }
    fclose(fin);
    if (mov) mw.close();
    else fclose(fout);
    fprintf(stderr, "%d frames, %.1f fps, %.2f MB/frame\n", frames, frames ? frames / t : 0.0,
            frames ? total / 1e6 / frames : 0.0);
    nvprores_encoder_destroy(enc);
    return 0;
}

int cmd_decode(const Args& a)
{
    const char* in = a.get("-i");
    const char* out = a.get("-o");
    int fmt = parse_format(a.get("-pix", "yuv422p10"));
    if (!in || !out || !fmt) { usage(); return 2; }
    std::vector<uint8_t> data;
    if (!read_file(in, data)) { fprintf(stderr, "cannot read %s\n", in); return 1; }
    int err = 0;
    NvProResDecoder* dec = nvprores_decoder_create(parse_backend(a.get("-backend", "auto")), 0,
                                                   atoi(a.get("-threads", "0")), &err);
    if (!dec) { fprintf(stderr, "decoder: %s\n", nvprores_error_string(err)); return 1; }
    nvprores_decoder_set_precision(dec, atoi(a.get("-precision", "0")));
    FILE* fout = fopen(out, "wb");
    if (!fout) { fprintf(stderr, "cannot create %s\n", out); return 1; }
    size_t pos = 0;
    int frames = 0;
    double t = 0;
    std::vector<uint8_t> pix;
    while (pos + 8 <= data.size()) {
        uint32_t fsz = ((uint32_t)data[pos] << 24) | ((uint32_t)data[pos + 1] << 16) |
                       ((uint32_t)data[pos + 2] << 8) | data[pos + 3];
        if (fsz < 8 || pos + fsz > data.size()) { fprintf(stderr, "truncated frame\n"); break; }
        NvProResFrameInfo info;
        if ((err = nvprores_probe(&data[pos], fsz, &info))) {
            fprintf(stderr, "frame %d: %s\n", frames, nvprores_error_string(err));
            return 1;
        }
        size_t need = nvprores_image_size(fmt, info.width, info.height);
        pix.resize(need);
        NvProResImage img;
        nvprores_image_fill(&img, fmt, info.width, info.height, pix.data(), NVPRORES_MEMORY_HOST);
        double t0 = now();
        err = nvprores_decode(dec, &data[pos], fsz, &img);
        t += now() - t0;
        if (err && err != NVPRORES_ERR_SLICE_ERRORS) {
            fprintf(stderr, "frame %d: %s\n", frames, nvprores_error_string(err));
            return 1;
        }
        if (err) fprintf(stderr, "frame %d: %s\n", frames, nvprores_error_string(err));
        fwrite(pix.data(), 1, need, fout);
        pos += fsz;
        frames++;
    }
    fclose(fout);
    fprintf(stderr, "%s backend: %d frames, %.1f fps\n",
            nvprores_backend_name(nvprores_decoder_backend(dec)), frames, frames ? frames / t : 0.0);
    nvprores_decoder_destroy(dec);
    return 0;
}

int cmd_probe(const Args& a)
{
    const char* in = a.get("-i");
    std::vector<uint8_t> data;
    if (!in || !read_file(in, data)) { usage(); return 2; }
    NvProResFrameInfo info;
    int err = nvprores_probe(data.data(), data.size(), &info);
    if (err) { fprintf(stderr, "%s\n", nvprores_error_string(err)); return 1; }
    printf("size %dx%d chroma %s %s alpha %d bits vendor %.4s primaries %d trc %d matrix %d frame %d bytes\n",
           info.width, info.height, info.chroma_444 ? "4:4:4" : "4:2:2",
           info.interlace == 0 ? "progressive" : info.interlace == 1 ? "tff" : "bff",
           info.alpha_bits, info.vendor, info.color_primaries, info.color_trc, info.color_matrix,
           info.frame_size);
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 2) { usage(); return 2; }
    Args a{ argc, argv };
    if (!strcmp(argv[1], "encode")) return cmd_encode(a);
    if (!strcmp(argv[1], "decode")) return cmd_decode(a);
    if (!strcmp(argv[1], "probe")) return cmd_probe(a);
    usage();
    return 2;
}
