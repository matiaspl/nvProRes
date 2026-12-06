/*
 * ProRes encoder using nvProRes (CUDA, with CPU fallback).
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * Output is the stream prores_ks (FFmpeg 9.1, the latest release) produces
 * for the same options: the library is a port of prores_ks and both of its
 * backends are bit-exact with it.
 * Option names and defaults follow prores_ks; -q:v selects a fixed
 * quantiser exactly as there.
 */
#include "libavutil/mem.h"
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"

#include "avcodec.h"
#include "codec_internal.h"
#include "encode.h"

#include <nvprores.h>
#include <string.h>

typedef struct NvProResEncContext {
    const AVClass* class;
    int profile;
    int mbs_per_slice;
    int bits_per_mb;
    int quant_mat;
    int alpha_bits;
    char* vendor;
    int backend;
    int device;
    int threads;

    int format;
    NvProResEncoder* enc[3];   /* progressive, tff, bff */
    uint8_t* buf;
    size_t buf_size;
} NvProResEncContext;

static int map_format(enum AVPixelFormat f)
{
    switch (f) {
    case AV_PIX_FMT_YUV422P10: return NVPRORES_FMT_YUV422P10;
    case AV_PIX_FMT_YUV444P10: return NVPRORES_FMT_YUV444P10;
    case AV_PIX_FMT_YUVA444P10: return NVPRORES_FMT_YUVA444P10;
    default: return NVPRORES_FMT_NONE;
    }
}

static int map_error(int err)
{
    switch (err) {
    case NVPRORES_OK: return 0;
    case NVPRORES_ERR_INVALID_PARAMETER:
    case NVPRORES_ERR_UNSUPPORTED_FORMAT: return AVERROR(EINVAL);
    case NVPRORES_ERR_OUT_OF_MEMORY: return AVERROR(ENOMEM);
    case NVPRORES_ERR_NOT_IMPLEMENTED: return AVERROR(ENOSYS);
    default: return AVERROR_EXTERNAL;
    }
}

static NvProResEncoder* get_encoder(AVCodecContext* avctx, int interlace, int* err)
{
    NvProResEncContext* s = avctx->priv_data;
    NvProResEncodeParams p;

    if (s->enc[interlace]) return s->enc[interlace];
    nvprores_encode_params_default(&p);
    p.width = avctx->width;
    p.height = avctx->height;
    p.profile = s->profile;
    p.mbs_per_slice = s->mbs_per_slice;
    p.bits_per_mb = s->bits_per_mb;
    p.quant_matrix = s->quant_mat;
    p.qscale = avctx->global_quality / FF_QP2LAMBDA;
    p.alpha_bits = s->alpha_bits;
    p.interlace = interlace;
    p.color_primaries = avctx->color_primaries & 0xff;   /* a byte, as prores_ks writes it */
    p.color_trc = avctx->color_trc & 0xff;
    p.color_matrix = avctx->colorspace & 0xff;
    if (s->vendor) {
        if (strlen(s->vendor) != 4) {
            av_log(avctx, AV_LOG_ERROR, "vendor ID should be 4 bytes\n");
            *err = AVERROR(EINVAL);
            return NULL;
        }
        memcpy(p.vendor, s->vendor, 4);
    }
    p.backend = s->backend;
    p.device = s->device;
    p.threads = s->threads;
    s->enc[interlace] = nvprores_encoder_create(&p, s->format, err);
    if (!s->enc[interlace]) {
        av_log(avctx, AV_LOG_ERROR, "nvprores: %s\n", nvprores_error_string(*err));
        *err = map_error(*err);
        return NULL;
    }
    av_log(avctx, AV_LOG_VERBOSE, "nvprores: %s backend, profile %d%s\n",
           nvprores_backend_name(nvprores_encoder_backend(s->enc[interlace])),
           nvprores_encoder_profile(s->enc[interlace]),
           interlace ? (interlace == NVPRORES_INTERLACED_TFF ? ", tff" : ", bff") : "");
    return s->enc[interlace];
}

static av_cold int nvpr_encode_init(AVCodecContext* avctx)
{
    NvProResEncContext* s = avctx->priv_data;
    NvProResEncoder* enc;
    int err = 0;

    s->format = map_format(avctx->pix_fmt);
    if (s->format == NVPRORES_FMT_NONE) return AVERROR(EINVAL);
    /* The profile (and so the codec tag) is known once one encoder exists. */
    enc = get_encoder(avctx, (avctx->flags & AV_CODEC_FLAG_INTERLACED_DCT) ?
                      NVPRORES_INTERLACED_TFF : NVPRORES_PROGRESSIVE, &err);
    if (!enc) return err;
    avctx->codec_tag = nvprores_profile_fourcc(nvprores_encoder_profile(enc));
    avctx->profile = nvprores_encoder_profile(enc);
    avctx->bits_per_raw_sample = 10;
    return 0;
}

static int nvpr_encode_frame(AVCodecContext* avctx, AVPacket* pkt, const AVFrame* frame,
                             int* got_packet)
{
    NvProResEncContext* s = avctx->priv_data;
    NvProResImage img;
    NvProResEncoder* enc;
    size_t bytes = 0, need;
    int interlace = NVPRORES_PROGRESSIVE, err = 0, ret;

    if (avctx->flags & AV_CODEC_FLAG_INTERLACED_DCT)
        interlace = (frame->flags & AV_FRAME_FLAG_TOP_FIELD_FIRST) ? NVPRORES_INTERLACED_TFF
                                                                   : NVPRORES_INTERLACED_BFF;
    enc = get_encoder(avctx, interlace, &err);
    if (!enc) return err;

    memset(&img, 0, sizeof(img));
    img.format = s->format;
    img.memory = NVPRORES_MEMORY_HOST;
    img.width = frame->width;
    img.height = frame->height;
    for (int i = 0; i < 4; i++) {
        img.data[i] = frame->data[i];
        img.linesize[i] = frame->linesize[i];
    }

    need = nvprores_encoder_max_frame_size(enc);
    if (s->buf_size < need) {
        av_freep(&s->buf);
        s->buf = av_malloc(need);
        if (!s->buf) {
            s->buf_size = 0;
            return AVERROR(ENOMEM);
        }
        s->buf_size = need;
    }
    err = nvprores_encode(enc, &img, s->buf, s->buf_size, &bytes);
    if (err) {
        av_log(avctx, AV_LOG_ERROR, "nvprores: %s\n", nvprores_error_string(err));
        return map_error(err);
    }
    if ((ret = ff_get_encode_buffer(avctx, pkt, bytes, 0)) < 0) return ret;
    memcpy(pkt->data, s->buf, bytes);
    /* prores_ks takes the colour description from each frame */
    pkt->data[22] = frame->color_primaries;
    pkt->data[23] = frame->color_trc;
    pkt->data[24] = frame->colorspace;
    *got_packet = 1;
    return 0;
}

static av_cold int nvpr_encode_close(AVCodecContext* avctx)
{
    NvProResEncContext* s = avctx->priv_data;
    for (int i = 0; i < 3; i++) {
        nvprores_encoder_destroy(s->enc[i]);
        s->enc[i] = NULL;
    }
    av_freep(&s->buf);
    s->buf_size = 0;
    return 0;
}

#define OFFSET(x) offsetof(NvProResEncContext, x)
#define VE AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_ENCODING_PARAM
static const AVOption options[] = {
    { "mbs_per_slice", "macroblocks per slice", OFFSET(mbs_per_slice), AV_OPT_TYPE_INT,
      { .i64 = 8 }, 1, 8, VE },
    { "profile", NULL, OFFSET(profile), AV_OPT_TYPE_INT, { .i64 = NVPRORES_PROFILE_AUTO },
      NVPRORES_PROFILE_AUTO, NVPRORES_PROFILE_4444XQ, VE, .unit = "profile" },
    { "auto", NULL, 0, AV_OPT_TYPE_CONST, { .i64 = NVPRORES_PROFILE_AUTO }, 0, 0, VE, .unit = "profile" },
    { "proxy", NULL, 0, AV_OPT_TYPE_CONST, { .i64 = NVPRORES_PROFILE_PROXY }, 0, 0, VE, .unit = "profile" },
    { "lt", NULL, 0, AV_OPT_TYPE_CONST, { .i64 = NVPRORES_PROFILE_LT }, 0, 0, VE, .unit = "profile" },
    { "standard", NULL, 0, AV_OPT_TYPE_CONST, { .i64 = NVPRORES_PROFILE_STANDARD }, 0, 0, VE, .unit = "profile" },
    { "hq", NULL, 0, AV_OPT_TYPE_CONST, { .i64 = NVPRORES_PROFILE_HQ }, 0, 0, VE, .unit = "profile" },
    { "4444", NULL, 0, AV_OPT_TYPE_CONST, { .i64 = NVPRORES_PROFILE_4444 }, 0, 0, VE, .unit = "profile" },
    { "4444xq", NULL, 0, AV_OPT_TYPE_CONST, { .i64 = NVPRORES_PROFILE_4444XQ }, 0, 0, VE, .unit = "profile" },
    { "vendor", "vendor ID", OFFSET(vendor), AV_OPT_TYPE_STRING, { .str = "Lavc" }, 0, 0, VE },
    { "bits_per_mb", "desired bits per macroblock", OFFSET(bits_per_mb), AV_OPT_TYPE_INT,
      { .i64 = 0 }, 0, 8192, VE },
    { "quant_mat", "quantiser matrix", OFFSET(quant_mat), AV_OPT_TYPE_INT, { .i64 = -1 }, -1,
      NVPRORES_QMAT_DEFAULT, VE, .unit = "quant_mat" },
    { "auto", NULL, 0, AV_OPT_TYPE_CONST, { .i64 = -1 }, 0, 0, VE, .unit = "quant_mat" },
    { "proxy", NULL, 0, AV_OPT_TYPE_CONST, { .i64 = NVPRORES_QMAT_PROXY }, 0, 0, VE, .unit = "quant_mat" },
    { "lt", NULL, 0, AV_OPT_TYPE_CONST, { .i64 = NVPRORES_QMAT_LT }, 0, 0, VE, .unit = "quant_mat" },
    { "standard", NULL, 0, AV_OPT_TYPE_CONST, { .i64 = NVPRORES_QMAT_STANDARD }, 0, 0, VE, .unit = "quant_mat" },
    { "hq", NULL, 0, AV_OPT_TYPE_CONST, { .i64 = NVPRORES_QMAT_HQ }, 0, 0, VE, .unit = "quant_mat" },
    { "default", NULL, 0, AV_OPT_TYPE_CONST, { .i64 = NVPRORES_QMAT_DEFAULT }, 0, 0, VE, .unit = "quant_mat" },
    { "alpha_bits", "bits for alpha plane", OFFSET(alpha_bits), AV_OPT_TYPE_INT, { .i64 = 16 }, 0, 16, VE },
    { "backend", "where to encode", OFFSET(backend), AV_OPT_TYPE_INT, { .i64 = NVPRORES_BACKEND_AUTO },
      NVPRORES_BACKEND_AUTO, NVPRORES_BACKEND_CUDA, VE, .unit = "backend" },
    { "auto", "CUDA if a device is present, else CPU", 0, AV_OPT_TYPE_CONST, { .i64 = NVPRORES_BACKEND_AUTO }, 0, 0, VE, .unit = "backend" },
    { "cpu", NULL, 0, AV_OPT_TYPE_CONST, { .i64 = NVPRORES_BACKEND_CPU }, 0, 0, VE, .unit = "backend" },
    { "cuda", NULL, 0, AV_OPT_TYPE_CONST, { .i64 = NVPRORES_BACKEND_CUDA }, 0, 0, VE, .unit = "backend" },
    { "gpu", "CUDA device index", OFFSET(device), AV_OPT_TYPE_INT, { .i64 = 0 }, 0, 64, VE },
    { "cpu_threads", "CPU backend threads (0 = all cores)", OFFSET(threads), AV_OPT_TYPE_INT,
      { .i64 = 0 }, 0, 256, VE },
    { NULL }
};

static const AVClass nvpr_encoder_class = {
    .class_name = "prores_cuda encoder",
    .item_name  = av_default_item_name,
    .option     = options,
    .version    = LIBAVUTIL_VERSION_INT,
};

const FFCodec ff_prores_cuda_encoder = {
    .p.name         = "prores_cuda",
    CODEC_LONG_NAME("Apple ProRes (nvProRes, CUDA)"),
    .p.type         = AVMEDIA_TYPE_VIDEO,
    .p.id           = AV_CODEC_ID_PRORES,
    .p.capabilities = AV_CODEC_CAP_DR1 | AV_CODEC_CAP_HARDWARE |
                      AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
    .p.priv_class   = &nvpr_encoder_class,
    .p.wrapper_name = "libnvprores",
    .priv_data_size = sizeof(NvProResEncContext),
    .init           = nvpr_encode_init,
    FF_CODEC_ENCODE_CB(nvpr_encode_frame),
    .close          = nvpr_encode_close,
    /* The formats prores_ks takes, so FFmpeg hands both encoders the same
     * frames (offering 12-bit or packed formats makes FFmpeg convert to them
     * instead, and the library's conversion is not swscale's). The C API
     * accepts more formats directly. */
    CODEC_PIXFMTS(AV_PIX_FMT_YUV422P10, AV_PIX_FMT_YUV444P10, AV_PIX_FMT_YUVA444P10),
    .color_ranges   = AVCOL_RANGE_MPEG,
    .caps_internal  = FF_CODEC_CAP_INIT_CLEANUP,
};
