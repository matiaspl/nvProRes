/*
 * ProRes decoder using nvProRes (CUDA, with CPU fallback).
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * Produces the samples FFmpeg's prores decoder produces with its C IDCT
 * (the x86 SIMD IDCT differs on saturated content). Pixel formats and
 * precision follow proresdec: 12-bit output for ap4h/ap4x, 10-bit otherwise.
 */
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"

#include "avcodec.h"
#include "codec_internal.h"
#include "decode.h"

#include <nvprores.h>
#include <string.h>

typedef struct NvProResDecContext {
    const AVClass* class;
    int backend;
    int device;
    int threads;
    NvProResDecoder* dec;
    int precision;
    enum AVColorPrimaries container_primaries;
    enum AVColorTransferCharacteristic container_trc;
    enum AVColorSpace container_colorspace;
} NvProResDecContext;

/* proresdec: header values 0, 2 (unspecified) and 3 (reserved) defer to the
 * container. */
static int describes_colour(int value, const char* name)
{
    return value != 0 && value != 2 && value != 3 && name;
}

static av_cold int nvpr_decode_init(AVCodecContext* avctx)
{
    NvProResDecContext* s = avctx->priv_data;
    int err = 0;

    s->dec = nvprores_decoder_create(s->backend, s->device, s->threads, &err);
    if (!s->dec) {
        av_log(avctx, AV_LOG_ERROR, "nvprores: %s\n", nvprores_error_string(err));
        return err == NVPRORES_ERR_OUT_OF_MEMORY ? AVERROR(ENOMEM) : AVERROR_EXTERNAL;
    }
    switch (avctx->codec_tag) {
    case MKTAG('a','p','4','h'):
    case MKTAG('a','p','4','x'):
        s->precision = 12;
        break;
    default:
        s->precision = 10;
    }
    nvprores_decoder_set_precision(s->dec, s->precision);
    s->container_primaries = avctx->color_primaries;
    s->container_trc = avctx->color_trc;
    s->container_colorspace = avctx->colorspace;
    avctx->bits_per_raw_sample = s->precision;
    av_log(avctx, AV_LOG_VERBOSE, "nvprores: %s backend\n",
           nvprores_backend_name(nvprores_decoder_backend(s->dec)));
    return 0;
}

static enum AVPixelFormat pick_format(const NvProResFrameInfo* fi, int precision, int* nv)
{
    static const struct { int c444, alpha, bits; enum AVPixelFormat av; int nv; } tab[] = {
        { 0, 0, 10, AV_PIX_FMT_YUV422P10, NVPRORES_FMT_YUV422P10 },
        { 1, 0, 10, AV_PIX_FMT_YUV444P10, NVPRORES_FMT_YUV444P10 },
        { 0, 1, 10, AV_PIX_FMT_YUVA422P10, NVPRORES_FMT_YUVA422P10 },
        { 1, 1, 10, AV_PIX_FMT_YUVA444P10, NVPRORES_FMT_YUVA444P10 },
        { 0, 0, 12, AV_PIX_FMT_YUV422P12, NVPRORES_FMT_YUV422P12 },
        { 1, 0, 12, AV_PIX_FMT_YUV444P12, NVPRORES_FMT_YUV444P12 },
        { 0, 1, 12, AV_PIX_FMT_YUVA422P12, NVPRORES_FMT_YUVA422P12 },
        { 1, 1, 12, AV_PIX_FMT_YUVA444P12, NVPRORES_FMT_YUVA444P12 },
    };
    for (int i = 0; i < (int)(sizeof(tab) / sizeof(tab[0])); i++)
        if (tab[i].c444 == fi->chroma_444 && tab[i].alpha == (fi->alpha_bits != 0) &&
            tab[i].bits == precision) {
            *nv = tab[i].nv;
            return tab[i].av;
        }
    return AV_PIX_FMT_NONE;
}

static int nvpr_decode_frame(AVCodecContext* avctx, AVFrame* frame, int* got_frame,
                             AVPacket* avpkt)
{
    NvProResDecContext* s = avctx->priv_data;
    NvProResFrameInfo fi;
    NvProResImage img;
    int nvfmt = 0, err, ret;

    err = nvprores_probe(avpkt->data, avpkt->size, &fi);
    if (err) {
        av_log(avctx, AV_LOG_ERROR, "invalid frame header\n");
        return AVERROR_INVALIDDATA;
    }
    if ((ret = ff_set_dimensions(avctx, fi.width, fi.height)) < 0) return ret;
    avctx->pix_fmt = pick_format(&fi, s->precision, &nvfmt);
    if (avctx->pix_fmt == AV_PIX_FMT_NONE) return AVERROR_INVALIDDATA;
    avctx->color_primaries = describes_colour(fi.color_primaries, av_color_primaries_name(fi.color_primaries)) ?
                             fi.color_primaries : s->container_primaries;
    avctx->color_trc = describes_colour(fi.color_trc, av_color_transfer_name(fi.color_trc)) ?
                       fi.color_trc : s->container_trc;
    avctx->colorspace = describes_colour(fi.color_matrix, av_color_space_name(fi.color_matrix)) ?
                        fi.color_matrix : s->container_colorspace;
    avctx->color_range = AVCOL_RANGE_MPEG;

    if ((ret = ff_get_buffer(avctx, frame, 0)) < 0) return ret;
    if (fi.interlace != NVPRORES_PROGRESSIVE) {
        frame->flags |= AV_FRAME_FLAG_INTERLACED;
        if (fi.interlace == NVPRORES_INTERLACED_TFF) frame->flags |= AV_FRAME_FLAG_TOP_FIELD_FIRST;
    }

    memset(&img, 0, sizeof(img));
    img.format = nvfmt;
    img.memory = NVPRORES_MEMORY_HOST;
    img.width = fi.width;
    img.height = fi.height;
    for (int i = 0; i < 4; i++) {
        img.data[i] = frame->data[i];
        img.linesize[i] = frame->linesize[i];
    }
    err = nvprores_decode(s->dec, avpkt->data, avpkt->size, &img);
    if (err == NVPRORES_ERR_SLICE_ERRORS) {
        av_log(avctx, AV_LOG_WARNING, "some slices could not be decoded\n");
        frame->decode_error_flags = FF_DECODE_ERROR_INVALID_BITSTREAM;
    } else if (err) {
        av_log(avctx, AV_LOG_ERROR, "nvprores: %s\n", nvprores_error_string(err));
        return err == NVPRORES_ERR_INVALID_DATA ? AVERROR_INVALIDDATA : AVERROR_EXTERNAL;
    }
    frame->pict_type = AV_PICTURE_TYPE_I;
    frame->flags |= AV_FRAME_FLAG_KEY;
    *got_frame = 1;
    return avpkt->size;
}

static av_cold int nvpr_decode_close(AVCodecContext* avctx)
{
    NvProResDecContext* s = avctx->priv_data;
    nvprores_decoder_destroy(s->dec);
    s->dec = NULL;
    return 0;
}

#define OFFSET(x) offsetof(NvProResDecContext, x)
#define VD AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_DECODING_PARAM
static const AVOption options[] = {
    { "backend", "where to decode", OFFSET(backend), AV_OPT_TYPE_INT, { .i64 = NVPRORES_BACKEND_AUTO },
      NVPRORES_BACKEND_AUTO, NVPRORES_BACKEND_CUDA, VD, .unit = "backend" },
    { "auto", "CUDA if a device is present, else CPU", 0, AV_OPT_TYPE_CONST, { .i64 = NVPRORES_BACKEND_AUTO }, 0, 0, VD, .unit = "backend" },
    { "cpu", NULL, 0, AV_OPT_TYPE_CONST, { .i64 = NVPRORES_BACKEND_CPU }, 0, 0, VD, .unit = "backend" },
    { "cuda", NULL, 0, AV_OPT_TYPE_CONST, { .i64 = NVPRORES_BACKEND_CUDA }, 0, 0, VD, .unit = "backend" },
    { "gpu", "CUDA device index", OFFSET(device), AV_OPT_TYPE_INT, { .i64 = 0 }, 0, 64, VD },
    { "cpu_threads", "CPU backend threads (0 = all cores)", OFFSET(threads), AV_OPT_TYPE_INT,
      { .i64 = 0 }, 0, 256, VD },
    { NULL }
};

static const AVClass nvpr_decoder_class = {
    .class_name = "prores_cuda decoder",
    .item_name  = av_default_item_name,
    .option     = options,
    .version    = LIBAVUTIL_VERSION_INT,
};

const FFCodec ff_prores_cuda_decoder = {
    .p.name         = "prores_cuda",
    CODEC_LONG_NAME("Apple ProRes (nvProRes, CUDA)"),
    .p.type         = AVMEDIA_TYPE_VIDEO,
    .p.id           = AV_CODEC_ID_PRORES,
    .p.capabilities = AV_CODEC_CAP_DR1 | AV_CODEC_CAP_HARDWARE,
    .p.priv_class   = &nvpr_decoder_class,
    .p.wrapper_name = "libnvprores",
    .priv_data_size = sizeof(NvProResDecContext),
    .init           = nvpr_decode_init,
    FF_CODEC_DECODE_CB(nvpr_decode_frame),
    .close          = nvpr_decode_close,
    .caps_internal  = FF_CODEC_CAP_INIT_CLEANUP,
};
