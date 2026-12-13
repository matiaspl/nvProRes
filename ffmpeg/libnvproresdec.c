/*
 * ProRes decoder using nvProRes (CUDA, with CPU fallback).
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * Produces the samples FFmpeg's prores decoder produces with its C IDCT
 * (the x86 SIMD IDCT differs on saturated content). Pixel formats and
 * precision follow proresdec: 12-bit output for ap4h/ap4x, 10-bit otherwise.
 * The reference is FFmpeg 9.1, the latest release.
 *
 * Up to -frames_in_flight frames are decoded at once (the library's
 * submit/retrieve API), so frames come out that many packets behind the
 * input. The entropy decoder runs one GPU thread per slice plane, which
 * leaves most of the GPU idle for one frame; several frames fill it.
 *
 * Frames can stay on the GPU as CUDA frames (AV_PIX_FMT_CUDA, with the
 * software format above), for a pipeline that goes on there (prores_cuda's
 * encoder, CUDA filters). The CUDA device must be the primary context, as
 * for the encoder's CUDA frames:
 *   -init_hw_device cuda=cu:0,primary_ctx=1 -hwaccel cuda -hwaccel_device cu
 *   -hwaccel_output_format cuda -c:v prores_cuda -i in.mov
 * Without primary_ctx=1 the decoder warns and outputs host frames.
 */
#include "config.h"

#include "libavutil/hwcontext.h"
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"
#if CONFIG_CUDA
#include "libavutil/hwcontext_cuda_internal.h"   /* the device's flags, as nvdec.c */
#endif

#include "avcodec.h"
#include "codec_internal.h"
#include "decode.h"
#include "hwconfig.h"

#include <nvprores.h>
#include <string.h>

typedef struct NvProResDecContext {
    const AVClass* class;
    int backend;
    int device;
    int threads;
    int depth;
    NvProResDecoder* dec;
    int precision;
    int cuda;                     /* CUDA frames may be offered (primary context) */
    enum AVPixelFormat sw_fmt;    /* the format negotiated last, and its size */
    int width, height;
    int memory;                   /* NVPRORES_MEMORY_DEVICE for CUDA frames */
    /* frames in flight, oldest at head: the output frame and its packet,
     * both kept until the frame is retrieved */
    struct {
        AVFrame* frame;
        AVPacket* pkt;
    } fifo[8];
    int head, count, eof;
} NvProResDecContext;

#if CONFIG_CUDA
/* Whether the caller's CUDA device (-hwaccel cuda) can take the decoded
 * frames: the library works in the device's primary context. Picks that
 * device and the CUDA backend. */
static int cuda_device_usable(AVCodecContext* avctx)
{
    NvProResDecContext* s = avctx->priv_data;
    AVHWDeviceContext* dc;
    AVCUDADeviceContext* hw;

    if (avctx->hw_frames_ctx)
        dc = ((AVHWFramesContext*)avctx->hw_frames_ctx->data)->device_ctx;
    else if (avctx->hw_device_ctx)
        dc = (AVHWDeviceContext*)avctx->hw_device_ctx->data;
    else
        return 0;
    if (dc->type != AV_HWDEVICE_TYPE_CUDA) return 0;
    hw = dc->hwctx;
    if (!hw->internal || !(hw->internal->flags & AV_CUDA_USE_PRIMARY_CONTEXT)) {
        av_log(avctx, AV_LOG_WARNING, "CUDA frames need the primary context "
               "(-init_hw_device cuda=cu:0,primary_ctx=1 -hwaccel_device cu): "
               "decoding to host frames\n");
        return 0;
    }
    if (s->backend == NVPRORES_BACKEND_CPU) return 0;
    s->device = (int)hw->internal->cuda_device;
    s->backend = NVPRORES_BACKEND_CUDA;
    return 1;
}

/* CUDA frames of sw at the current size, from the caller's frames context
 * if it matches, else from one made on its device. */
static int setup_cuda_frames(AVCodecContext* avctx, enum AVPixelFormat sw)
{
    AVBufferRef* ref;
    AVHWFramesContext* fc;
    int ret;

    if (avctx->hw_frames_ctx) {
        fc = (AVHWFramesContext*)avctx->hw_frames_ctx->data;
        if (fc->format == AV_PIX_FMT_CUDA && fc->sw_format == sw &&
            fc->width >= avctx->width && fc->height >= avctx->height)
            return 0;
        if (!avctx->hw_device_ctx) {
            av_log(avctx, AV_LOG_ERROR, "the CUDA frames context is not for %s %dx%d\n",
                   av_get_pix_fmt_name(sw), avctx->width, avctx->height);
            return AVERROR(EINVAL);
        }
    }
    ref = av_hwframe_ctx_alloc(avctx->hw_device_ctx);
    if (!ref) return AVERROR(ENOMEM);
    fc = (AVHWFramesContext*)ref->data;
    fc->format = AV_PIX_FMT_CUDA;
    fc->sw_format = sw;
    fc->width = avctx->width;
    fc->height = avctx->height;
    if ((ret = av_hwframe_ctx_init(ref)) < 0) {
        av_buffer_unref(&ref);
        return ret;
    }
    av_buffer_unref(&avctx->hw_frames_ctx);
    avctx->hw_frames_ctx = ref;
    return 0;
}
#endif

/* Output format for frames of sw: CUDA frames when the caller asks for them
 * (get_format) and can have them, else sw. */
static int negotiate_format(AVCodecContext* avctx, enum AVPixelFormat sw)
{
    NvProResDecContext* s = avctx->priv_data;
    enum AVPixelFormat fmts[3];
    int n = 0, ret;

    if (sw == s->sw_fmt && avctx->width == s->width && avctx->height == s->height) return 0;
#if CONFIG_CUDA
    if (s->cuda) fmts[n++] = AV_PIX_FMT_CUDA;
#endif
    fmts[n++] = sw;
    fmts[n] = AV_PIX_FMT_NONE;
    ret = ff_get_format(avctx, fmts);
    if (ret < 0) return ret;
    s->memory = NVPRORES_MEMORY_HOST;
#if CONFIG_CUDA
    if (ret == AV_PIX_FMT_CUDA) {
        int err = setup_cuda_frames(avctx, sw);
        if (err < 0) return err;
        s->memory = NVPRORES_MEMORY_DEVICE;
    }
#endif
    avctx->pix_fmt = ret;
    s->sw_fmt = sw;
    s->width = avctx->width;
    s->height = avctx->height;
    return 0;
}

static av_cold int nvpr_decode_init(AVCodecContext* avctx)
{
    NvProResDecContext* s = avctx->priv_data;
    int err = 0;

    s->sw_fmt = AV_PIX_FMT_NONE;
#if CONFIG_CUDA
    s->cuda = cuda_device_usable(avctx);
#endif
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
    if (nvprores_decoder_set_queue_depth(s->dec, s->depth)) return AVERROR(EINVAL);
    for (int i = 0; i < s->depth; i++) {
        s->fifo[i].frame = av_frame_alloc();
        s->fifo[i].pkt = av_packet_alloc();
        if (!s->fifo[i].frame || !s->fifo[i].pkt) return AVERROR(ENOMEM);
    }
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

/* Takes s->fifo[tail].pkt (just read) and queues its decode. */
static int submit_packet(AVCodecContext* avctx, int tail)
{
    NvProResDecContext* s = avctx->priv_data;
    AVFrame* frame = s->fifo[tail].frame;
    AVPacket* avpkt = s->fifo[tail].pkt;
    NvProResFrameInfo fi;
    NvProResImage img;
    int nvfmt = 0, err, ret;

    err = nvprores_probe(avpkt->data, avpkt->size, &fi);
    if (err) {
        av_log(avctx, AV_LOG_ERROR, "invalid frame header\n");
        return AVERROR_INVALIDDATA;
    }
    if ((ret = ff_set_dimensions(avctx, fi.width, fi.height)) < 0) return ret;
    {
        const enum AVPixelFormat sw = pick_format(&fi, s->precision, &nvfmt);
        if (sw == AV_PIX_FMT_NONE) return AVERROR_INVALIDDATA;
        if ((ret = negotiate_format(avctx, sw)) < 0) return ret;
    }
    /* as proresdec in FFmpeg 9.1: the header values, unchanged */
    avctx->color_primaries = fi.color_primaries;
    avctx->color_trc = fi.color_trc;
    avctx->colorspace = fi.color_matrix;
    avctx->color_range = AVCOL_RANGE_MPEG;

    /* takes this packet's properties (pts, ...) */
    if ((ret = ff_get_buffer(avctx, frame, 0)) < 0) return ret;
    if (fi.interlace != NVPRORES_PROGRESSIVE) {
        frame->flags |= AV_FRAME_FLAG_INTERLACED;
        if (fi.interlace == NVPRORES_INTERLACED_TFF) frame->flags |= AV_FRAME_FLAG_TOP_FIELD_FIRST;
    }
    frame->pict_type = AV_PICTURE_TYPE_I;
    frame->flags |= AV_FRAME_FLAG_KEY;

    memset(&img, 0, sizeof(img));
    img.format = nvfmt;
    img.memory = s->memory;   /* CUDA frames: device pointers, the software format's planes */
    img.width = fi.width;
    img.height = fi.height;
    for (int i = 0; i < 4; i++) {
        img.data[i] = frame->data[i];
        img.linesize[i] = frame->linesize[i];
    }
    err = nvprores_decode_submit(s->dec, avpkt->data, avpkt->size, &img, NULL);
    if (err) {
        av_frame_unref(frame);
        av_log(avctx, AV_LOG_ERROR, "nvprores: %s\n", nvprores_error_string(err));
        return err == NVPRORES_ERR_INVALID_DATA ? AVERROR_INVALIDDATA : AVERROR_EXTERNAL;
    }
    s->count++;
    return 0;
}

static int retrieve_frame(AVCodecContext* avctx, AVFrame* out, int wait)
{
    NvProResDecContext* s = avctx->priv_data;
    AVFrame* frame = s->fifo[s->head].frame;
    int err = nvprores_decode_retrieve(s->dec, wait, NULL);

    if (err == NVPRORES_ERR_AGAIN) return AVERROR(EAGAIN);
    av_packet_unref(s->fifo[s->head].pkt);
    s->head = (s->head + 1) % s->depth;
    s->count--;
    if (err == NVPRORES_ERR_SLICE_ERRORS) {
        av_log(avctx, AV_LOG_WARNING, "some slices could not be decoded\n");
        frame->decode_error_flags = FF_DECODE_ERROR_INVALID_BITSTREAM;
    } else if (err) {
        av_frame_unref(frame);
        av_log(avctx, AV_LOG_ERROR, "nvprores: %s\n", nvprores_error_string(err));
        return err == NVPRORES_ERR_INVALID_DATA ? AVERROR_INVALIDDATA : AVERROR_EXTERNAL;
    }
    av_frame_move_ref(out, frame);
    return 0;
}

static int nvpr_receive_frame(AVCodecContext* avctx, AVFrame* out)
{
    NvProResDecContext* s = avctx->priv_data;
    int ret;

    /* keep the queue full while input comes */
    while (!s->eof && s->count < s->depth) {
        const int tail = (s->head + s->count) % s->depth;
        ret = ff_decode_get_packet(avctx, s->fifo[tail].pkt);
        if (ret == AVERROR_EOF) {
            s->eof = 1;
        } else if (ret == AVERROR(EAGAIN)) {
            /* no input now: hand out a finished frame if there is one */
            return s->count ? retrieve_frame(avctx, out, 0) : ret;
        } else if (ret < 0) {
            return ret;
        } else if ((ret = submit_packet(avctx, tail)) < 0) {
            av_packet_unref(s->fifo[tail].pkt);
            return ret;
        }
    }
    if (!s->count) return AVERROR_EOF;
    return retrieve_frame(avctx, out, 1);
}

static void drain(NvProResDecContext* s)
{
    while (s->count) {
        nvprores_decode_retrieve(s->dec, 1, NULL);
        av_frame_unref(s->fifo[s->head].frame);
        av_packet_unref(s->fifo[s->head].pkt);
        s->head = (s->head + 1) % s->depth;
        s->count--;
    }
}

static av_cold void nvpr_decode_flush(AVCodecContext* avctx)
{
    NvProResDecContext* s = avctx->priv_data;
    if (s->dec) drain(s);
    s->head = s->eof = 0;
}

static av_cold int nvpr_decode_close(AVCodecContext* avctx)
{
    NvProResDecContext* s = avctx->priv_data;
    if (s->dec) drain(s);
    nvprores_decoder_destroy(s->dec);
    s->dec = NULL;
    for (int i = 0; i < FF_ARRAY_ELEMS(s->fifo); i++) {
        av_frame_free(&s->fifo[i].frame);
        av_packet_free(&s->fifo[i].pkt);
    }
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
    { "frames_in_flight", "frames decoded at once (output is delayed by as many)", OFFSET(depth),
      AV_OPT_TYPE_INT, { .i64 = 3 }, 1, 8, VD },
    { NULL }
};

#if CONFIG_CUDA
static const AVCodecHWConfigInternal* const nvpr_dec_hw_configs[] = {
    &(const AVCodecHWConfigInternal) {
        .public = {
            .pix_fmt     = AV_PIX_FMT_CUDA,
            .methods     = AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX |
                           AV_CODEC_HW_CONFIG_METHOD_HW_FRAMES_CTX,
            .device_type = AV_HWDEVICE_TYPE_CUDA,
        },
        .hwaccel = NULL,
    },
    NULL
};
#endif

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
    .p.capabilities = AV_CODEC_CAP_DR1 | AV_CODEC_CAP_HARDWARE | AV_CODEC_CAP_DELAY,
    .p.priv_class   = &nvpr_decoder_class,
    .p.wrapper_name = "libnvprores",
    .priv_data_size = sizeof(NvProResDecContext),
    .init           = nvpr_decode_init,
    FF_CODEC_RECEIVE_FRAME_CB(nvpr_receive_frame),
    .flush          = nvpr_decode_flush,
    .close          = nvpr_decode_close,
#if CONFIG_CUDA
    .hw_configs     = nvpr_dec_hw_configs,
#endif
    .caps_internal  = FF_CODEC_CAP_INIT_CLEANUP,
};
