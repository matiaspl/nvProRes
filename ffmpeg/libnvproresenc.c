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
 *
 * Up to -frames_in_flight frames (default 8 for CUDA frames, 3 for host
 * frames) are encoded at once (the library's submit/retrieve API), so
 * packets come out that many frames behind the input. CUDA frames (hwupload, NVDEC) are encoded in place; they must live
 * in the device's primary CUDA context
 * (-init_hw_device cuda=cu:0,primary_ctx=1 -filter_hw_device cu with the
 * hwupload filter; hwupload_cuda makes a context of its own). Their software
 * format must be one of the three software formats (yuva444p10 for 4444
 * with alpha) or p210/p216; name the source's own format before the upload,
 * e.g. format=yuv422p10le,hwupload (a conversion costs a swscale pass).
 */
#include "config.h"

#include "libavutil/frame.h"
#include "libavutil/hwcontext.h"
#include "libavutil/mem.h"
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"
#if CONFIG_CUDA
#include "libavutil/hwcontext_cuda_internal.h"   /* the device's flags, as nvdec.c */
#endif

#include "avcodec.h"
#include "codec_internal.h"
#include "encode.h"
#include "hwconfig.h"

#include <nvprores.h>
#include <string.h>

_Static_assert(NVPRORES_PACKET_PADDING >= AV_INPUT_BUFFER_PADDING_SIZE,
               "library packets carry FFmpeg's padding");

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
    int depth;

    int format;
    int memory;                /* NVPRORES_MEMORY_DEVICE for CUDA frames */
    void* input_stream;        /* the CUDA frames' stream, or NULL */
    NvProResEncoder* enc[3];   /* progressive, tff, bff */

    /* Frames submitted and not yet retrieved, oldest at `head`. Each holds
     * its frame (the library reads it until retrieve) and the encoder it
     * went to; packets come back in this order across the three encoders. */
    struct {
        AVFrame* frame;
        int interlace;
    } fifo[8];
    int head, count;
    AVFrame* next;             /* frame from ff_encode_get_frame, not yet submitted */
    int eof;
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
    case NVPRORES_ERR_AGAIN: return AVERROR(EAGAIN);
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
    p.backend = s->memory == NVPRORES_MEMORY_DEVICE ? NVPRORES_BACKEND_CUDA : s->backend;
    p.device = s->device;
    p.threads = s->threads;
    p.queue_depth = s->depth;
    s->enc[interlace] = nvprores_encoder_create(&p, s->format, err);
    if (!s->enc[interlace]) {
        av_log(avctx, AV_LOG_ERROR, "nvprores: %s\n", nvprores_error_string(*err));
        *err = map_error(*err);
        return NULL;
    }
    if (s->input_stream &&
        (*err = nvprores_encoder_set_input_stream(s->enc[interlace], s->input_stream))) {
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

#if CONFIG_CUDA
/* CUDA frames: the software format, the device and the stream they come
 * from. */
static int init_cuda_frames(AVCodecContext* avctx)
{
    NvProResEncContext* s = avctx->priv_data;
    AVHWFramesContext* fc;
    AVCUDADeviceContext* hw;
    AVFrame* probe;
    int err, device = 0;

    if (!avctx->hw_frames_ctx) {
        av_log(avctx, AV_LOG_ERROR, "CUDA frames without a hw_frames_ctx\n");
        return AVERROR(EINVAL);
    }
    fc = (AVHWFramesContext*)avctx->hw_frames_ctx->data;
    hw = fc->device_ctx->hwctx;
    /* 10-bit 4:2:2 is uploaded as p210 or p216; the library reads their top
     * 10 bits. p210 holds a 10-bit source exactly; swscale's conversion to
     * p216 does not, so p216 frames need not give prores_ks's packets. */
    s->format = fc->sw_format == AV_PIX_FMT_P210 ? NVPRORES_FMT_P210 :
                fc->sw_format == AV_PIX_FMT_P216 ? NVPRORES_FMT_P216 :
                map_format(fc->sw_format);
    if (s->format == NVPRORES_FMT_NONE) {
        av_log(avctx, AV_LOG_ERROR, "CUDA frames of %s are not supported (use %s)\n",
               av_get_pix_fmt_name(fc->sw_format),
               "p210, p216, yuv422p10le, yuv444p10le or yuva444p10le, "
               "e.g. -vf format=p210le,hwupload");
        return AVERROR(EINVAL);
    }
    if (!hw->internal || !(hw->internal->flags & AV_CUDA_USE_PRIMARY_CONTEXT)) {
        av_log(avctx, AV_LOG_ERROR, "CUDA frames must be in the primary context: "
               "-init_hw_device cuda=cu:0,primary_ctx=1 -filter_hw_device cu and the "
               "hwupload filter (hwupload_cuda makes a context of its own)\n");
        return AVERROR(EINVAL);
    }
    /* which device: ask the library about a frame from the pool */
    probe = av_frame_alloc();
    if (!probe) return AVERROR(ENOMEM);
    if ((err = av_hwframe_get_buffer(avctx->hw_frames_ctx, probe, 0)) < 0) {
        av_frame_free(&probe);
        return err;
    }
    err = nvprores_device_of_pointer(probe->data[0], &device);
    av_frame_free(&probe);
    if (err) {
        av_log(avctx, AV_LOG_ERROR, "nvprores: CUDA frame: %s\n", nvprores_error_string(err));
        return map_error(err);
    }
    s->device = device;
    s->memory = NVPRORES_MEMORY_DEVICE;
    s->input_stream = hw->stream;
    return 0;
}
#endif

static av_cold int nvpr_encode_init(AVCodecContext* avctx)
{
    NvProResEncContext* s = avctx->priv_data;
    NvProResEncoder* enc;
    int err = 0;

    s->memory = NVPRORES_MEMORY_HOST;
    if (avctx->pix_fmt == AV_PIX_FMT_CUDA) {
#if CONFIG_CUDA
        if ((err = init_cuda_frames(avctx)) < 0) return err;
#else
        return AVERROR(ENOSYS);
#endif
    } else {
        s->format = map_format(avctx->pix_fmt);
    }
    /* auto: CUDA frames keep the GPU busier with more frames at once (one
     * 1080p frame does not fill it); host frames are limited by the copy
     * into page-locked memory, which more frames do not help. Measured on
     * an RTX 4000 Ada: 1080p CUDA frames reach ~90% of FFmpeg's own
     * upload rate at 8, 60-65% at 3. About 30 MB per frame at 1080p, 130 MB
     * at 2160p 4444. */
    if (s->depth <= 0) s->depth = s->memory == NVPRORES_MEMORY_DEVICE ? 8 : 3;
    if (s->format == NVPRORES_FMT_NONE) return AVERROR(EINVAL);
    s->next = av_frame_alloc();
    if (!s->next) return AVERROR(ENOMEM);
    for (int i = 0; i < s->depth; i++)
        if (!(s->fifo[i].frame = av_frame_alloc())) return AVERROR(ENOMEM);
    /* The profile (and so the codec tag) is known once one encoder exists. */
    enc = get_encoder(avctx, (avctx->flags & AV_CODEC_FLAG_INTERLACED_DCT) ?
                      NVPRORES_INTERLACED_TFF : NVPRORES_PROGRESSIVE, &err);
    if (!enc) return err;
    avctx->codec_tag = nvprores_profile_fourcc(nvprores_encoder_profile(enc));
    avctx->profile = nvprores_encoder_profile(enc);
    avctx->bits_per_raw_sample = 10;
    return 0;
}

/* Queue s->next; on success the fifo owns its reference. */
static int submit_frame(AVCodecContext* avctx)
{
    NvProResEncContext* s = avctx->priv_data;
    AVFrame* frame = s->next;
    NvProResImage img;
    NvProResEncoder* enc;
    int interlace = NVPRORES_PROGRESSIVE, err = 0, slot;

    if (avctx->flags & AV_CODEC_FLAG_INTERLACED_DCT)
        interlace = (frame->flags & AV_FRAME_FLAG_TOP_FIELD_FIRST) ? NVPRORES_INTERLACED_TFF
                                                                   : NVPRORES_INTERLACED_BFF;
    enc = get_encoder(avctx, interlace, &err);
    if (!enc) return err;

    memset(&img, 0, sizeof(img));
    img.format = s->format;
    img.memory = s->memory;
    img.width = frame->width;
    img.height = frame->height;
    for (int i = 0; i < 4; i++) {
        img.data[i] = frame->data[i];
        img.linesize[i] = frame->linesize[i];
    }
    err = nvprores_encode_submit(enc, &img, NULL);
    if (err) {
        av_log(avctx, AV_LOG_ERROR, "nvprores: %s\n", nvprores_error_string(err));
        return map_error(err);
    }
    slot = (s->head + s->count) % s->depth;
    s->fifo[slot].interlace = interlace;
    av_frame_move_ref(s->fifo[slot].frame, frame);
    s->count++;
    return 0;
}

/* Oldest frame's packet. With wait = 0, AVERROR(EAGAIN) while it is not
 * finished. */
static void release_packet(void* opaque, uint8_t* data)
{
    nvprores_packet_buffer_release(opaque);
}

/* The packet is the library's buffer (page-locked, written by the GPU),
 * handed over rather than copied: a 2160p 4444 packet is tens of MB. */
static int retrieve_packet(AVCodecContext* avctx, AVPacket* pkt, int wait)
{
    NvProResEncContext* s = avctx->priv_data;
    AVFrame* frame = s->fifo[s->head].frame;
    NvProResPacket out;
    NvProResPacketBuffer* buf;
    uint8_t* data;
    int err, ret;

    err = nvprores_encode_retrieve_buffer(s->enc[s->fifo[s->head].interlace], wait, &out, &buf);
    if (err == NVPRORES_ERR_AGAIN) return AVERROR(EAGAIN);
    s->head = (s->head + 1) % s->depth;
    s->count--;
    if (err) {
        av_frame_unref(frame);
        av_log(avctx, AV_LOG_ERROR, "nvprores: %s\n", nvprores_error_string(err));
        return map_error(err);
    }
    /* writable, followed by NVPRORES_PACKET_PADDING zero bytes */
    data = (uint8_t*)out.data;
    pkt->buf = av_buffer_create(data, out.size + NVPRORES_PACKET_PADDING, release_packet, buf, 0);
    if (!pkt->buf) {
        nvprores_packet_buffer_release(buf);
        av_frame_unref(frame);
        return AVERROR(ENOMEM);
    }
    pkt->data = data;
    pkt->size = out.size;
    /* prores_ks takes the colour description from each frame */
    data[22] = frame->color_primaries;
    data[23] = frame->color_trc;
    data[24] = frame->colorspace;
    pkt->pts = pkt->dts = frame->pts;
    pkt->duration = frame->duration;
    pkt->flags |= AV_PKT_FLAG_KEY;
    ret = ff_encode_reordered_opaque(avctx, pkt, frame);
    av_frame_unref(frame);
    return ret;
}

static int nvpr_receive_packet(AVCodecContext* avctx, AVPacket* pkt)
{
    NvProResEncContext* s = avctx->priv_data;
    int ret;

    /* keep the queue full while input comes */
    while (!s->eof && s->count < s->depth) {
        ret = ff_encode_get_frame(avctx, s->next);
        if (ret == AVERROR_EOF) {
            s->eof = 1;
        } else if (ret == AVERROR(EAGAIN)) {
            /* no input now: hand out a finished frame if there is one */
            return s->count ? retrieve_packet(avctx, pkt, 0) : ret;
        } else if (ret < 0) {
            return ret;
        } else if ((ret = submit_frame(avctx)) < 0) {
            av_frame_unref(s->next);
            return ret;
        }
    }
    if (!s->count) return AVERROR_EOF;
    return retrieve_packet(avctx, pkt, 1);
}

static av_cold int nvpr_encode_close(AVCodecContext* avctx)
{
    NvProResEncContext* s = avctx->priv_data;
    for (int i = 0; i < 3; i++) {
        nvprores_encoder_destroy(s->enc[i]);
        s->enc[i] = NULL;
    }
    /* after the encoders: queued frames are read until they are destroyed */
    for (int i = 0; i < FF_ARRAY_ELEMS(s->fifo); i++) av_frame_free(&s->fifo[i].frame);
    av_frame_free(&s->next);
    s->count = 0;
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
    { "cpu_threads", "CPU threads: the CPU backend's workers, the CUDA backend's copies of "
      "frames into page-locked memory (0 = all cores / up to 8)", OFFSET(threads),
      AV_OPT_TYPE_INT, { .i64 = 0 }, 0, 256, VE },
    { "frames_in_flight", "frames encoded at once, output is delayed by as many "
      "(0 = auto: 8 for CUDA frames, 3 for host frames)", OFFSET(depth),
      AV_OPT_TYPE_INT, { .i64 = 0 }, 0, 8, VE },
    { NULL }
};

#if CONFIG_CUDA
static const AVCodecHWConfigInternal* const nvpr_hw_configs[] = {
    HW_CONFIG_ENCODER_FRAMES(CUDA, CUDA),
    NULL
};
#endif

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
    /* no AV_CODEC_CAP_DR1: packets are the library's own buffers */
    .p.capabilities = AV_CODEC_CAP_HARDWARE | AV_CODEC_CAP_DELAY |
                      AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
    .p.priv_class   = &nvpr_encoder_class,
    .p.wrapper_name = "libnvprores",
    .priv_data_size = sizeof(NvProResEncContext),
    .init           = nvpr_encode_init,
    FF_CODEC_RECEIVE_PACKET_CB(nvpr_receive_packet),
    .close          = nvpr_encode_close,
    /* The formats prores_ks takes, so FFmpeg hands both encoders the same
     * frames (offering 12-bit or packed formats makes FFmpeg convert to them
     * instead, and the library's conversion is not swscale's). The C API
     * accepts more formats directly. CUDA frames carry one of these three. */
#if CONFIG_CUDA
    CODEC_PIXFMTS(AV_PIX_FMT_YUV422P10, AV_PIX_FMT_YUV444P10, AV_PIX_FMT_YUVA444P10,
                  AV_PIX_FMT_CUDA),
    .hw_configs     = nvpr_hw_configs,
#else
    CODEC_PIXFMTS(AV_PIX_FMT_YUV422P10, AV_PIX_FMT_YUV444P10, AV_PIX_FMT_YUVA444P10),
#endif
    .color_ranges   = AVCOL_RANGE_MPEG,
    .caps_internal  = FF_CODEC_CAP_INIT_CLEANUP,
};
