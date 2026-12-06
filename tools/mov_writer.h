// SPDX-License-Identifier: LGPL-2.1-or-later
/*
 * Minimal QuickTime (.mov) writer for one ProRes video track. Enough for
 * FFmpeg, QuickTime and NLEs to open the result. Frames are appended to an
 * mdat box; the moov box is written on close.
 */
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

class MovWriter {
public:
    bool open(const char* path, int width, int height, uint32_t fourcc_le, int fps_num, int fps_den,
              bool alpha, int interlace /* 0 prog, 1 tff, 2 bff */)
    {
        f_ = std::fopen(path, "wb");
        if (!f_) return false;
        w_ = width; h_ = height; tag_ = fourcc_le; num_ = fps_num; den_ = fps_den;
        alpha_ = alpha; interlace_ = interlace;
        // ftyp
        Box b;
        b.u32(20); b.tag("ftyp"); b.tag("qt  "); b.u32(0x200); b.tag("qt  ");
        std::fwrite(b.d.data(), 1, b.d.size(), f_);
        // mdat with 64-bit size, patched on close
        Box m;
        m.u32(1); m.tag("mdat"); m.u64(0);
        mdat_pos_ = 20;
        std::fwrite(m.d.data(), 1, m.d.size(), f_);
        pos_ = 20 + 16;
        return true;
    }

    bool write(const uint8_t* data, size_t size)
    {
        if (std::fwrite(data, 1, size, f_) != size) return false;
        offsets_.push_back(pos_);
        sizes_.push_back((uint32_t)size);
        pos_ += size;
        return true;
    }

    bool close()
    {
        if (!f_) return false;
        uint64_t mdat_size = pos_ - mdat_pos_;
        std::fseek(f_, (long)(mdat_pos_ + 8), SEEK_SET);
        uint8_t s[8];
        for (int i = 0; i < 8; i++) s[i] = (uint8_t)(mdat_size >> (56 - 8 * i));
        std::fwrite(s, 1, 8, f_);
        std::fseek(f_, 0, SEEK_END);
        Box moov = build_moov();
        std::fwrite(moov.d.data(), 1, moov.d.size(), f_);
        std::fclose(f_);
        f_ = nullptr;
        return true;
    }

private:
    struct Box {
        std::vector<uint8_t> d;
        void u8(uint32_t v) { d.push_back((uint8_t)v); }
        void u16(uint32_t v) { u8(v >> 8); u8(v); }
        void u32(uint32_t v) { u16(v >> 16); u16(v); }
        void u64(uint64_t v) { u32((uint32_t)(v >> 32)); u32((uint32_t)v); }
        void tag(const char* t) { for (int i = 0; i < 4; i++) u8((uint8_t)t[i]); }
        void zeros(int n) { for (int i = 0; i < n; i++) u8(0); }
        void append(const Box& b) { d.insert(d.end(), b.d.begin(), b.d.end()); }
        size_t begin(const char* t) { size_t at = d.size(); u32(0); tag(t); return at; }
        void end(size_t at)
        {
            uint32_t n = (uint32_t)(d.size() - at);
            d[at] = (uint8_t)(n >> 24); d[at + 1] = (uint8_t)(n >> 16);
            d[at + 2] = (uint8_t)(n >> 8); d[at + 3] = (uint8_t)n;
        }
        void matrix()
        {
            u32(0x10000); u32(0); u32(0); u32(0); u32(0x10000); u32(0); u32(0); u32(0); u32(0x40000000);
        }
    };

    Box build_moov()
    {
        const uint32_t n = (uint32_t)sizes_.size();
        const uint32_t timescale = (uint32_t)num_;
        const uint64_t duration = (uint64_t)n * (uint32_t)den_;
        Box b;
        size_t moov = b.begin("moov");
        size_t mvhd = b.begin("mvhd");
        b.u32(0); b.u32(0); b.u32(0); b.u32(timescale); b.u32((uint32_t)duration);
        b.u32(0x10000); b.u16(0x100); b.zeros(10); b.matrix(); b.zeros(24); b.u32(2);
        b.end(mvhd);
        size_t trak = b.begin("trak");
        size_t tkhd = b.begin("tkhd");
        b.u32(0xf); b.u32(0); b.u32(0); b.u32(1); b.u32(0); b.u32((uint32_t)duration);
        b.zeros(8); b.u16(0); b.u16(0); b.u16(0); b.u16(0); b.matrix();
        b.u32((uint32_t)w_ << 16); b.u32((uint32_t)h_ << 16);
        b.end(tkhd);
        size_t mdia = b.begin("mdia");
        size_t mdhd = b.begin("mdhd");
        b.u32(0); b.u32(0); b.u32(0); b.u32(timescale); b.u32((uint32_t)duration); b.u16(0); b.u16(0);
        b.end(mdhd);
        size_t hdlr = b.begin("hdlr");
        b.u32(0); b.tag("mhlr"); b.tag("vide"); b.zeros(12); b.u8(0);
        b.end(hdlr);
        size_t minf = b.begin("minf");
        size_t vmhd = b.begin("vmhd");
        b.u32(1); b.zeros(8);
        b.end(vmhd);
        size_t hdlr2 = b.begin("hdlr");
        b.u32(0); b.tag("dhlr"); b.tag("alis"); b.zeros(12); b.u8(0);
        b.end(hdlr2);
        size_t dinf = b.begin("dinf");
        size_t dref = b.begin("dref");
        b.u32(0); b.u32(1);
        size_t alis = b.begin("alis");
        b.u32(1);
        b.end(alis);
        b.end(dref);
        b.end(dinf);
        size_t stbl = b.begin("stbl");
        size_t stsd = b.begin("stsd");
        b.u32(0); b.u32(1);
        size_t entry = b.d.size();
        b.u32(0);
        for (int i = 0; i < 4; i++) b.u8((tag_ >> (8 * i)) & 0xff);
        b.zeros(6); b.u16(1);
        b.u16(0); b.u16(0); b.tag("appl"); b.u32(0); b.u32(0x400);
        b.u16((uint32_t)w_); b.u16((uint32_t)h_); b.u32(0x480000); b.u32(0x480000); b.u32(0); b.u16(1);
        b.zeros(32); b.u16(alpha_ ? 32 : 24); b.u16(0xffff);
        if (interlace_) {
            size_t fiel = b.begin("fiel");
            b.u8(2); b.u8(interlace_ == 1 ? 9 : 14);
            b.end(fiel);
        }
        b.end(entry);
        b.end(stsd);
        size_t stts = b.begin("stts");
        b.u32(0); b.u32(1); b.u32(n); b.u32((uint32_t)den_);
        b.end(stts);
        size_t stsc = b.begin("stsc");
        b.u32(0); b.u32(1); b.u32(1); b.u32(1); b.u32(1);
        b.end(stsc);
        size_t stsz = b.begin("stsz");
        b.u32(0); b.u32(0); b.u32(n);
        for (uint32_t s : sizes_) b.u32(s);
        b.end(stsz);
        size_t co64 = b.begin("co64");
        b.u32(0); b.u32(n);
        for (uint64_t o : offsets_) b.u64(o);
        b.end(co64);
        b.end(stbl);
        b.end(minf);
        b.end(mdia);
        b.end(trak);
        b.end(moov);
        return b;
    }

    std::FILE* f_ = nullptr;
    int w_ = 0, h_ = 0, num_ = 25, den_ = 1, interlace_ = 0;
    bool alpha_ = false;
    uint32_t tag_ = 0;
    uint64_t mdat_pos_ = 0, pos_ = 0;
    std::vector<uint64_t> offsets_;
    std::vector<uint32_t> sizes_;
};
