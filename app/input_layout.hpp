#pragma once

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstring>
#include <gst/allocators/allocators.h>
#include <gst/video/video.h>
#include <stdexcept>
#include <vector>

namespace yolo
{
inline bool supported_nv12_geometry(int width, int height, int views)
{
    return (views == 1 || views == 2) && width > 0 && height > 0 && width <= 8128 &&
           height <= 8128 && width % (2 * views) == 0 && height % 2 == 0;
}

// Resolve linear planes once. GstVideoMeta overrides the default caps layout.
inline bool nv12_layout(GstBuffer *buffer, const GstCaps *caps, GstVideoInfo *info,
                        const char **reason)
{
    auto reject = [reason](const char *text) {
        *reason = text;
        return false;
    };
    if (!buffer || !caps || !gst_caps_is_fixed(caps) || !gst_video_info_from_caps(info, caps) ||
        GST_VIDEO_INFO_FORMAT(info) != GST_VIDEO_FORMAT_NV12 ||
        !supported_nv12_geometry(info->width, info->height, 1) ||
        GST_VIDEO_INFO_IS_INTERLACED(info))
        return reject("expected progressive linear NV12");
    const GstStructure *s = gst_caps_get_structure(caps, 0);
    if (gst_structure_has_field(s, "drm-format") || gst_structure_has_field(s, "modifier"))
        return reject("unsupported DRM layout");
    if (const auto *m = gst_buffer_get_video_meta(buffer)) {
        if (m->format != GST_VIDEO_FORMAT_NV12 || m->n_planes != 2 ||
            m->width != guint(info->width) || m->height != guint(info->height))
            return reject("inconsistent video metadata");
        for (int p = 0; p < 2; ++p) {
            info->stride[p] = m->stride[p];
            info->offset[p] = m->offset[p];
        }
    }
    const gsize total = gst_buffer_get_size(buffer);
    gsize end[2];
    for (int p = 0; p < 2; ++p) {
        if (info->stride[p] < info->width)
            return reject("invalid plane stride");
        const gsize span = gsize((info->height >> p) - 1) * info->stride[p] + info->width;
        if (span > total || info->offset[p] > total - span)
            return reject("plane outside buffer");
        end[p] = info->offset[p] + span;
    }
    if (info->offset[0] < end[1] && info->offset[1] < end[0])
        return reject("overlapping planes");
    return true;
}

struct DirectSource {
    int fd = -1;
    int allocation_bytes = 0;
    int stride = 0, rows = 0, x = 0, y = 0;
};

// Public admission checks logical planes first. This stricter hardware adapter
// resolves native GstMemory base + plane skip into an FD-relative RGA ROI.
// Single allocation only: multiple memories (including FD aliases) use packing.
inline bool direct_source(GstBuffer *buffer, const GstVideoInfo &info, DirectSource &out,
                          const char *&reason)
{
    if (gst_buffer_get_video_crop_meta(buffer)) {
        reason = "VideoCropMeta needs an explicit upstream crop";
        return false;
    }
    if (gst_buffer_n_memory(buffer) != 1 || info.stride[0] != info.stride[1]) {
        reason = "multiple memories or different plane strides";
        return false;
    }
    auto *memory = gst_buffer_peek_memory(buffer, 0);
    if (!gst_is_dmabuf_memory(memory)) {
        reason = "memory is not DMABUF";
        return false;
    }
    gsize base = 0, maximum = 0;
    const gsize size = gst_memory_get_sizes(memory, &base, &maximum);
    gsize physical[2]{};
    for (guint p = 0; p < 2; ++p) {
        const gsize rows = GST_VIDEO_INFO_COMP_HEIGHT(&info, p);
        const gsize bytes =
            gsize(GST_VIDEO_INFO_COMP_WIDTH(&info, p)) * GST_VIDEO_INFO_COMP_PSTRIDE(&info, p);
        guint first = 0, count = 0;
        gsize skip = 0;
        const gsize span = (rows - 1) * gsize(info.stride[p]) + bytes;
        if (!gst_buffer_find_memory(buffer, info.offset[p], span, &first, &count, &skip) || first ||
            count != 1 || base > maximum || size > maximum - base || skip > size ||
            span > size - skip) {
            reason = "plane is not contained in one native memory";
            return false;
        }
        physical[p] = base + skip;
    }
    const gsize stride = info.stride[0];
    if (!stride || stride % 16 || stride > 32768 || maximum > INT_MAX) {
        reason = "RGA stride/alignment/allocation limit";
        return false;
    }
    const gsize x = physical[0] % stride, y = physical[0] / stride;
    if (x % 2 || y % 2 || x + GST_VIDEO_INFO_WIDTH(&info) > stride || y > 8192) {
        reason = "RGA source ROI alignment/bounds";
        return false;
    }
    const gsize uv_roi = (y / 2) * stride + x;
    if (physical[1] < uv_roi || (physical[1] - uv_roi) % stride) {
        reason = "UV plane does not match implicit RGA NV12 placement";
        return false;
    }
    const gsize rows = (physical[1] - uv_roi) / stride;
    if (rows % 2 || rows < y + GST_VIDEO_INFO_HEIGHT(&info) || rows > 8192 ||
        stride * rows * 3 / 2 > maximum) {
        reason = "NV12 storage rows/allocation bounds";
        return false;
    }
    out = {gst_dmabuf_memory_get_fd(memory), static_cast<int>(maximum), static_cast<int>(stride),
           static_cast<int>(rows),           static_cast<int>(x),       static_cast<int>(y)};
    reason = nullptr;
    return true;
}

// Explicit copy path for linear layouts the RGA import ABI cannot express.
// Use logical buffer ranges so a visible row can cross GstMemory boundaries.
inline int pack_nv12(GstBuffer *buffer, const GstVideoInfo &info, std::vector<uint8_t> &packed)
{
    const int width = GST_VIDEO_INFO_WIDTH(&info), height = GST_VIDEO_INFO_HEIGHT(&info);
    const int stride = (width + 15) & ~15;
    packed.resize(static_cast<size_t>(stride) * height * 3 / 2);
    auto extract = [buffer](gsize offset, uint8_t *dest, gsize bytes) {
        if (gst_buffer_extract(buffer, offset, dest, bytes) != bytes)
            throw std::runtime_error("cannot read complete NV12 memory range");
    };
    for (guint p = 0; p < 2; ++p) {
        const int rows = p ? height / 2 : height;
        auto *dest = packed.data() + (p ? static_cast<size_t>(stride) * height : 0);
        if (info.stride[p] == width && stride == width) {
            extract(info.offset[p], dest, static_cast<size_t>(width) * rows);
            continue;
        }
        for (int row = 0; row < rows; ++row) {
            extract(info.offset[p] + static_cast<size_t>(row) * info.stride[p], dest, width);
            std::fill(dest + width, dest + stride, p ? 128 : 16);
            dest += stride;
        }
    }
    return stride;
}
inline void letterbox_rgb(const uint8_t *rgb, size_t bytes, int width, int height, int stride,
                          int model_width, int model_height, std::vector<__fp16> &tensor)
{
    if (width <= 0 || height <= 0 || width > model_width || height > model_height ||
        stride < width || bytes < (static_cast<size_t>(stride) * (height - 1) + width) * 3)
        throw std::runtime_error("invalid RGB letterbox geometry");
    tensor.resize(static_cast<size_t>(model_width) * model_height * 3,
                  static_cast<__fp16>(114.0f / 255.0f));
    const int pad_x = (model_width - width) / 2, pad_y = (model_height - height) / 2;
    for (int y = 0; y < height; ++y) {
        const auto *source = rgb + static_cast<size_t>(y) * stride * 3;
        auto *destination =
            tensor.data() + (static_cast<size_t>(y + pad_y) * model_width + pad_x) * 3;
        for (int x = 0; x < width * 3; ++x)
            destination[x] = static_cast<float>(source[x]) / 255.0f;
    }
}
} // namespace yolo
