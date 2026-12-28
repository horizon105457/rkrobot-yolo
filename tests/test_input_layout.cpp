// CPU-only synthetic layout tests. memfd + the DMABUF allocator labels exercise
// native ranges, NOT hardware DMABUF/RGA/cache correctness.
#include "../app/frame_json.hpp"
#include "../app/input_layout.hpp"
#include <cmath>
#include <gst/allocators/gstfdmemory.h>
#include <sys/mman.h>
#include <unistd.h>

static GstMemory *memory(gsize size, bool dmabuf, guint8 value = 0)
{
    int fd = memfd_create("yolo-layout-test", MFD_CLOEXEC);
    g_assert_cmpint(fd, >=, 0);
    g_assert_cmpint(ftruncate(fd, size), ==, 0);
    std::vector<guint8> data(size, value);
    g_assert_cmpint(pwrite(fd, data.data(), data.size(), 0), ==, static_cast<ssize_t>(data.size()));
    GstAllocator *allocator = dmabuf ? gst_dmabuf_allocator_new() : gst_fd_allocator_new();
    auto *result = dmabuf ? gst_dmabuf_allocator_alloc(allocator, fd, size)
                          : gst_fd_allocator_alloc(allocator, fd, size, GST_FD_MEMORY_FLAG_NONE);
    gst_object_unref(allocator);
    return result;
}
static GstCaps *caps(int width, int height)
{
    return gst_caps_new_simple("video/x-raw", "format", G_TYPE_STRING, "NV12", "width", G_TYPE_INT,
                               width, "height", G_TYPE_INT, height, nullptr);
}
static void meta(GstBuffer *buffer, int width, int height, int stride, gsize y, gsize uv,
                 int uv_stride = 0)
{
    gsize offsets[GST_VIDEO_MAX_PLANES] = {y, uv};
    gint strides[GST_VIDEO_MAX_PLANES] = {stride, uv_stride ? uv_stride : stride};
    g_assert_nonnull(gst_buffer_add_video_meta_full(buffer, GST_VIDEO_FRAME_FLAG_NONE,
                                                    GST_VIDEO_FORMAT_NV12, width, height, 2,
                                                    offsets, strides));
}
static GstVideoInfo admit(GstBuffer *buffer, int width, int height)
{
    GstVideoInfo info{};
    const char *reason = nullptr;
    auto *c = caps(width, height);
    g_assert_true(yolo::nv12_layout(buffer, c, &info, &reason));
    gst_caps_unref(c);
    return info;
}
static void system_memory()
{
    auto *buffer = gst_buffer_new_allocate(nullptr, 192, nullptr);
    gst_buffer_memset(buffer, 0, 36, 192);
    auto info = admit(buffer, 16, 8);
    yolo::DirectSource plan;
    const char *reason = nullptr;
    g_assert_false(yolo::direct_source(buffer, info, plan, reason));
    std::vector<uint8_t> packed;
    yolo::pack_nv12(buffer, info, packed);
    g_assert_cmpuint(packed.back(), ==, 36);
    gst_buffer_unref(buffer);
}
static void direct_layouts()
{
    struct Case {
        int width, height, stride, storage, base, y, uv, x, row;
    };
    const Case cases[] = {
        {16, 8, 16, 8, 0, 0, 128, 0, 0},
        // Current SCAM side-by-side output: metadata strip remains in FD.
        {3840, 1200, 4000, 1200, 0, 160, 4800160, 160, 0},
        // GstMemory view starts at physical row 2; VideoMeta offsets are logical.
        {16, 8, 16, 12, 32, 0, 176, 0, 2},
    };
    for (const auto &c : cases) {
        auto *buffer = gst_buffer_new();
        auto *m = memory(static_cast<gsize>(c.stride) * c.storage * 3 / 2, true);
        if (c.base)
            gst_memory_resize(m, c.base, m->size - c.base);
        gst_buffer_append_memory(buffer, m);
        meta(buffer, c.width, c.height, c.stride, c.y, c.uv);
        auto info = admit(buffer, c.width, c.height);
        yolo::DirectSource plan;
        const char *reason = nullptr;
        g_assert_true(yolo::direct_source(buffer, info, plan, reason));
        g_assert_cmpint(plan.x, ==, c.x);
        g_assert_cmpint(plan.y, ==, c.row);
        g_assert_cmpint(plan.rows, ==, c.storage);
        g_assert_cmpint(plan.stride, ==, c.stride);
        gst_buffer_unref(buffer);
    }
}
static void pack_split_planes()
{
    auto *buffer = gst_buffer_new();
    // The memory boundary at byte 53 is inside a visible luma row.
    gst_buffer_append_memory(buffer, memory(53, false, 46));
    gst_buffer_append_memory(buffer, memory(75, false, 77));
    gst_buffer_append_memory(buffer, memory(64, false, 133));
    meta(buffer, 16, 8, 16, 0, 128);
    auto info = admit(buffer, 16, 8);
    yolo::DirectSource plan;
    const char *reason = nullptr;
    g_assert_false(yolo::direct_source(buffer, info, plan, reason));
    std::vector<uint8_t> packed;
    g_assert_cmpint(yolo::pack_nv12(buffer, info, packed), ==, 16);
    g_assert_cmpuint(packed.size(), ==, 192);
    for (size_t i = 0; i < packed.size(); ++i)
        g_assert_cmpint(packed[i], ==, i < 53 ? 46 : (i < 128 ? 77 : 133));
    gst_buffer_unref(buffer);
}
static void pack_offsets_strides()
{
    auto *buffer = gst_buffer_new();
    auto *m = memory(400, false);
    // Pixel values deliberately differ from stride padding and pre-plane bytes.
    const int fd = gst_fd_memory_get_fd(m);
    std::vector<uint8_t> y(10, 31), uv(10, 207);
    for (int row = 0; row < 8; ++row)
        g_assert_cmpint(pwrite(fd, y.data(), y.size(), 8 + row * 20), ==, 10);
    for (int row = 0; row < 4; ++row)
        g_assert_cmpint(pwrite(fd, uv.data(), uv.size(), 200 + row * 24), ==, 10);
    gst_buffer_append_memory(buffer, m);
    meta(buffer, 10, 8, 20, 8, 200, 24);
    auto info = admit(buffer, 10, 8);
    std::vector<uint8_t> packed;
    const int stride = yolo::pack_nv12(buffer, info, packed);
    g_assert_cmpint(stride, ==, 16);
    for (int row = 0; row < 12; ++row)
        for (int col = 0; col < stride; ++col)
            g_assert_cmpint(packed[row * stride + col], ==,
                            col < 10 ? (row < 8 ? 31 : 207) : (row < 8 ? 16 : 128));
    gst_buffer_unref(buffer);
}
static void reject_unrepresentable()
{
    auto *buffer = gst_buffer_new();
    gst_buffer_append_memory(buffer, memory(256, true));
    meta(buffer, 16, 8, 16, 0, 129); // Logical bounds valid, implicit UV storage invalid.
    auto info = admit(buffer, 16, 8);
    yolo::DirectSource plan;
    const char *reason = nullptr;
    g_assert_false(yolo::direct_source(buffer, info, plan, reason));
    g_assert_nonnull(reason);
    gst_buffer_get_video_meta(buffer)->offset[1] = 128;
    gst_buffer_add_video_crop_meta(buffer);
    g_assert_false(yolo::direct_source(buffer, info, plan, reason));
    gst_buffer_unref(buffer);
}
static void geometry_and_plane_bounds()
{
    g_assert_true(yolo::supported_nv12_geometry(3840, 1200, 2));
    g_assert_false(yolo::supported_nv12_geometry(3839, 1200, 2));
    g_assert_false(yolo::supported_nv12_geometry(3842, 1200, 2));
    g_assert_false(yolo::supported_nv12_geometry(3840, 1199, 2));
    g_assert_false(yolo::supported_nv12_geometry(0, 8, 1));
    auto *buffer = gst_buffer_new();
    gst_buffer_append_memory(buffer, memory(192, true));
    meta(buffer, 16, 8, 16, 0, 128);
    auto *c = caps(16, 8);
    GstVideoInfo info{};
    const char *reason = nullptr;
    auto *video = gst_buffer_get_video_meta(buffer);
    for (const int stride : {15, -16}) {
        video->stride[0] = stride;
        g_assert_false(yolo::nv12_layout(buffer, c, &info, &reason));
    }
    video->stride[0] = 16;
    video->offset[1] = 129;
    g_assert_false(yolo::nv12_layout(buffer, c, &info, &reason));
    gst_caps_unref(c);
    gst_buffer_unref(buffer);
}
static void letterbox_pixels()
{
    // RGB channel order, non-visible stride bytes, pad value and normalization.
    std::vector<uint8_t> rgb = {255, 0, 128, 0, 255, 64, 9, 9, 9};
    std::vector<__fp16> tensor;
    yolo::letterbox_rgb(rgb.data(), rgb.size(), 2, 1, 3, 4, 3, tensor);
    g_assert_cmpuint(tensor.size(), ==, 36);
    const int p = (1 * 4 + 1) * 3;
    g_assert_cmpfloat(tensor[p], ==, 1.0f);
    g_assert_cmpfloat(tensor[p + 1], ==, 0.0f);
    g_assert_cmpfloat(tensor[p + 2], ==, static_cast<__fp16>(128.0f / 255.0f));
    g_assert_cmpfloat(tensor[p + 3], ==, 0.0f);
    g_assert_cmpfloat(tensor[p + 4], ==, 1.0f);
    g_assert_cmpfloat(tensor[0], ==, static_cast<__fp16>(114.0f / 255.0f));
    g_assert_cmpfloat(tensor[p + 6], ==, static_cast<__fp16>(114.0f / 255.0f));
    bool failed = false;
    try {
        yolo::letterbox_rgb(rgb.data(), rgb.size(), 4, 1, 3, 4, 3, tensor);
    } catch (const std::runtime_error &) {
        failed = true;
    }
    g_assert_true(failed);
}
static void identity_json_precision()
{
    // Above 2^53: an unquoted JSON number would lose the low bit in JS.
    const auto frame = yolo::json_u64(UINT64_C(9007199254740993));
    g_assert_cmpstr(frame.c_str(), ==, "\"9007199254740993\"");
    const auto timestamp = yolo::json_u64(UINT64_MAX);
    g_assert_cmpstr(timestamp.c_str(), ==, "\"18446744073709551615\"");
}
int main(int argc, char **argv)
{
    gst_init(&argc, &argv);
    g_test_init(&argc, &argv, nullptr);
    g_test_add_func("/yolo/system-memory", system_memory);
    g_test_add_func("/yolo/direct-layouts", direct_layouts);
    g_test_add_func("/yolo/pack-split-planes", pack_split_planes);
    g_test_add_func("/yolo/pack-offsets-strides", pack_offsets_strides);
    g_test_add_func("/yolo/reject-unrepresentable", reject_unrepresentable);
    g_test_add_func("/yolo/letterbox-pixels", letterbox_pixels);
    g_test_add_func("/yolo/geometry-plane-bounds", geometry_and_plane_bounds);
    g_test_add_func("/yolo/identity-json-precision", identity_json_precision);
    return g_test_run();
}
