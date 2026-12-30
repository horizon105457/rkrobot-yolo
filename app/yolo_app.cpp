// rkrobot-yolo: single-NPU-core YOLO26n FP16 consumer.
//
// One GStreamer appsink for all video sources. No camera ownership policy.
#include "frame_json.hpp"
#include "input_layout.hpp"
#include "metadata.hpp"
#include <gst/app/gstappsink.h>
#include <gst/gst.h>
#include <gst/video/video.h>
#include <im2d.h>
#include <rknn_api.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>

#include <csignal>
#include <sstream>

#include <string>

#include <vector>

namespace
{

constexpr int kModelWidth = 640;
struct Config {
    std::string model = "/usr/share/roboforge/models/yolo";
    std::string pipeline;
    std::vector<std::string> labels;
    int frame_stride = 2;
    std::string view = "main";
    int core;
    float conf = 0.25f;
    float iou = 0.45f;
};

// Only small owned metadata survives preprocessing; never a source pixel copy.
struct FrameIdentity {
    int width = 0, height = 0, views = 1;
    uint64_t seq = 0, timestamp_ns = 0;
    std::string stream_id, stream_epoch, config_revision, timestamp_origin, clock_id;
    double received = 0.0;
    guint64 pts = GST_CLOCK_TIME_NONE, offset = GST_BUFFER_OFFSET_NONE;
};
struct SensorReadings {
    guint32 exposure_start_us = 0, exposure_end_us = 0;
    double acceleration_scale = 0, angular_velocity_scale = 0;
    RkrobotSensorScaleUnits scale_units{};
    std::vector<RkrobotImuSample> imu;
};
struct Prepared {
    SensorReadings sensor;
    std::vector<__fp16> tensor;
    FrameIdentity frame;
    int out_w = 0, out_h = 0, pad_x = 0, pad_y = 0;
    double scale = 1.0, prep_ms = 0.0;
};
using SamplePtr = std::unique_ptr<GstSample, decltype(&gst_sample_unref)>;
volatile std::sig_atomic_t interrupted = 0;
void signal_handler(int) { interrupted = 1; }

std::string json_string(const std::string &value)
{
    std::ostringstream out;
    out << '\"';
    for (unsigned char c : value) {
        if (c == '\"' || c == '\\')
            out << '\\' << c;
        else if (c < 0x20) {
            const char hex[] = "0123456789abcdef";
            out << "\\u00" << hex[c >> 4] << hex[c & 15];
        } else
            out << c;
    }
    out << '\"';
    return out.str();
}

struct Detection {
    int cls;
    float score;
    float x1, y1, x2, y2;
};

double now_seconds()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

[[noreturn]] void die(const std::string &message) { throw std::runtime_error(message); }

void check_rknn(int ret, const char *what)
{
    if (ret < 0)
        die(std::string("RKNN ") + what + " failed: " + std::to_string(ret));
}

void check_rga(IM_STATUS status, const char *what)
{
    if (status != IM_STATUS_SUCCESS && status != IM_STATUS_NOERROR)
        die(std::string("RGA ") + what + " failed: " + std::to_string(status));
}

std::string model_platform()
{
    std::ifstream dt("/sys/firmware/devicetree/base/compatible", std::ios::binary);
    std::string id, target;
    while (std::getline(dt, id, '\0')) {
        std::string candidate;
        if (id == "rockchip,rk3576")
            candidate = "rk3576";
        else if (id == "rockchip,rk3588s" || id == "rockchip,rk3588")
            candidate = "rk3588";
        else
            continue;
        if (!target.empty() && target != candidate)
            return {};
        target = candidate;
    }
    return target;
}

Config load_config(const std::string &path, int cores)
{
    Config cfg;
    cfg.core = cores - 1;
    YAML::Node root;
    try {
        root = YAML::LoadFile(path);
    } catch (const YAML::Exception &e) {
        die("cannot read " + path + ": " + e.what());
    }
    try {
        if (!root.IsMap())
            die("expected a YAML mapping");
        if (root["input"]) {
            auto c = root["input"];
            if (c["pipeline"])
                cfg.pipeline = c["pipeline"].as<std::string>();
            if (c["frame_stride"])
                cfg.frame_stride = c["frame_stride"].as<int>();
            if (c["view"])
                cfg.view = c["view"].as<std::string>();
        }
        if (root["model"]) {
            auto m = root["model"];
            if (m["directory"])
                cfg.model = m["directory"].as<std::string>();
            if (m["core"])
                cfg.core = m["core"].as<int>();
            if (m["conf"])
                cfg.conf = m["conf"].as<float>();
            if (m["iou"])
                cfg.iou = m["iou"].as<float>();
        }
    } catch (const YAML::Exception &e) {
        die("invalid " + path + ": " + e.what());
    }
    if (cfg.frame_stride != 1 && cfg.frame_stride != 2)
        die("input.frame_stride must be 1 or 2");
    if (cfg.view != "main" && cfg.view != "left" && cfg.view != "right")
        die("input.view must be main, left or right");
    if (cfg.core < 0 || cfg.core >= cores)
        die("model.core is out of range for this NPU");
    if (!std::isfinite(cfg.conf) || cfg.conf < 0 || cfg.conf > 1 || !std::isfinite(cfg.iou) ||
        cfg.iou < 0 || cfg.iou > 1)
        die("model conf/iou must be finite and in [0,1]");
    return cfg;
}

void print_config(const Config &c)
{
    std::cout << "model=" << c.model << "\n"
              << "pipeline_configured=" << !c.pipeline.empty() << "\n"
              << "frame_stride=" << c.frame_stride << "\n"
              << "view=" << c.view << "\n"
              << "core=" << c.core << "\n"
              << "conf=" << c.conf << "\n"
              << "iou=" << c.iou << std::endl;
}

std::vector<char> load_model(Config &cfg, const std::string &platform)
{
    if (cfg.model.empty() || cfg.model.front() != '/')
        die("absolute model directory required");
    const auto manifest = YAML::LoadFile(cfg.model + "/manifest.json");
    if (manifest["platform"].as<std::string>() != platform ||
        manifest["runtime"].as<std::string>() != "2.5.0" ||
        manifest["dtype"].as<std::string>() != "fp16" || manifest["npu_cores"].as<int>() != 1 ||
        manifest["format"].as<std::string>() != "xywh-class-scores")
        die("expected matching platform and RKNN 2.5.0 single-core FP16 xywh-class-scores");
    cfg.labels = manifest["labels"].as<std::vector<std::string>>();
    if (cfg.labels.empty() || cfg.labels.size() > 4096 ||
        std::any_of(cfg.labels.begin(), cfg.labels.end(), [](const auto &label) {
            return label.empty() || !g_utf8_validate(label.data(), label.size(), nullptr);
        }))
        die("expected nonempty UTF-8 class labels");
    const auto entry = manifest["artifacts"]["model.rknn"];
    const auto bytes = entry["bytes"].as<uint64_t>();
    const auto expected = entry["sha256"].as<std::string>();
    std::ifstream input(cfg.model + "/model.rknn", std::ios::binary | std::ios::ate);
    if (!input || !bytes || bytes > UINT32_MAX || input.tellg() != std::streamoff(bytes))
        die("missing or wrong-sized model.rknn");
    input.seekg(0);
    std::vector<char> payload(bytes);
    if (!input.read(payload.data(), bytes))
        die("failed to read model.rknn");
    g_autofree char *digest = g_compute_checksum_for_data(
        G_CHECKSUM_SHA256, reinterpret_cast<const guchar *>(payload.data()), bytes);
    if (expected != digest)
        die("model.rknn SHA256 mismatch");
    return payload;
}

class RknnEngine
{
  public:
    explicit RknnEngine(const Config &cfg, std::vector<char> model)
    {
        const auto classes = static_cast<uint32_t>(cfg.labels.size());
        check_rknn(rknn_init(&ctx_, model.data(), model.size(), 0, nullptr), "init");
        try {
            rknn_input_output_num io{};
            check_rknn(rknn_query(ctx_, RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io)), "io query");
            if (io.n_input != 1 || io.n_output != 1)
                die("expected one input/output");
            rknn_tensor_attr input{};
            input.index = 0;
            check_rknn(rknn_query(ctx_, RKNN_QUERY_NATIVE_INPUT_ATTR, &input, sizeof(input)),
                       "input attr");
            if (input.type != RKNN_TENSOR_FLOAT16 || input.fmt != RKNN_TENSOR_NHWC ||
                input.n_dims != 4 || input.dims[0] != 1 ||
                (input.dims[1] != 416 && input.dims[1] != 640) || input.dims[2] != kModelWidth ||
                input.dims[3] != 3 ||
                input.size != input.dims[1] * kModelWidth * 3 * sizeof(__fp16) ||
                input.size_with_stride != input.size ||
                (input.w_stride && input.w_stride != kModelWidth))
                die("expected packed native NHWC FP16 640x416 or 640x640 RGB input");
            model_height_ = input.dims[1];
            int predictions = 0;
            for (const int stride : {8, 16, 32})
                predictions += (kModelWidth / stride) * (model_height_ / stride);
            rknn_tensor_attr output{};
            output.index = 0;
            check_rknn(rknn_query(ctx_, RKNN_QUERY_OUTPUT_ATTR, &output, sizeof(output)),
                       "output attr");
            if (output.type != RKNN_TENSOR_FLOAT16 || output.n_dims != 3 || output.dims[0] != 1 ||
                output.dims[1] != 4 + classes ||
                output.dims[2] != static_cast<uint32_t>(predictions) ||
                output.n_elems != output.dims[2] * (4 + classes))
                die("YOLO output dimensions disagree with input pyramid");
            output_elems_ = output.n_elems;
            const rknn_core_mask mask = cfg.core == 0
                                            ? RKNN_NPU_CORE_0
                                            : (cfg.core == 1 ? RKNN_NPU_CORE_1 : RKNN_NPU_CORE_2);
            check_rknn(rknn_set_core_mask(ctx_, mask), "core mask");
        } catch (...) {
            rknn_destroy(ctx_);
            ctx_ = 0;
            throw;
        }
    }
    ~RknnEngine()
    {
        if (ctx_)
            rknn_destroy(ctx_);
    }
    RknnEngine(const RknnEngine &) = delete;
    RknnEngine &operator=(const RknnEngine &) = delete;

    int model_height() const { return model_height_; }

    template <typename Decoder>
    std::vector<Detection> infer(const std::vector<__fp16> &input, Decoder decode)
    {
        rknn_input in{};
        in.index = 0;
        in.buf = const_cast<__fp16 *>(input.data());
        in.size = static_cast<uint32_t>(input.size() * sizeof(__fp16));
        in.type = RKNN_TENSOR_FLOAT16;
        in.fmt = RKNN_TENSOR_NHWC;
        in.pass_through = 1;
        check_rknn(rknn_inputs_set(ctx_, 1, &in), "inputs_set");
        rknn_run_extend ext{};
        ext.non_block = 0;
        ext.timeout_ms = 5000;
        ext.fence_fd = -1;
        check_rknn(rknn_run(ctx_, &ext), "run");
        rknn_output out{};
        out.want_float = 0;
        check_rknn(rknn_outputs_get(ctx_, 1, &out, nullptr), "outputs_get");
        std::vector<Detection> result;
        try {
            if (!out.buf || out.size != output_elems_ * sizeof(__fp16))
                die("invalid RKNN output");
            // Decode the borrowed FP16 tensor directly. Only boxes outlive this scope.
            result = decode(static_cast<const __fp16 *>(out.buf), output_elems_);
        } catch (...) {
            rknn_outputs_release(ctx_, 1, &out);
            throw;
        }
        check_rknn(rknn_outputs_release(ctx_, 1, &out), "outputs_release");
        return result;
    }

  private:
    rknn_context ctx_ = 0;
    int model_height_ = 0;
    uint32_t output_elems_ = 0;
};

class RgaPreprocessor
{
  public:
    explicit RgaPreprocessor(std::string view) : view_(std::move(view)) {}
    uint64_t direct_count = 0, packed_count = 0;

    camio_v3::Metadata metadata;
    void process(SamplePtr &sample, Prepared &out, int model_height, uint64_t index)
    {
        GstBuffer *buffer = gst_sample_get_buffer(sample.get());
        GstCaps *caps = gst_sample_get_caps(sample.get());
        GstVideoInfo info{};
        const char *reason = nullptr;
        if (!buffer || !caps || !gst_video_info_from_caps(&info, caps))
            die("invalid video sample");
        const bool rgb = GST_VIDEO_INFO_FORMAT(&info) == GST_VIDEO_FORMAT_RGB;
        if (!rgb && !yolo::nv12_layout(buffer, caps, &info, &reason))
            die(std::string("invalid source layout: ") + reason);
        const int width = GST_VIDEO_INFO_WIDTH(&info), height = GST_VIDEO_INFO_HEIGHT(&info);
        if (!yolo::supported_nv12_geometry(width, height, 1) ||
            gst_buffer_get_video_crop_meta(buffer))
            die("RGA requires bounded even NV12 dimensions without VideoCropMeta");
        const auto *structure = gst_caps_get_structure(caps, 0);
        const char *mode = gst_structure_get_string(structure, "multiview-mode");
        int views = 1;
        if (gst_structure_has_field(structure, "views") &&
            !gst_structure_get_int(structure, "views", &views))
            die("invalid views in source caps");
        const auto flags = GST_VIDEO_INFO_MULTIVIEW_FLAGS(&info);
        const bool extracted_eye =
            mode && (!std::strcmp(mode, "left") || !std::strcmp(mode, "right"));
        if (flags != GST_VIDEO_MULTIVIEW_FLAGS_NONE ||
            !((views == 1 && (!mode || !std::strcmp(mode, "mono") || extracted_eye)) ||
              (views == 2 && mode && !std::strcmp(mode, "side-by-side"))))
            die("source must be mono or explicit two-view side-by-side without multiview flags");
        const int view_w = width / views;
        if (!yolo::supported_nv12_geometry(width, height, views) ||
            (views == 1 ? (extracted_eye ? view_ != mode : view_ != "main") : view_ == "main"))
            die("view must match mono or side-by-side camera geometry");
        out.frame = {width,
                     height,
                     views,
                     index,
                     0,
                     "",
                     "",
                     "",
                     "unknown",
                     "",
                     now_seconds(),
                     GST_BUFFER_PTS(buffer),
                     GST_BUFFER_OFFSET(buffer)};
        RkrobotCameraFrame identity{};
        if (metadata.frame(buffer, identity)) {
            out.frame.seq = identity.frame_id;
            out.frame.timestamp_ns = identity.timestamp_ns;
            out.frame.stream_id = identity.stream_id;
            out.frame.stream_epoch = identity.stream_epoch;
            out.frame.config_revision = identity.config_revision;
            out.frame.timestamp_origin = identity.timestamp_origin;
            out.frame.clock_id = identity.clock_id ? identity.clock_id : "";
        }
        out.sensor.imu.clear();
        RkrobotSensorFrame sensor{};
        if (metadata.sensor(buffer, sensor)) {
            out.sensor.exposure_start_us = sensor.exposure_start_us;
            out.sensor.exposure_end_us = sensor.exposure_end_us;
            out.sensor.acceleration_scale = sensor.acceleration_scale;
            out.sensor.angular_velocity_scale = sensor.angular_velocity_scale;
            out.sensor.scale_units = sensor.scale_units;
            if (sensor.imu_count)
                out.sensor.imu.assign(sensor.imu, sensor.imu + sensor.imu_count);
        }
        if (rgb) {
            if (width != kModelWidth || height != model_height || views != 1 ||
                GST_VIDEO_INFO_IS_INTERLACED(&info))
                die("RGB input requires a progressive model-sized single view");
            GstVideoFrame frame{};
            if (!gst_video_frame_map(&frame, &info, buffer, GST_MAP_READ))
                die("cannot read RGB video frame");
            const auto *row = static_cast<const uint8_t *>(GST_VIDEO_FRAME_PLANE_DATA(&frame, 0));
            const auto step = GST_VIDEO_FRAME_PLANE_STRIDE(&frame, 0);
            if (step < 3 * width) {
                gst_video_frame_unmap(&frame);
                die("invalid RGB stride");
            }
            out.tensor.resize(size_t(width) * height * 3);
            for (int y = 0; y < height; ++y)
                for (int x = 0; x < 3 * width; ++x)
                    out.tensor[size_t(y) * width * 3 + x] = row[size_t(y) * step + x] / 255.0f;
            gst_video_frame_unmap(&frame);
            sample.reset();
            out.out_w = width;
            out.out_h = height;
            out.pad_x = out.pad_y = 0;
            out.scale = 1.0;
            return;
        }
        const double scale = std::min(double(kModelWidth) / view_w, double(model_height) / height);
        const int out_w = std::max(1, int(std::lround(view_w * scale)));
        const int out_h = std::max(1, int(std::lround(height * scale)));
        // RGB storage stride is pixels, not bytes. Reuse a fixed-size backing
        // allocation across frames, including when the source caps change.
        const int rgb_stride = (out_w + 15) & ~15;
        rgb_.resize(static_cast<size_t>(rgb_stride) * out_h * 3);
        const bool explicit_color = gst_structure_has_field(structure, "colorimetry");
        rga_buffer_t src{};
        yolo::DirectSource direct{};
        int source_x = 0, source_y = 0;
        if (yolo::direct_source(buffer, info, direct, reason)) {
            // Both operands use the non-handle API: the sample owns the source FD
            // and the RGB vector owns the destination until synchronous completion.
            src = wrapbuffer_fd_t(direct.fd, direct.stride, direct.rows, direct.stride, direct.rows,
                                  RK_FORMAT_YCbCr_420_SP);
            source_x = direct.x;
            source_y = direct.y;
            ++direct_count;
        } else {
            if (!packed_count)
                std::cerr << "rkrobot-yolo: explicit NV12 row-pack path: " << reason << std::endl;
            const int stride = yolo::pack_nv12(buffer, info, packed_);
            sample.reset(); // packed_ now owns every byte consumed by RGA.
            src = wrapbuffer_virtualaddr_t(packed_.data(), width, height, stride, height,
                                           RK_FORMAT_YCbCr_420_SP);
            ++packed_count;
        }
        // Preserve the old RGA default (BT.601 limited) when caps omit colorimetry.
        // Explicit caps are honored; unsupported CSC is a failure, never a guess.
        rga_buffer_t dst = wrapbuffer_virtualaddr_t(rgb_.data(), out_w, out_h, rgb_stride, out_h,
                                                    RK_FORMAT_RGB_888);
        IM_COLOR_SPACE_MODE color = IM_YUV_BT601_LIMIT_RANGE;
        if (explicit_color) {
            const auto &c = info.colorimetry;
            if (c.matrix == GST_VIDEO_COLOR_MATRIX_BT601 && c.range == GST_VIDEO_COLOR_RANGE_16_235)
                color = IM_YUV_BT601_LIMIT_RANGE;
            else if (c.matrix == GST_VIDEO_COLOR_MATRIX_BT601 &&
                     c.range == GST_VIDEO_COLOR_RANGE_0_255)
                color = IM_YUV_BT601_FULL_RANGE;
            else if (c.matrix == GST_VIDEO_COLOR_MATRIX_BT709 &&
                     c.range == GST_VIDEO_COLOR_RANGE_16_235)
                color = IM_YUV_BT709_LIMIT_RANGE;
            else if (c.matrix == GST_VIDEO_COLOR_MATRIX_BT709 &&
                     c.range == GST_VIDEO_COLOR_RANGE_0_255)
                color = IM_YUV_BT709_FULL_RANGE;
            else
                die("unsupported explicit NV12 colorimetry");
        }
        imsetColorSpace(&src, color);
        imsetColorSpace(&dst, IM_RGB_FULL);
        im_rect crop{source_x + ((views == 2 && view_ == "right") ? view_w : 0), source_y, view_w,
                     height};
        im_rect destination{0, 0, out_w, out_h};
        // improcess explicitly specifies both rectangles: imcrop alone does
        // not establish crop+resize geometry when dst has different size.
        check_rga(imcheck(src, dst, crop, destination), "crop/resize admission");
        check_rga(improcess(src, dst, {}, crop, destination, {}, -1, nullptr, nullptr, IM_SYNC),
                  "NV12 crop/resize to RGB888");
        // The synchronous RGA call is finished. Release the sample before
        // float conversion and RKNN. No buffer reference, FD, or borrowed metadata escapes this
        // method.
        const int pad_x = (kModelWidth - out_w) / 2, pad_y = (model_height - out_h) / 2;
        sample.reset(); // Native pool credit is returned immediately after RGA.
        if (out_w != out.out_w || out_h != out.out_h)
            out.tensor.clear();
        yolo::letterbox_rgb(rgb_.data(), rgb_.size(), out_w, out_h, rgb_stride, kModelWidth,
                            model_height, out.tensor);
        out.out_w = out_w;
        out.out_h = out_h;
        out.pad_x = pad_x;
        out.pad_y = pad_y;
        out.scale = scale;
    }

  private:
    std::string view_;
    std::vector<uint8_t> rgb_, packed_;
};

class App
{
  public:
    App(Config cfg, std::vector<char> model)
        : cfg_(std::move(cfg)), rga_(cfg_.view), engine_(cfg_, std::move(model))
    {
    }
    void image(const std::string &path)
    {
        std::ifstream file(path, std::ios::binary);
        std::string magic;
        int w, h, maximum;
        if (!(file >> magic >> w >> h >> maximum) || magic != "P6" || maximum != 255 ||
            w != kModelWidth || h != engine_.model_height() || file.get() != '\n')
            die("expected model-sized binary RGB PPM (P6, maxval 255, LF)");
        std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
        if (!file.read(reinterpret_cast<char *>(rgb.data()), rgb.size()))
            die("truncated RGB image");
        Prepared sample;
        sample.frame = {w, h, 1, 0, 0, "image", "offline", "manual", "unknown", "", now_seconds()};
        yolo::letterbox_rgb(rgb.data(), rgb.size(), w, h, w, w, h, sample.tensor);
        auto detections = detect(sample);
        print_detections(sample, detections, (now_seconds() - sample.frame.received) * 1000);
    }
    ~App()
    {
        if (pipeline_)
            gst_element_set_state(pipeline_, GST_STATE_NULL);
        if (sink_)
            gst_object_unref(sink_);
        if (bus_)
            gst_object_unref(bus_);
        if (pipeline_)
            gst_object_unref(pipeline_);
    }
    int run()
    {
        rga_.metadata.initialize();
        gst_video_meta_get_info();
        pipeline_ = gst_pipeline_new("rkrobot-yolo");
        GError *error = nullptr;
        // Append the owned sink so a user fragment may end in caps.
        const auto description = cfg_.pipeline + " ! appsink name=detector";
        auto *bin = gst_parse_bin_from_description_full(description.c_str(), FALSE, nullptr,
                                                        GST_PARSE_FLAG_FATAL_ERRORS, &error);
        if (!bin || error) {
            if (bin)
                gst_object_unref(bin);
            const std::string message = error ? error->message : "invalid input pipeline";
            g_clear_error(&error);
            die(message);
        }
        gst_bin_add(GST_BIN(pipeline_), bin);
        sink_ = gst_bin_get_by_name(GST_BIN(bin), "detector");
        if (!sink_ || !GST_IS_APP_SINK(sink_))
            die("expected detector appsink");
        auto *formats = gst_caps_from_string("video/x-raw(ANY),format=(string){NV12,RGB}");
        gst_app_sink_set_caps(GST_APP_SINK(sink_), formats);
        gst_caps_unref(formats);
        g_object_set(sink_, "max-buffers", guint(1), "drop", TRUE, "sync", FALSE,
                     "enable-last-sample", FALSE, "wait-on-eos", FALSE, nullptr);
        GstPad *pad = gst_element_get_static_pad(sink_, "sink");
        gst_pad_add_probe(pad, GST_PAD_PROBE_TYPE_BUFFER, &App::select_frame, this, nullptr);
        gst_object_unref(pad);
        bus_ = gst_element_get_bus(pipeline_);
        if (gst_element_set_state(pipeline_, GST_STATE_PLAYING) == GST_STATE_CHANGE_FAILURE)
            die("cannot start video input");
        Prepared prepared;
        double last_input = now_seconds(), last_stats = last_input;
        uint64_t last_processed = 0;
        while (!interrupted) {
            SamplePtr sample(gst_app_sink_try_pull_sample(GST_APP_SINK(sink_), 100 * GST_MSECOND),
                             gst_sample_unref);
            if (!sample) {
                if (end_of_stream())
                    break;
                if (now_seconds() - last_input > 30)
                    die("video input stalled for 30 seconds");
                continue;
            }
            last_input = now_seconds();
            const auto input_count = GPOINTER_TO_SIZE(gst_mini_object_get_qdata(
                GST_MINI_OBJECT(gst_sample_get_buffer(sample.get())), index_key()));
            if (!input_count)
                die("missing input frame index");
            rga_.process(sample, prepared, engine_.model_height(), input_count - 1);
            prepared.prep_ms = (now_seconds() - last_input) * 1000.0;
            const auto detections = detect(prepared);
            const double age_ms = (now_seconds() - prepared.frame.received) * 1000.0;
            latencies_.push_back(age_ms);
            if (latencies_.size() > 256)
                latencies_.pop_front();
            ++processed_;
            print_detections(prepared, detections, age_ms);
            const double now = now_seconds();
            if (now - last_stats >= 2) {
                auto sorted = std::vector<double>(latencies_.begin(), latencies_.end());
                std::sort(sorted.begin(), sorted.end());
                const uint64_t selected = (input_count - 1) / cfg_.frame_stride + 1;
                std::cerr << "stats fps=" << (processed_ - last_processed) / (now - last_stats)
                          << " src=" << input_count << " done=" << processed_
                          << " stride_dropped=" << input_count - selected
                          << " sink_dropped=" << selected - processed_
                          << " p95_processing_ms="
                          << sorted[static_cast<size_t>(sorted.size() * 0.95)]
                          << " prep_ms=" << prepared.prep_ms << " infer_ms=" << infer_ms_
                          << " direct=" << rga_.direct_count << " packed=" << rga_.packed_count
                          << std::endl;
                last_stats = now;
                last_processed = processed_;
            }
        }
        return 0;
    }

  private:
    static GQuark index_key()
    {
        static const auto key = g_quark_from_static_string("rkrobot-yolo-input-index");
        return key;
    }
    static GstPadProbeReturn select_frame(GstPad *, GstPadProbeInfo *info, gpointer data)
    {
        auto *self = static_cast<App *>(data);
        const auto index = self->source_index_++;
        if (index % self->cfg_.frame_stride)
            return GST_PAD_PROBE_DROP;
        // One-based so NULL means untagged. Preserve source offsets and PTS.
        gst_mini_object_set_qdata(GST_MINI_OBJECT(GST_PAD_PROBE_INFO_BUFFER(info)), index_key(),
                                  GSIZE_TO_POINTER(index + 1), nullptr);
        return GST_PAD_PROBE_OK;
    }
    bool end_of_stream()
    {
        GstMessage *message = gst_bus_pop_filtered(bus_, GST_MESSAGE_ERROR);
        if (!message)
            return gst_app_sink_is_eos(GST_APP_SINK(sink_));
        GError *error = nullptr;
        gchar *debug = nullptr;
        gst_message_parse_error(message, &error, &debug);
        const std::string text = error ? error->message : "GStreamer error";
        g_clear_error(&error);
        g_free(debug);
        gst_message_unref(message);
        die(text);
    }

    std::vector<Detection> detect(const Prepared &p)
    {
        const double start = now_seconds();
        return engine_.infer(p.tensor, [&](const __fp16 *output, uint32_t count) {
            infer_ms_ = (now_seconds() - start) * 1000.0;
            return postprocess(output, count, p);
        });
    }

    std::vector<Detection> postprocess(const __fp16 *output, uint32_t count, const Prepared &p)
    {
        const int classes = static_cast<int>(cfg_.labels.size());
        std::vector<Detection> detections;
        const int predictions = static_cast<int>(count / (4 + classes));
        struct Candidate {
            float score;
            int cls;
            float x1, y1, x2, y2;
        };
        std::vector<Candidate> candidates;
        for (int a = 0; a < predictions; ++a) {
            int cls = 0;
            float best = output[4 * predictions + a];
            for (int c = 1; c < classes; ++c) {
                const float score = output[(4 + c) * predictions + a];
                if (score > best) {
                    best = score;
                    cls = c;
                }
            }
            if (!std::isfinite(best) || best < cfg_.conf)
                continue;
            const float cx = output[0 * predictions + a];
            const float cy = output[1 * predictions + a];
            const float w = output[2 * predictions + a];
            const float h = output[3 * predictions + a];
            if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(w) || !std::isfinite(h))
                continue;
            Candidate c{best, cls, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2};
            candidates.push_back(c);
        }
        std::sort(candidates.begin(), candidates.end(),
                  [](const Candidate &a, const Candidate &b) { return a.score > b.score; });
        std::vector<Candidate> kept;
        for (const auto &c : candidates) {
            bool suppress = false;
            for (const auto &k : kept) {
                if (k.cls != c.cls)
                    continue;
                const float xx1 = std::max(c.x1, k.x1);
                const float yy1 = std::max(c.y1, k.y1);
                const float xx2 = std::min(c.x2, k.x2);
                const float yy2 = std::min(c.y2, k.y2);
                const float inter = std::max(0.0f, xx2 - xx1) * std::max(0.0f, yy2 - yy1);
                const float area_c = std::max(0.0f, c.x2 - c.x1) * std::max(0.0f, c.y2 - c.y1);
                const float area_k = std::max(0.0f, k.x2 - k.x1) * std::max(0.0f, k.y2 - k.y1);
                if (inter / std::max(1e-9f, area_c + area_k - inter) > cfg_.iou) {
                    suppress = true;
                    break;
                }
            }
            if (!suppress)
                kept.push_back(c);
        }
        const float view_w = static_cast<float>(p.frame.width / std::max(1, p.frame.views));
        const float view_h = static_cast<float>(p.frame.height);
        for (const auto &c : kept) {
            Detection d{};
            d.cls = c.cls;
            d.score = c.score;
            d.x1 = std::clamp((c.x1 - p.pad_x) / static_cast<float>(p.scale), 0.0f, view_w);
            d.y1 = std::clamp((c.y1 - p.pad_y) / static_cast<float>(p.scale), 0.0f, view_h);
            d.x2 = std::clamp((c.x2 - p.pad_x) / static_cast<float>(p.scale), 0.0f, view_w);
            d.y2 = std::clamp((c.y2 - p.pad_y) / static_cast<float>(p.scale), 0.0f, view_h);
            if (d.x2 > d.x1 && d.y2 > d.y1)
                detections.push_back(d);
        }
        std::sort(detections.begin(), detections.end(),
                  [](const Detection &a, const Detection &b) { return a.score > b.score; });
        if (detections.size() > 100)
            detections.resize(100);
        return detections;
    }

    void print_detections(const Prepared &p, const std::vector<Detection> &detections,
                          double age_ms)
    {
        std::ostringstream out;
        out << "{\"seq\":" << yolo::json_u64(p.frame.seq)
            << ",\"timestamp_origin\":" << json_string(p.frame.timestamp_origin);
        if (p.frame.pts != GST_CLOCK_TIME_NONE)
            out << ",\"pts_ns\":" << yolo::json_u64(p.frame.pts);
        if (p.frame.offset != GST_BUFFER_OFFSET_NONE)
            out << ",\"offset\":" << yolo::json_u64(p.frame.offset);
        if (!p.frame.stream_epoch.empty())
            out << ",\"stream_id\":" << json_string(p.frame.stream_id)
                << ",\"stream_epoch\":" << json_string(p.frame.stream_epoch)
                << ",\"frame_id\":" << yolo::json_u64(p.frame.seq)
                << ",\"config_revision\":" << json_string(p.frame.config_revision);
        if (p.frame.timestamp_origin != "unknown")
            out << ",\"clock_id\":" << json_string(p.frame.clock_id)
                << ",\"timestamp_ns\":" << yolo::json_u64(p.frame.timestamp_ns);
        if (!p.sensor.imu.empty()) {
            out << std::setprecision(17)
                << ",\"sensor\":{\"exposure_start_us\":" << p.sensor.exposure_start_us
                << ",\"exposure_end_us\":" << p.sensor.exposure_end_us
                << ",\"acceleration_scale\":" << p.sensor.acceleration_scale
                << ",\"angular_velocity_scale\":" << p.sensor.angular_velocity_scale
                << ",\"scale_units\":" << p.sensor.scale_units << ",\"imu\":[";
            for (size_t i = 0; i < p.sensor.imu.size(); ++i) {
                if (i)
                    out << ',';
                const auto &sample = p.sensor.imu[i];
                out << '[' << sample.device_time_us;
                for (auto value : sample.acceleration_raw)
                    out << ',' << value;
                for (auto value : sample.angular_velocity_raw)
                    out << ',' << value;
                out << ']';
            }
            out << "]}";
        }
        out << std::setprecision(17) << ",\"received_monotonic_s\":" << p.frame.received
            << std::setprecision(8) << ",\"processing_ms\":" << age_ms << ",\"detections\":[";
        for (size_t i = 0; i < detections.size(); ++i) {
            const auto &d = detections[i];
            if (i)
                out << ",";
            out << "{\"class\":" << json_string(cfg_.labels.at(d.cls)) << ",\"score\":" << d.score
                << ",\"xyxy\":[" << d.x1 << "," << d.y1 << "," << d.x2 << "," << d.y2 << "]}";
        }
        out << "]}";
        std::cout << out.str() << std::endl;
    }

    Config cfg_;
    RgaPreprocessor rga_;
    RknnEngine engine_;
    GstElement *pipeline_ = nullptr, *sink_ = nullptr;
    GstBus *bus_ = nullptr;
    uint64_t source_index_ = 0; // Streaming pad only.
    uint64_t processed_ = 0;
    double infer_ms_ = 0;
    std::deque<double> latencies_;
};

} // namespace

static int cli_number(const std::string &value)
{
    if (value.size() != 1 || value[0] < '0' || value[0] > '9')
        die("expected a single digit for frame stride or core");
    return value[0] - '0';
}

int main(int argc, char **argv)
{
    try {
        std::string config_path = "/etc/rkrobot-yolo/config.yaml";
        for (int i = 1; i < argc; ++i) {
            if (std::string(argv[i]) == "--config") {
                if (++i >= argc)
                    die("--config requires a path");
                config_path = argv[i];
            }
        }
        const auto platform = model_platform();
        if (platform.empty())
            die("unsupported or missing device tree platform");
        const int cores = platform == "rk3576" ? 2 : 3;
        Config cfg = load_config(config_path, cores);
        bool print_only = false, check = false, explicit_pipeline = false;
        std::string image;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--check") {
                check = true;
                continue;
            }
            if (arg == "--print-config") {
                print_only = true;
                continue;
            }
            if (i + 1 >= argc)
                die("missing value for " + arg);
            const std::string value = argv[++i];
            if (arg == "--config")
                continue;
            if (arg == "--frame-stride")
                cfg.frame_stride = cli_number(value);
            else if (arg == "--view")
                cfg.view = value;
            else if (arg == "--core")
                cfg.core = cli_number(value);
            else if (arg == "--model-dir")
                cfg.model = value;
            else if (arg == "--image")
                image = value;
            else if (arg == "--pipeline") {
                if (value.empty())
                    die("empty input pipeline");
                cfg.pipeline = value;
                explicit_pipeline = true;
            } else
                die("unknown argument: " + arg);
        }
        if ((cfg.frame_stride != 1 && cfg.frame_stride != 2) ||
            (cfg.view != "main" && cfg.view != "left" && cfg.view != "right") || cfg.core < 0 ||
            cfg.core >= cores)
            die("invalid CLI frame stride, view, or core");
        if (print_only + check + !image.empty() + explicit_pipeline > 1)
            die("choose one mode");
        if (print_only) {
            print_config(cfg);
            return 0;
        }
        if (!check && image.empty() && cfg.pipeline.empty())
            die("provide input.pipeline, --pipeline or --image");
        std::signal(SIGINT, signal_handler);
        std::signal(SIGTERM, signal_handler);
        auto model = load_model(cfg, platform);
        if (check) {
            std::cout << "Verified model.rknn, classes=" << cfg.labels.size() << std::endl;
            return 0;
        }
        if (image.empty())
            gst_init(nullptr, nullptr);
        App app(std::move(cfg), std::move(model));
        if (!image.empty()) {
            app.image(image);
            return 0;
        }
        return app.run();
    } catch (const std::exception &error) {
        std::cerr << "rkrobot-yolo: " << error.what() << std::endl;
        return 1;
    }
}
