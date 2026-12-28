#pragma once
#include <dlfcn.h>
#include <rkrobot/frame-meta.h>
#include <rkrobot/sensor-frame.h>
#include <stdexcept>

// Use the provider's declarations without introducing a runtime dependency.
namespace camio_v3
{
template <typename Read> class Reader
{
    const GstMetaInfo *info = nullptr;
    Read read = nullptr;

  public:
    template <typename Register> void bind(void *lib, const char *registration, const char *accessor)
    {
        auto init = reinterpret_cast<Register>(dlsym(lib, registration));
        read = reinterpret_cast<Read>(dlsym(lib, accessor));
        if (!init || !read || !(info = init()))
            throw std::runtime_error("incompatible CamIO metadata ABI 3");
    }
    template <typename T> bool operator()(GstBuffer *buffer, T &out) const
    {
        if (!info || !gst_buffer_get_meta(buffer, info->api))
            return false;
        if (!read(buffer, &out, nullptr))
            throw std::runtime_error("invalid CamIO frame metadata");
        return true;
    }
};

struct Metadata {
    Reader<decltype(&rkrobot_camera_frame_meta_read)> frame;
    Reader<decltype(&rkrobot_sensor_frame_meta_read)> sensor;
    void initialize()
    {
        // Keep the callbacks resident for the lifetime of the GstMeta registry.
        static void *lib = dlopen("librkrobot-camera-api.so.3", RTLD_NOW | RTLD_LOCAL);
        if (!lib)
            return;
        frame.bind<decltype(&rkrobot_camera_frame_meta_register)>(lib, "rkrobot_camera_frame_meta_register",
            "rkrobot_camera_frame_meta_read");
        sensor.bind<decltype(&rkrobot_sensor_frame_meta_register)>(lib, "rkrobot_sensor_frame_meta_register",
            "rkrobot_sensor_frame_meta_read");
    }
};
} // namespace camio_v3
