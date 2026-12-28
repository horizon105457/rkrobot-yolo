#pragma once
#include <cstdint>
#include <string>

namespace yolo
{
// Camera API identity integers remain exact through JavaScript JSON consumers.
inline std::string json_u64(uint64_t value) { return "\"" + std::to_string(value) + "\""; }
} // namespace yolo
