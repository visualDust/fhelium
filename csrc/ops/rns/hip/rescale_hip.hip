#include "../../common/hip/kernel_support.hpp"
#define FHELIUM_RESCALE_DEVICE_GUARD(device) hipSetDevice(device.index())
#define FHELIUM_RESCALE_STREAM(device) c10::hip::getCurrentHIPStream(device).stream()
#define FHELIUM_RESCALE_CHECK_LAUNCH() check_hip_launch()
#include "../rescale_gpu.inl"
