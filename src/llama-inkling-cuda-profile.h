#pragma once

#include "ggml-backend.h"

// The CUDA backend owns the device capability check. Other backends have no entry.
inline bool llama_inkling_ada_device(ggml_backend_dev_t device) {
    if (!device) {
        return false;
    }
    using probe = bool (*)(ggml_backend_dev_t);
    const auto supports = reinterpret_cast<probe>(ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(device), "ggml_backend_cuda_inkling_ada_device_v1"));
    return supports && supports(device);
}
