#pragma once

#include "ggml-cpu.h"
#include <dispatch/dispatch.h>

// Group inputs by expert, using the same conversion and per-output vec_dot as the CPU
// MUL_MAT_ID kernel. dispatch_apply_f joins before the weight lease expires.
static bool llama_expert_simulator_dot(const ggml_tensor * weight, float * input,
                                        size_t scratch_floats, char * const * outputs, size_t rows) {
    const int64_t width = weight->ne[0];
    const auto * traits = ggml_get_type_traits_cpu(weight->type);
    if (!rows || !traits->vec_dot || weight->ne[1] < 256 || !ggml_is_quantized(weight->type)) {
        return false;
    }
    const auto * pack = ggml_get_type_traits_cpu(traits->vec_dot_type);
    const size_t packed_bytes = ggml_row_size(traits->vec_dot_type, width);
    if (!pack->from_float || size_t(width) > scratch_floats / rows ||
            packed_bytes > (scratch_floats / rows - width) * sizeof(float)) {
        return false;
    }
    // Pack each routed input once in the unused tail of the admitted workspace.
    char * packed = reinterpret_cast<char *>(input + rows * width);
    for (size_t r = 0; r < rows; ++r) {
        pack->from_float(input + r * width, packed + r * packed_bytes, width);
    }
    struct work {
        const ggml_tensor * weight;
        ggml_vec_dot_t dot;
        const char * packed;
        char * const * outputs;
        size_t rows, stride;
    } job{weight, traits->vec_dot, packed, outputs, rows, packed_bytes};
    constexpr size_t lanes = 4;
    dispatch_apply_f(lanes, nullptr, &job, [](void * opaque, size_t lane) {
        auto & job = *static_cast<work *>(opaque);
        const auto * w = job.weight;
        const size_t first = w->ne[1] * lane / lanes;
        const size_t end = w->ne[1] * (lane + 1) / lanes;
        for (size_t i = first; i < end; ++i) {
            const char * row = static_cast<const char *>(w->data) + i * w->nb[1];
            for (size_t r = 0; r < job.rows; ++r) {
                auto * output = reinterpret_cast<float *>(job.outputs[r]);
                job.dot(w->ne[0], output + i, 0, row, 0, job.packed + r * job.stride, 0, 1);
            }
        }
    });
    return true;
}
