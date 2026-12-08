#pragma once

#include <torch/extension.h>
#include <cstdint>

// Dequantize MARLIN-packed uint4 weights into a row-major [N, K] int8 tensor.
//
// packed_weight: [K / 16, N * 2], int32. Every int32 stores 8 uint4 values.
// scale:         [N * K / group_size] or [N, K / group_size] for the raw
//                row-major layout, or [K / group_size, N] for packed_scale_2.
// group_size:    inferred from scale.numel() when <= 0.
// standard_marlin:
//                false matches the reference in test/marlin_depack_w8a8.py and
//                computes q4 * scale. true computes (q4 - 8) * scale, which is
//                the conventional signed Marlin int4 interpretation.
torch::Tensor dequant_marlin_int4_to_int8(
    const torch::Tensor& packed_weight,
    const torch::Tensor& scale,
    int64_t group_size = -1,
    bool standard_marlin = false);

void dequant_marlin_int4_to_int8_out(
    torch::Tensor& output,
    const torch::Tensor& packed_weight,
    const torch::Tensor& scale,
    int64_t group_size = -1,
    bool standard_marlin = false);
