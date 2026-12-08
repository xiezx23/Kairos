#include "dequant_marlin_i4_to_i8.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int kNTile = 128;
constexpr int kKTile = 128;
constexpr int kThreads = 256;
constexpr int kSharedStride = 136;
constexpr uint32_t kHalfMagic = 0x64006400u;

// _scale_perm_single[32] used by pack_int_marlin(). The layout has a closed
// form, which avoids a divergent constant-memory lookup for every thread.
__device__ __forceinline__ int single_scale_perm(int c) {
    return ((c >> 1) & 3) * 8 + ((c >> 4) & 1) * 4 +
           ((c >> 3) & 1) * 2 + (c & 1);
}

template <bool PackedScale>
__device__ __forceinline__ __half load_scale(
    const __half* __restrict__ scale,
    int n,
    int group,
    int num_groups,
    int N) {
    int index;
    if constexpr (PackedScale) {
        const int packed_index = group * N + n;
        index = (packed_index >> 5) * 32 +
                single_scale_perm(packed_index & 31);
    } else {
        index = n * num_groups + group;
    }
    return __ldg(scale + index);
}

template <bool StandardMarlin>
__device__ __forceinline__ uint32_t quantize_i8x4(
    uint32_t packed_q,
    __half2 scale2) {
    // Reconstruct two half2 values from four uint4 values stored in bytes.
    uint32_t h02_bits = (packed_q & 0x000f000fu) | kHalfMagic;
    uint32_t h13_bits = ((packed_q >> 8) & 0x000f000fu) | kHalfMagic;
    uint32_t magic_bits = kHalfMagic;
    const __half2 magic = *reinterpret_cast<const __half2*>(&magic_bits);
    __half2 q02 = __hsub2(*reinterpret_cast<const __half2*>(&h02_bits), magic);
    __half2 q13 = __hsub2(*reinterpret_cast<const __half2*>(&h13_bits),
                          magic);
    if constexpr (StandardMarlin) {
        const __half2 eight2 = __half2half2(__float2half_rn(8.0f));
        q02 = __hsub2(q02, eight2);
        q13 = __hsub2(q13, eight2);
    }
    q02 = __hmul2(q02, scale2);
    q13 = __hmul2(q13, scale2);

    int v0 = __half2int_rz(__low2half(q02));
    int v2 = __half2int_rz(__high2half(q02));
    int v1 = __half2int_rz(__low2half(q13));
    int v3 = __half2int_rz(__high2half(q13));
    return (static_cast<uint32_t>(v0) & 0xffu) |
           ((static_cast<uint32_t>(v1) & 0xffu) << 8) |
           ((static_cast<uint32_t>(v2) & 0xffu) << 16) |
           ((static_cast<uint32_t>(v3) & 0xffu) << 24);
}

template <bool StandardMarlin, bool PackedScale>
__global__ __launch_bounds__(kThreads, 4) void dequant_marlin_i4_to_i8_kernel(
    int8_t* __restrict__ output,
    const uint32_t* __restrict__ packed_weight,
    const __half* __restrict__ scale,
    int N,
    int K,
    int num_groups,
    int group_size) {
    __shared__ uint8_t tile[kNTile * kSharedStride];

    const int tid = threadIdx.x;
    const int n_block = blockIdx.x * kNTile;
    const int k_block = blockIdx.y * kKTile;
    const int packed_row_stride = N * 2;
    const int packed_col = blockIdx.x * (kNTile * 2) + tid;

    const int chunk = tid >> 7;
    const int word_in_chunk = tid & 127;
    const int j = word_in_chunk & 3;
    const int scale_row = word_in_chunk >> 2;
    const int rr = scale_row & 3;
    const int col = scale_row >> 2;
    const int n_lo = chunk * 64 + j * 16 + col;
    const int n_hi = n_lo + 8;

#pragma unroll
    for (int kt = 0; kt < kKTile / 16; ++kt) {
        const int packed_row = blockIdx.y * (kKTile / 16) + kt;
        const uint32_t word =
            __ldg(packed_weight + packed_row * packed_row_stride + packed_col);

        const int k_lo = kt * 16 + rr * 2;
        const int k_hi = k_lo + 8;

        // Nibbles 0/4, 1/5, 2/6, 3/7 form four adjacent K pairs.
        const uint16_t p0 = static_cast<uint16_t>((word & 0xfu) |
                                                  (((word >> 16) & 0xfu) << 8));
        const uint16_t p1 = static_cast<uint16_t>(((word >> 4) & 0xfu) |
                                                  (((word >> 20) & 0xfu) << 8));
        const uint16_t p2 = static_cast<uint16_t>(((word >> 8) & 0xfu) |
                                                  (((word >> 24) & 0xfu) << 8));
        const uint16_t p3 = static_cast<uint16_t>(((word >> 12) & 0xfu) |
                                                  (((word >> 28) & 0xfu) << 8));

        *reinterpret_cast<uint16_t*>(tile + n_lo * kSharedStride + k_lo) = p0;
        *reinterpret_cast<uint16_t*>(tile + n_lo * kSharedStride + k_hi) = p1;
        *reinterpret_cast<uint16_t*>(tile + n_hi * kSharedStride + k_lo) = p2;
        *reinterpret_cast<uint16_t*>(tile + n_hi * kSharedStride + k_hi) = p3;
    }
    __syncthreads();

    // 128 rows * 8 x 16-byte vectors, four vectors per thread.
#pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        const int vector_idx = tid + iter * kThreads;
        const int local_n = vector_idx >> 3;
        const int vector_k = (vector_idx & 7) * 16;
        const int global_n = n_block + local_n;
        const int global_k = k_block + vector_k;
        const int group =
            group_size == kKTile ? (k_block / kKTile) : (global_k / group_size);
        const __half s =
            load_scale<PackedScale>(scale, global_n, group, num_groups, N);
        const __half2 scale2 = __half2half2(s);

        const uint8_t* q = tile + local_n * kSharedStride + vector_k;
        const uint32_t q0 = *reinterpret_cast<const uint32_t*>(q + 0);
        const uint32_t q1 = *reinterpret_cast<const uint32_t*>(q + 4);
        const uint32_t q2 = *reinterpret_cast<const uint32_t*>(q + 8);
        const uint32_t q3 = *reinterpret_cast<const uint32_t*>(q + 12);
        const uint4 result = make_uint4(
            quantize_i8x4<StandardMarlin>(q0, scale2),
            quantize_i8x4<StandardMarlin>(q1, scale2),
            quantize_i8x4<StandardMarlin>(q2, scale2),
            quantize_i8x4<StandardMarlin>(q3, scale2));

        *reinterpret_cast<uint4*>(output + global_n * K + global_k) = result;
    }
}

bool is_packed_scale(
    const torch::Tensor& scale,
    int64_t N,
    int64_t num_groups) {
    return scale.dim() == 2 && scale.size(0) == num_groups &&
           scale.size(1) == N;
}

template <bool StandardMarlin, bool PackedScale>
void launch_kernel(
    int8_t* output,
    const uint32_t* packed_weight,
    const __half* scale,
    int N,
    int K,
    int num_groups,
    int group_size,
    cudaStream_t stream) {
    const dim3 grid(N / kNTile, K / kKTile);
    dequant_marlin_i4_to_i8_kernel<StandardMarlin, PackedScale>
        <<<grid, kThreads, 0, stream>>>(
            output, packed_weight, scale, N, K, num_groups, group_size);
}

void check_and_launch(
    torch::Tensor& output,
    const torch::Tensor& packed_weight,
    const torch::Tensor& scale,
    int64_t group_size,
    bool standard_marlin) {
    TORCH_CHECK(packed_weight.is_cuda(), "packed_weight must be a CUDA tensor");
    TORCH_CHECK(scale.is_cuda(), "scale must be a CUDA tensor");
    TORCH_CHECK(output.is_cuda(), "output must be a CUDA tensor");
    TORCH_CHECK(packed_weight.scalar_type() == torch::kInt32,
                "packed_weight must be int32");
    TORCH_CHECK(scale.scalar_type() == torch::kHalf, "scale must be float16");
    TORCH_CHECK(output.scalar_type() == torch::kInt8, "output must be int8");
    TORCH_CHECK(packed_weight.is_contiguous(), "packed_weight must be contiguous");
    TORCH_CHECK(scale.is_contiguous(), "scale must be contiguous");
    TORCH_CHECK(output.is_contiguous(), "output must be contiguous");
    TORCH_CHECK(packed_weight.device() == scale.device() &&
                    packed_weight.device() == output.device(),
                "all tensors must be on the same CUDA device");
    TORCH_CHECK(packed_weight.dim() == 2,
                "packed_weight must have shape [K / 16, N * 2]");
    TORCH_CHECK(output.dim() == 2, "output must have shape [N, K]");

    const int64_t N = output.size(0);
    const int64_t K = output.size(1);
    TORCH_CHECK(N % kNTile == 0, "N must be divisible by 128");
    TORCH_CHECK(K % kKTile == 0, "K must be divisible by 128");
    TORCH_CHECK(packed_weight.size(0) == K / 16 &&
                    packed_weight.size(1) == N * 2,
                "packed_weight shape does not match output shape");

    if (group_size <= 0) {
        TORCH_CHECK(scale.numel() % N == 0,
                    "cannot infer group_size from scale");
        const int64_t groups_per_row = scale.numel() / N;
        TORCH_CHECK(groups_per_row > 0 && K % groups_per_row == 0,
                    "cannot infer group_size from scale");
        group_size = K / groups_per_row;
    }
    TORCH_CHECK(group_size > 0 && K % group_size == 0,
                "group_size must divide K");
    TORCH_CHECK(group_size % 16 == 0,
                "group_size must be a multiple of 16");
    TORCH_CHECK(scale.numel() == N * (K / group_size),
                "scale.numel() must equal N * K / group_size");

    const int64_t num_groups = K / group_size;
    const bool packed_scale = is_packed_scale(scale, N, num_groups);
    const c10::cuda::CUDAGuard device_guard(packed_weight.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    auto* output_ptr = output.data_ptr<int8_t>();
    const auto* packed_ptr =
        reinterpret_cast<const uint32_t*>(packed_weight.data_ptr<int32_t>());
    const auto* scale_ptr =
        reinterpret_cast<const __half*>(scale.data_ptr<at::Half>());

    if (standard_marlin) {
        if (packed_scale) {
            launch_kernel<true, true>(
                output_ptr, packed_ptr, scale_ptr, N, K, num_groups,
                group_size, stream);
        } else {
            launch_kernel<true, false>(
                output_ptr, packed_ptr, scale_ptr, N, K, num_groups,
                group_size, stream);
        }
    } else if (packed_scale) {
        launch_kernel<false, true>(
            output_ptr, packed_ptr, scale_ptr, N, K, num_groups,
            group_size, stream);
    } else {
        launch_kernel<false, false>(
            output_ptr, packed_ptr, scale_ptr, N, K, num_groups,
            group_size, stream);
    }
}

}  // namespace

torch::Tensor dequant_marlin_int4_to_int8(
    const torch::Tensor& packed_weight,
    const torch::Tensor& scale,
    int64_t group_size,
    bool standard_marlin) {
    TORCH_CHECK(packed_weight.dim() == 2,
                "packed_weight must have shape [K / 16, N * 2]");
    const int64_t N = packed_weight.size(1) / 2;
    const int64_t K = packed_weight.size(0) * 16;
    auto output = torch::empty(
        {N, K},
        torch::TensorOptions()
            .dtype(torch::kInt8)
            .device(packed_weight.device()));
    dequant_marlin_int4_to_int8_out(
        output, packed_weight, scale, group_size, standard_marlin);
    return output;
}

void dequant_marlin_int4_to_int8_out(
    torch::Tensor& output,
    const torch::Tensor& packed_weight,
    const torch::Tensor& scale,
    int64_t group_size,
    bool standard_marlin) {
    check_and_launch(
        output, packed_weight, scale, group_size, standard_marlin);
}
