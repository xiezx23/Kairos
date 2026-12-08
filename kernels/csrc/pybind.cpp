#include <pybind11/pybind11.h>
#include <torch/extension.h>

// QUANTIZATION WORKSPACE
#include "kairos_kernel/quant/quant_f16_to_i8.h"
// DEQUANTIZATION WORKSPACE
#include "kairos_kernel/dequant/dequant_i4_to_i8.h"
#include "kairos_kernel/dequant/dequant_i4_to_f16.h"
#include "kairos_kernel/dequant/dequant_marlin_i4_to_i8.h"

#include "kairos_kernel/dequant_awq_format/dequant_i4_to_i8.h"
#include "kairos_kernel/dequant_awq_format/dequant_i4_to_f16.h"

#include "kairos_kernel/trans_layout/trans_layout_marlin_c16_to_c8.h"


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("quant_fp16_to_int8", &quant_fp16_to_int8, "Quant_fp16_to_int8 function");
    m.def("dequant_int4_to_int8", &dequant_int4_to_int8, "Dequant_int4_to_int8 function");
    m.def("dequant_marlin_int4_to_int8",
          &dequant_marlin_int4_to_int8,
          pybind11::arg("packed_weight"),
          pybind11::arg("scale"),
          pybind11::arg("group_size") = -1,
          pybind11::arg("standard_marlin") = false,
          "Dequantize MARLIN-packed uint4 weights to row-major int8");
    m.def("dequant_marlin_int4_to_int8",
          &dequant_marlin_int4_to_int8_out,
          pybind11::arg("output"),
          pybind11::arg("packed_weight"),
          pybind11::arg("scale"),
          pybind11::arg("group_size") = -1,
          pybind11::arg("standard_marlin") = false,
          "Out-variant of dequant_marlin_int4_to_int8");
    m.def("dequant_marlin_int4_to_int8_out",
          &dequant_marlin_int4_to_int8_out,
          pybind11::arg("output"),
          pybind11::arg("packed_weight"),
          pybind11::arg("scale"),
          pybind11::arg("group_size") = -1,
          pybind11::arg("standard_marlin") = false,
          "Out-variant of dequant_marlin_int4_to_int8");
    m.def("dequant_int4_to_fp16", &dequant_int4_to_fp16, "Dequant_int4_to_float16 function");
    m.def("dequant_interleaved_int4_to_fp16", &dequant_interleaved_int4_to_fp16, "dequant_interleaved_int4_to_fp16");
    m.def("dequant_interleaved_int4_to_int8", &dequant_interleaved_int4_to_int8, "dequant_interleaved_int4_to_int8");
    m.def("trans_layout_c16_to_c8_marlin", &trans_layout_c16_to_c8_marlin, "transformate layout of weight from W4A16 MARLIN format to W4A8 QQQ format");
    m.def("trans_layout_c16_to_c8_awq", &trans_layout_c16_to_c8_awq, "transformate layout of weight from W4A16 AWQ format to W4A8 Qserve format");
}
