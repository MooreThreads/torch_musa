cmake_minimum_required(VERSION 3.27)

project(op_subproject LANGUAGES CXX)

file(
  GLOB
  _CSRCS
  amp/*.cpp
  aten/ops/*.cpp
  aten/ops/attention/mudnn/*.cpp
  aten/linalg/*.cpp
  aten/utils/*.cpp
  aten/mudnn/*.cpp
  aten/nested/*.cpp
  aten/quantized/*.cpp
  aten/quantized/mudnn/*.cpp
  core/*.cpp
  profiler/*.cpp
  utils/*.cpp)

# Python bindings are kept in a separate target. Keep this list explicit so
# adding a new binding source to the glob above cannot silently put it into the
# no-Python runtime library.
set(MUSA_PYTHON_CSRCS
    ${CMAKE_CURRENT_SOURCE_DIR}/core/Module.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/core/Stream.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/core/Event.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/core/Graph.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/core/PythonComm.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/core/PythonMCCL.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/core/PythonTensor.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/core/StorageSharing.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/core/StreamUtils.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/core/musart.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/core/mttx.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/aten/utils/ContextPython.cpp)
list(REMOVE_ITEM _CSRCS ${MUSA_PYTHON_CSRCS})

list(APPEND MUSA_CSRCS ${_CSRCS} ${GENERATED_MUSA_CSRCS})
list(APPEND MUSA_CSRCS ${GENERATED_PORTING_DIR}/torch/csrc/musa/shim_common.cpp)

if(USE_MCCL)
  file(GLOB _MCCL_CSRCS distributed/*.cpp)
  # ProcessGroupMCCL and the flight recorder are part of the C++ runtime, as
  # ProcessGroupNCCL is part of libtorch_cuda. Only the pybind registrations
  # belong to the Python bindings library.
  list(REMOVE_ITEM _MCCL_CSRCS
       ${CMAKE_CURRENT_SOURCE_DIR}/distributed/Register.cpp)
  list(APPEND MUSA_CSRCS ${_MCCL_CSRCS})
  list(APPEND MUSA_PYTHON_CSRCS
       ${CMAKE_CURRENT_SOURCE_DIR}/distributed/Register.cpp)
endif()

file(GLOB_RECURSE AOTI_MUSA_SRCS inductor/aoti_runner/*.cpp
     inductor/aoti_torch/*.cpp)
list(REMOVE_ITEM AOTI_MUSA_SRCS
     ${CMAKE_CURRENT_SOURCE_DIR}/inductor/aoti_runner/pybind.cpp)
list(APPEND MUSA_CSRCS ${AOTI_MUSA_SRCS})
list(APPEND MUSA_PYTHON_CSRCS
     ${CMAKE_CURRENT_SOURCE_DIR}/inductor/aoti_runner/pybind.cpp
     ${GENERATED_PORTING_DIR}/torch/csrc/musa/Stream.cpp)

# Pass to parent
set(MUSA_CSRCS ${MUSA_CSRCS} PARENT_SCOPE)
set(MUSA_PYTHON_CSRCS ${MUSA_PYTHON_CSRCS} PARENT_SCOPE)

list(APPEND CMAKE_MODULE_PATH $ENV{MUSA_HOME}/cmake)
find_package(MUSA REQUIRED)

file(GLOB ATEN_MUSA_CSRCS aten/musa/*.cpp)

file(
  GLOB
  PORTING_CPP_CSRCS
  aten/ops/musa/*.cpp
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/Activation.cpp
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/Distributions.cpp
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/Resize.cpp
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/ScanKernels.cpp
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/Sort.cpp
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/Sorting.cpp
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/Equal.cpp
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/TensorModeKernel.cpp
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/nested/musa/NestedTensorTransformerFunctions.cpp
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/nested/musa/NestedTensorTransformerUtils.cpp
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/quantized/TensorAdvancedIndexing.cpp
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/sparse/musa/cuSPARSELtOps.cpp
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/sparse/musa/SparseMUSABlas.cpp
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/sparse/musa/SparseBlas.cpp
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/sparse/musa/SparseBlasImpl.cpp
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/sparse/musa/SparseBlasLegacy.cpp
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/sparse/musa/SparseCsrTensorMath.cpp
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/sparse/musa/SparseTensorMath.cpp
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/sparse/musa/SparseTensor.cpp
  ${GENERATED_PORTING_DIR}/aten/src/ATen/musa/CuSparseHandlePool.cpp
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/sparse/musa/SparseBlasImpl.cpp
  ${GENERATED_PORTING_DIR}/aten/src/ATen/musa/EmptyTensor.cpp
  ${GENERATED_PORTING_DIR}/aten/src/ATen/musa/MUSASparseBlas.cpp
  ${GENERATED_PORTING_DIR}/aten/src/ATen/musa/MUSASparseDescriptors.cpp
  ${GENERATED_PORTING_DIR}/torch/csrc/musa/comm.cpp
  ${GENERATED_PORTING_DIR}/torch/csrc/musa/Stream.cpp
  ${GENERATED_PORTING_DIR}/torch/csrc/musa/Distributions.cpp
  ${GENERATED_PORTING_DIR}/torch/csrc/musa/Loss.cpp)
list(REMOVE_ITEM PORTING_CPP_CSRCS
     ${GENERATED_PORTING_DIR}/torch/csrc/musa/Stream.cpp)

# cmake-lint: disable=C0301
file(
  GLOB_RECURSE
  MU_SRCS
  ${GENERATED_PORTING_DIR}/aten/src/ATen/musa/cub.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/musa/cub-RadixSortKeys.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/musa/cub-RadixSortPairs-f16-8.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/musa/cub-RadixSortPairs-int32-1.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/musa/cub-RadixSortPairs-int32-2.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/musa/cub-RadixSortPairs-int32-4.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/musa/cub-RadixSortPairs-int64-1.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/musa/cub-RadixSortPairs-int64-2.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/musa/cub-RadixSortPairs-int64-4.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/musa/cub-RadixSortPairs-scalars.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/musa/cub-RadixSortPairs-uint16-8.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/musa/cub-RadixSortPairs-uint32-8.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/musa/cub-RadixSortPairs-uint64-8.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/musa/detail/IndexUtils.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/airy_ai.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/bessel_j0.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/bessel_j1.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/bessel_y0.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/bessel_y1.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/AbsKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/LinearAlgebra.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/ActivationEluKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/ActivationSoftshrinkKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/ActivationHardsigmoidKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/ActivationHardswishKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/ActivationHardshrinkKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/ActivationHardtanhKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/ActivationLeakyReluKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/ActivationLogSigmoidKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/ActivationGeluKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/ActivationGluKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/ActivationMishKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/ActivationPreluKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/ActivationSoftplusKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/ActivationSiluKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/ActivationThresholdKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/AdaptiveMaxPooling3d.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/AdaptiveAveragePooling.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/AmpKernels.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/AveragePool3d.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/Bucketization.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/BinaryDivFloorKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/BinaryDivTrueKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/BinaryDivTruncKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/BinaryMiscBackwardOpsKernels.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/BinaryMiscOpsKernels.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/BinaryBitwiseOpsKernels.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/BinaryShiftOpsKernels.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/Col2Im.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/ComplexKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/CrossKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/CumminmaxKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/CompareEQKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/CumsumKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/CumprodKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/CopysignKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/chebyshev_polynomial_t.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/chebyshev_polynomial_v.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/chebyshev_polynomial_w.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/DistributionUniform.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/DistributionNormal.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/DistributionBernoulli.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/DistributionCauchyKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/DistributionLogNormalKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/DistributionGeometricKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/DistributionRandomKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/DilatedMaxPool3d.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/DistributionExponentialKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/Embedding.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/EmbeddingBag.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/EmbeddingBackwardKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/FlattenIndicesKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/FractionalMaxPool2d.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/FractionalMaxPool3d.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/ForeachBinaryOpList.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/ForeachBinaryOpScalar.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/ForeachBinaryOpScalarTensor.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/ForeachBinaryOpScalarList.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/ForeachPointwiseOp.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/ForeachTernaryOp.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/FusedAdagradKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/fused_adagrad_impl.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/FunctionOfAMatrixUtilsKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/group_norm_kernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/GridSampler.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/GcdLcmKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/hermite_polynomial_h.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/hermite_polynomial_he.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/Im2Col.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/int8mm.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/IGammaKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/layer_norm_kernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/laguerre_polynomial_l.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/LegacyThrustHelpers.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/legendre_polynomial_p.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/Lerp.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/LinearAlgebra.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/Loss.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/modified_bessel_i0.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/modified_bessel_i1.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/modified_bessel_k0.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/modified_bessel_k1.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/MultiMarginLoss.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/MultiLabelMarginCriterion.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/MultinomialKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/Nonzero.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/Normalization.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/NLLLoss2d.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/PointwiseOpsKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/PowKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/Randperm.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/RangeFactories.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/ReduceAMinMaxKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/ReflectionPad.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/Repeat.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/ReplicationPadding.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/RNN.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/ScatterGatherKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/SparseBinaryOpIntersectionKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/Sort.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/SortImpl.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/SortStable.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/Sorting.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/SoftMax.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/SparseMM.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/TensorTransformations.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/TriangularOps.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/UnaryFractionKernels.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/UnarySignKernels.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/UnaryGeometricSinhKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/UnaryGeometricAcoshKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/UnaryGeometricAtanhKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/UnaryGeometricCoshKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/UnfoldBackwardKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/ValidateCompressedIndicesKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/WeightNorm.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/DistanceKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/scaled_modified_bessel_k0.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/scaled_modified_bessel_k1.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/shifted_chebyshev_polynomial_t.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/shifted_chebyshev_polynomial_v.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/shifted_chebyshev_polynomial_w.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/spherical_bessel_j0.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/StepKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/RenormKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/MaxUnpooling.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/MaxMinElementwiseKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/IndexKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/Indexing.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/TensorCompare.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/RreluWithNoise.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/ZetaKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/quantized/musa/Activation.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/quantized/musa/IntReprQuant.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/quantized/musa/MakePerTensorQuantizedTensor.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/quantized/musa/FusedObsFakeQuant.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/quantized/musa/FakeQuantizeCore.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/sparse/musa/SparseMatMul.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/sparse/musa/SparseMUSATensor.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/sparse/musa/SparseCsrTensorMath.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/sparse/musa/SparseMUSATensorMath.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/sparse/musa/SparseSemiStructuredApply.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/sparse/musa/SparseSemiSturcturedApply.mu # 兼容pytorch2.9.*的typo
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/sparse/musa/SparseSemiStructuredApplyDense.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/sparse/musa/SparseSemiStructuredTile.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/sparse/musa/SoftMax.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/musa/FlattenIndicesKernel.mu
  ${GENERATED_PORTING_DIR}/aten/src/ATen/native/nested/musa/NestedTensorTransformerFunctions.mu
  aten/quantized/musa/*.mu
  aten/ops/musa/*.mu
  aten/ops/sparse/*.mu
  aten/ops/attention/mudnn/*.mu
  core/*.mu)

if(USE_MCCL)
  file(GLOB _MCCL_MU_SRCS distributed/*.mu)
  list(APPEND MU_SRCS ${_MCCL_MU_SRCS})
endif()

# symmetric memory
file(GLOB SYMM_MEM_MU_SRCS CONFIGURE_DEPENDS distributed/symm_mem/*.cpp)
file(GLOB SYMM_MEM_CPP_SRCS CONFIGURE_DEPENDS distributed/symm_mem/*.mu)
list(APPEND MU_SRCS ${SYMM_MEM_MU_SRCS})

include(${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/utils.cmake)
append_cxx_flag_if_supported("-Wno-unused-parameter" CMAKE_CXX_FLAGS)
append_cxx_flag_if_supported("-Wno-unused-variable" CMAKE_CXX_FLAGS)
append_cxx_flag_if_supported("-Wno-sign-compare" CMAKE_CXX_FLAGS)
append_cxx_flag_if_supported("-w" CMAKE_CXX_FLAGS)
append_cxx_flag_if_supported("-std=c++20" CMAKE_CXX_FLAGS)
string(APPEND MUSA_MCC_FLAGS " -U__CUDA__")
# MUSA 5.3's CCCL port picks its device backend from CCCL_USING_MUSA and the
# compiler does not predefine it. Without it thrust falls back to
# thrust/system/cuda, whose error.h hardcodes cudaSuccess.
string(APPEND MUSA_MCC_FLAGS " -DCCCL_USING_MUSA")
string(APPEND MUSA_MCC_FLAGS " -mllvm -mtgpu-enable-const-calc")
string(APPEND MUSA_MCC_FLAGS " -mllvm -mtgpu-if-convert")
string(APPEND MUSA_MCC_FLAGS " -mllvm -enable-post-misched")
# string(APPEND MUSA_MCC_FLAGS " -mllvm
# -mtgpu-enable-max-ilp-scheduling-strategy=1")
string(APPEND MUSA_MCC_FLAGS " -mllvm -mtgpu-load-store-opt")

string(APPEND MUSA_MCC_FLAGS " -mllvm -enable-ldma-index")

if(NOT ENABLE_COMPILE_FP64)
  string(APPEND MUSA_MCC_FLAGS " -mathx-disable-fp64") # disable fp64
endif()

find_package(OpenMP)
if(NOT OpenMP_FOUND)
  message(FATAL_ERROR "OpenMP is not found by the cmake in system.")
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
  # do nothing
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  # OpenMP_CXX_INCLUDE_DIRS will not be populated with GCC as the compiler. We
  # should extract the include dir from OpenMP_CXX_LIBRARIES
  list(GET OpenMP_CXX_LIBRARIES 0 openmp_library_path)
  get_filename_component(gcc_dir ${openmp_library_path} DIRECTORY)
  set(OpenMP_CXX_INCLUDE_DIRS "${gcc_dir}/include")
else()
  message(
    FATAL_ERROR "[${CMAKE_CXX_COMPILER_ID}] compiler is not supported now.")
endif()

musa_include_directories(${OpenMP_CXX_INCLUDE_DIRS})
musa_include_directories(${CMAKE_CURRENT_SOURCE_DIR}/aten/ops/musa)

musa_add_library(
  ${MUSA_KERNELS_LIB}
  SHARED
  ${MU_SRCS}
  ${PORTING_CPP_CSRCS}
  ${ATEN_MUSA_CSRCS}
  ${SYMM_MEM_CPP_SRCS})

# CCCL: select the MUSA thrust backend, and give CUB the arches this build
# offloads
set(CUB_MUSA_ARCH_LIST "")
foreach(TORCH_MUSA_ARCH ${TORCH_MUSA_ARCH_LIST})
  string(REGEX MATCH "[0-9]+" ARCH_INT ${TORCH_MUSA_ARCH})
  math(EXPR ARCH_VERSION_INT "${ARCH_INT} * 10")
  if(CUB_MUSA_ARCH_LIST)
    string(APPEND CUB_MUSA_ARCH_LIST ",")
  endif()
  string(APPEND CUB_MUSA_ARCH_LIST "${ARCH_VERSION_INT}")
endforeach()

target_compile_definitions(
  ${MUSA_KERNELS_LIB}
  PUBLIC CCCL_USING_MUSA THRUST_DEVICE_SYSTEM=THRUST_DEVICE_SYSTEM_MUSA
         CUB_MUSA_ARCH_LIST=${CUB_MUSA_ARCH_LIST})

if(TARGET MUSA::mublasLt)
  target_link_libraries(${MUSA_KERNELS_LIB} PUBLIC MUSA::mublas MUSA::mublasLt)
else()
  target_link_libraries(${MUSA_KERNELS_LIB} PUBLIC MUSA::mublas)
endif()

if(NOT MUSA_KERNELS_INSTALL_LIB_DIR)
  set(MUSA_KERNELS_INSTALL_LIB_DIR lib)
endif()

install(TARGETS ${MUSA_KERNELS_LIB} DESTINATION ${MUSA_KERNELS_INSTALL_LIB_DIR})
