#pragma once

#include "common.cuh"

// The stream owns the handle. Limit the precision change to one submission
// and restore before the caller checks the returned cuBLAS status.
template<class Submit>
static inline cublasStatus_t ggml_cuda_blas_submit(cublasHandle_t handle, bool full_precision, Submit submit) {
#if defined(GGML_USE_HIP)
    GGML_UNUSED_VARS(handle, full_precision);
    return submit();
#else
    if (!full_precision) {
        return submit();
    }

#if defined(GGML_USE_MUSA)
    // The MUSA handle uses tensor-op math outside the triangular solve.
    const auto prior = CUBLAS_TF32_TENSOR_OP_MATH;
#else
    cublasMath_t prior;
    CUBLAS_CHECK(cublasGetMathMode(handle, &prior));
    if (prior == CUBLAS_DEFAULT_MATH) {
        return submit();
    }
#endif

    struct restore_math {
        cublasHandle_t handle;
        decltype(prior) mode;
        ~restore_math() { CUBLAS_CHECK(cublasSetMathMode(handle, mode)); }
    };

    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));
    const restore_math restore{handle, prior};
    return submit();
#endif
}
