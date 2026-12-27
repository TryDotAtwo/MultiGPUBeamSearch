#pragma once

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace beam {

// Only a CUDA allocation failure denotes a rejected physical setup.
struct DeviceCapacityError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

inline void cuda_check(cudaError_t status, const char* expression, const char* file, int line) {
    if (status != cudaSuccess) {
        const auto message = std::string("CUDA error: ") + expression +
            " file=" + file +
            " line=" + std::to_string(line) +
            " message=" + cudaGetErrorString(status);
        if (status == cudaErrorMemoryAllocation) throw DeviceCapacityError(message);
        throw std::runtime_error(message);
    }
}

} // namespace beam

#define BEAM_CUDA_CHECK(expr) ::beam::cuda_check((expr), #expr, __FILE__, __LINE__)
