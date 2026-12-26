#pragma once
#include <ATen/ATen.h>
#if defined(BEAM_BENCHMARK_CATEGORICAL_INPUT)
#include <cstdlib>
#include <iostream>
#include <string>
#endif

namespace beam::stream1_libtorch {

// The caller supplies validated [row, position] int64 labels. Every
// (row, position) has its own class vector and exactly one destination.
// No reduction, casts of scores or reordering of the linear layer.
inline at::Tensor categorical_input(const at::Tensor& labels, std::int64_t classes,
                                    at::ScalarType dtype) {
    TORCH_CHECK(labels.dim() == 2 && classes > 0, "invalid categorical input shape");
#if defined(BEAM_BENCHMARK_CATEGORICAL_INPUT)
    // Only present in the dedicated, same-executable comparison build.
    static const bool control = [] {
        const auto* raw = std::getenv("BEAM_BENCHMARK_LONG_INPUT");
        const bool long_input = raw && std::string(raw) == "1";
        std::cout << "MLP_CATEGORICAL_CONTROL=" << int(long_input) << std::endl;
        return long_input;
    }();
    if (control) return at::one_hot(labels, classes).flatten(1).to(dtype);
#endif
    auto matrix = at::zeros({labels.size(0), labels.size(1), classes},
                            labels.options().dtype(dtype));
    matrix.scatter_(2, labels.unsqueeze(2), 1);
    return matrix.flatten(1);
}

}  // namespace beam::stream1_libtorch
