#include "../tools/stream1_categorical_input.hpp"
#include <iostream>

int main() {
    // Padded state view, with invalid padding labels outside the narrow.
    const auto options = at::TensorOptions().dtype(at::kLong);
    for (std::int64_t classes : {1, 6, 151, 256}) {
        auto base = at::arange(2 * classes, options).remainder(classes)
                        .reshape({2, classes});
        auto padding = at::full({2, 3}, classes, options);
        auto labels = at::cat({base, padding}, 1).narrow(1, 0, classes);
        for (auto dtype : {at::kHalf, at::kBFloat16, at::kFloat}) {
            auto expected = at::one_hot(labels, classes).flatten(1).to(dtype);
            auto actual = beam::stream1_libtorch::categorical_input(labels, classes, dtype);
            TORCH_CHECK(actual.is_contiguous() && actual.scalar_type() == dtype &&
                        actual.sizes() == expected.sizes() && at::equal(actual, expected),
                        "categorical tensor differs from the cast reference");
        }
    }
    std::cout << "categorical_input_equal=fp16,bf16,fp32" << std::endl;
}
