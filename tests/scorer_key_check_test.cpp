#include "scorer_key_check.hpp"
#include <cassert>
#include <limits>

int main() {
    using beam::calibration::check_quantization;
    constexpr auto scale = 1024.f;
    constexpr auto upper = 300.f;
    const float logits[]{-1.f, 0.f, .5f/scale, 1.5f/scale, 2.5f/scale, 3.5f/scale, 301.f};
    std::int32_t keys[]{0, 0, 0, 2, 2, 4, 307200};
    check_quantization(logits, keys, 7, upper, scale);
    auto rejects = [&](float score, std::int32_t key) {
        try {
            check_quantization(&score, &key, 1, upper, scale);
        } catch (const std::runtime_error&) { return true; }
        return false;
    };
    assert(rejects(1.f/scale, 2));
    assert(rejects(std::numeric_limits<float>::quiet_NaN(), 0));
    assert(rejects(std::numeric_limits<float>::infinity(), 307200));
}
