// Exercise the actual folded projection, before its GEMM or LayerNorm.
#include "cuda_check.hpp"
#include "stream1.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace beam;

namespace {
template<class T>
T* upload(const std::vector<T>& host) {
    T* ptr = nullptr;
    BEAM_CUDA_CHECK(cudaMalloc(&ptr, host.size() * sizeof(T)));
    BEAM_CUDA_CHECK(cudaMemcpy(ptr, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    return ptr;
}

std::uint16_t bits(float x, bool bf16) {
    std::uint16_t result;
    if (bf16) {
        const auto word = __float2bfloat16(x);
        std::memcpy(&result, &word, sizeof(result));
    } else {
        const auto word = __float2half_rn(x);
        std::memcpy(&result, &word, sizeof(result));
    }
    return result;
}

void check(unsigned hidden, bool children, bool bf16, bool normalize) {
    constexpr unsigned cap = 67, live = 65, base = 2;
    const unsigned moves = children ? static_cast<unsigned>(MOVE_COUNT) : 1U;
    if (moves == 1 && !children && MOVE_COUNT == 1) return;
    std::vector<State128> states(cap + base);
    std::vector<std::uint32_t> map(states.size());
    std::vector<std::uint8_t> perm(MOVE_COUNT * STATE_STORAGE_LEN);
    for (unsigned s = 0; s < states.size(); ++s) {
        map[s] = states.size() - 1 - s;
        for (unsigned p = 0; p < STATE_LEN; ++p) {
            states[s].v[p] = (p + s) % STATE_LEN;
        }
    }
    for (unsigned m = 0; m < MOVE_COUNT; ++m) {
        for (unsigned p = 0; p < STATE_LEN; ++p) {
            perm[m * STATE_STORAGE_LEN + p] = (p + m) % STATE_LEN;
        }
    }
    auto weight = [](unsigned p, unsigned v, unsigned h) {
        return (static_cast<int>((p * 7 + v * 5 + h * 3) % 17) - 8) / 16.f;
    };
    auto bias = [](unsigned h) { return static_cast<int>(h % 5) - 2.f; };
    std::vector<std::uint16_t> weights(STATE_LEN * STATE_VALUE_PAD * hidden), biases(hidden);
    for (unsigned h = 0; h < hidden; ++h) {
        biases[h] = bits(bias(h), bf16);
        for (unsigned p = 0; p < STATE_LEN; ++p) {
            for (unsigned v = 0; v < STATE_LEN; ++v) {
                weights[(p * STATE_VALUE_PAD + v) * hidden + h] = bits(weight(p,v,h), bf16);
            }
        }
    }
    auto* frontier = upload(states);
    auto* logical = upload(map);
    auto* start = upload(std::vector<std::uint64_t>{base});
    auto* count = upload(std::vector<std::uint32_t>{live});
    auto* generators = upload(perm);
    auto* w = upload(weights);
    auto* b = upload(biases);
    Stream1NetworkView view{};
    view.input_weight = reinterpret_cast<half*>(w);
    view.input_bias = reinterpret_cast<half*>(b);
    view.dims = {STATE_LEN, STATE_VALUE_PAD, hidden, 8, 1,
                 children ? 1U : static_cast<unsigned>(MOVE_COUNT),
                 bf16 ? STREAM1_DTYPE_BF16 : STREAM1_DTYPE_FP16,
                 normalize ? STREAM1_NORM_LAYERNORM : STREAM1_NORM_NONE};
    // All input entries are exact multiples of 1/16. FP32 addition here
    // stays exact, including contributions above position 127.
    std::vector<std::uint16_t> expected(cap * moves * hidden, 0xFFFF);
    for (unsigned r = 0; r < live * moves; ++r) {
        const auto& state = states.at(map.at(base + r/moves));
        for (unsigned h = 0; h < hidden; ++h) {
            float acc = normalize ? 0.f : bias(h);
            for (unsigned p = 0; p < STATE_LEN; ++p) {
                const unsigned src = children ? perm[(r % moves) * STATE_STORAGE_LEN + p] : p;
                acc += weight(p, state.v[src], h);
            }
            expected[r * hidden + h] = bits(normalize ? acc : std::max(acc, 0.f), bf16);
        }
    }
    std::vector<std::uint16_t> got(expected.size());
    auto* output = upload(got);
    for (bool pack : {false, true}) {
        view.pack_folded_rows = pack;
        BEAM_CUDA_CHECK(cudaMemset(output, 0xFF, got.size() * sizeof(*output)));
        stream1_project_input_cuda(frontier, start, count, children ? generators : nullptr,
            view, reinterpret_cast<half*>(output), cap, nullptr, logical);
        BEAM_CUDA_CHECK(cudaGetLastError());
        BEAM_CUDA_CHECK(cudaMemcpy(got.data(), output, got.size() * sizeof(*output), cudaMemcpyDeviceToHost));
        if (got != expected) throw std::runtime_error("Folded projection bit or inactive tail mismatch");
    }
    cudaFree(output);
    cudaFree(b);
    cudaFree(w);
    cudaFree(generators);
    cudaFree(count);
    cudaFree(start);
    cudaFree(logical);
    cudaFree(frontier);
    std::cout << "FOLD_CASE " << hidden << " " << moves << " " << bf16 << " " << normalize
              << " " << folded_rows_per_block(hidden, true) << " " << got.size() << "\n";
}
} // namespace

int main() {
    static_assert(folded_rows_per_block(8, true) == 64);
    static_assert(folded_rows_per_block(256, true) == 2);
    static_assert(folded_rows_per_block(257, true) == 1);
    static_assert(folded_rows_per_block(8, false) == 1);
    check(8, true, false, false);
    check(96, false, false, true);
    check(192, true, true, true);
    check(256, false, true, false);
}
