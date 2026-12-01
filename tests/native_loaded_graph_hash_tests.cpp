#include "../src/native_input.hpp"
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
void expect_rejection(const std::vector<beam::input::ClusterAdmissionFields>& rows,
                      std::string_view reason) {
    try {
        beam::input::require_cluster_admission(rows);
    } catch (const std::runtime_error& error) {
        if (std::string_view(error.what()).find(reason) != std::string_view::npos) return;
        throw;
    }
    throw std::runtime_error("cluster admission accepted mismatched ranks");
}

void check_cluster_admission(const beam::State128& center,
                             const std::vector<std::uint8_t>& generators,
                             const std::string& graph_sha256) {
    using namespace beam;
    using input::cluster_admission_fields;
    input::ClusterAdmissionFields geometry{};
    geometry[2] = 11;
    std::vector<std::string> names(MOVE_COUNT);
    for (std::size_t i = 0; i < names.size(); ++i) names[i] = "m" + std::to_string(i);
    State128 initial = center;
    if constexpr (STATE_LEN > 1) std::swap(initial.v[0], initial.v[1]);
    const auto row = cluster_admission_fields(geometry, graph_sha256, names, initial, center, true);
    input::require_cluster_admission({row, row});

    // The old packet used word 18 for a bool, so either packet order fails.
    expect_rejection({geometry, row}, "startup protocol versions");
    expect_rejection({row, geometry}, "startup protocol versions");
    for (std::size_t i = 0; i < geometry.size(); ++i) {
        auto changed_geometry = geometry;
        ++changed_geometry[i];
        const auto changed = cluster_admission_fields(changed_geometry, graph_sha256, names, initial, center, true);
        expect_rejection({row, changed}, "exchange geometry: rank 1");
    }
    if constexpr (STATE_LEN > 1 && MOVE_COUNT > 1) {
        auto reversed = generators;
        std::swap_ranges(reversed.begin(), reversed.begin() + STATE_STORAGE_LEN,
                         reversed.begin() + STATE_STORAGE_LEN);
        const auto reversed_sha256 = input::loaded_permutation_graph_sha256(center, reversed);
        expect_rejection({row, cluster_admission_fields(geometry, reversed_sha256, names, initial, center, true)},
                         "loaded permutation inputs: rank 1");
    }
    if constexpr (STATE_LEN > 1) {
        expect_rejection({row, cluster_admission_fields(geometry, graph_sha256, names, center, center, true)},
                         "loaded permutation inputs");
        expect_rejection({row, cluster_admission_fields(geometry, graph_sha256, names, initial, initial, true)},
                         "loaded permutation inputs");
    }
    if constexpr (STATE_LEN < STATE_STORAGE_LEN) {
        auto padded = initial;
        padded.v[STATE_LEN] ^= 1;
        input::require_cluster_admission({
            row, cluster_admission_fields(geometry, graph_sha256, names, padded, center, true)});
    }
    auto renamed = names;
    renamed.front() = "renamed";
    expect_rejection({row, cluster_admission_fields(geometry, graph_sha256, renamed, initial, center, true)},
                     "loaded permutation inputs");
    const auto deferred = cluster_admission_fields(geometry, graph_sha256, names, center, center, false);
    input::require_cluster_admission({
        deferred, cluster_admission_fields(geometry, graph_sha256, names, initial, initial, false)});
    expect_rejection({row, deferred}, "loaded permutation inputs");
}
}  // namespace

int main() {
    using namespace beam;
    State128 center{};
    for (std::size_t i = 0; i < STATE_LEN; ++i)
        center.v[i] = static_cast<std::uint8_t>(i);
    if constexpr (STATE_LEN > 128) center.v[STATE_LEN - 1] = 255;
    std::vector<std::uint8_t> generators(MOVE_COUNT * STATE_STORAGE_LEN);
    for (std::size_t move = 0; move < MOVE_COUNT; ++move) {
        for (std::size_t i = 0; i < STATE_LEN; ++i)
            generators[move * STATE_STORAGE_LEN + i] = static_cast<std::uint8_t>((i + move) % STATE_LEN);
        for (std::size_t i = STATE_LEN; i < STATE_STORAGE_LEN; ++i)
            generators[move * STATE_STORAGE_LEN + i] = static_cast<std::uint8_t>(i);
    }
    const auto digest = input::loaded_permutation_graph_sha256(center, generators);
    check_cluster_admission(center, generators, digest);
#if BEAM_STATE_LOGICAL_BYTES == 120 && BEAM_MOVE_COUNT == 18
    if (digest != "1d41acb692d04eae581378bf3477f2a880e61bbeafdce20a8d161e1934b698eb")
        throw std::runtime_error("120-position graph hash mismatch");
#elif BEAM_STATE_LOGICAL_BYTES == 150 && BEAM_MOVE_COUNT == 255
    if (digest != "a80ac3205e883881dde14e355f3c54663d8259a5be6f04bf9c4559a1b0f70eba")
        throw std::runtime_error("150-position graph hash mismatch");
#elif BEAM_STATE_LOGICAL_BYTES == 96 && BEAM_MOVE_COUNT == 24
    if (digest != "5b30b66c842c6b4d405e5765702d8d46f9b352d7c5d853d87f2778ecc48cb3a6")
        throw std::runtime_error("96-position graph hash mismatch");
#endif
    if constexpr (STATE_LEN < STATE_STORAGE_LEN) {
        center.v[STATE_LEN] = 77;
        generators[STATE_LEN] ^= 17;
    }
    if (input::loaded_permutation_graph_sha256(center, generators) != digest)
        throw std::runtime_error("padding must not affect logical graph hash");
    center.v[0] ^= 1;
    if (input::loaded_permutation_graph_sha256(center, generators) == digest)
        throw std::runtime_error("center change was not bound");
    center.v[0] ^= 1;
    if constexpr (STATE_LEN >= 2) {
        std::swap(generators[0], generators[1]);
        if (input::loaded_permutation_graph_sha256(center, generators) == digest)
            throw std::runtime_error("generator change was not bound");
    }
    generators.pop_back();
    try {
        (void)input::loaded_permutation_graph_sha256(center, generators);
    } catch (const std::runtime_error&) {
        std::cout << "NATIVE_LOADED_GRAPH_HASH_OK\nCLUSTER_ADMISSION_INPUTS_OK\n";
        return 0;
    }
    throw std::runtime_error("truncated generator buffer was accepted");
}
