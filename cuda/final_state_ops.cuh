#pragma once

#include "types.hpp"

namespace beam {

__device__ inline void final_response_set_target_local_idx_device(
    FinalResponse& response, std::uint32_t target_local_idx) {
    response.v[FINAL_RESPONSE_TARGET_LOCAL_IDX_OFFSET] = static_cast<std::uint8_t>(target_local_idx);
    response.v[FINAL_RESPONSE_TARGET_LOCAL_IDX_OFFSET + 1] = static_cast<std::uint8_t>(target_local_idx >> 8);
    response.v[FINAL_RESPONSE_TARGET_LOCAL_IDX_OFFSET + 2] = static_cast<std::uint8_t>(target_local_idx >> 16);
    response.v[FINAL_RESPONSE_TARGET_LOCAL_IDX_OFFSET + 3] = static_cast<std::uint8_t>(target_local_idx >> 24);
}

__device__ inline std::uint32_t final_response_get_target_local_idx_device(const FinalResponse& response) {
    return static_cast<std::uint32_t>(response.v[FINAL_RESPONSE_TARGET_LOCAL_IDX_OFFSET]) |
           (static_cast<std::uint32_t>(response.v[FINAL_RESPONSE_TARGET_LOCAL_IDX_OFFSET + 1]) << 8) |
           (static_cast<std::uint32_t>(response.v[FINAL_RESPONSE_TARGET_LOCAL_IDX_OFFSET + 2]) << 16) |
           (static_cast<std::uint32_t>(response.v[FINAL_RESPONSE_TARGET_LOCAL_IDX_OFFSET + 3]) << 24);
}

__device__ inline void clear_state_padding_device(State128& state) {
    for (std::uint32_t p = STATE_LEN; p < STATE_STORAGE_LEN; ++p) {
        state.v[p] = 0;
    }
}

__device__ inline State128 apply_final_move_device(
    const State128& parent, std::uint8_t move, const std::uint8_t* generators) {
    State128 child{};
    const std::uint8_t* generator = generators + static_cast<std::uint32_t>(move) * STATE_STORAGE_LEN;
    for (std::uint32_t p = 0; p < STATE_STORAGE_LEN; ++p) {
        child.v[p] = parent.v[generator[p]];
    }
    return child;
}

} // namespace beam
