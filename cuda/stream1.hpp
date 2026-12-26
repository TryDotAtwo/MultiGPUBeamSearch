#pragma once

#include "types.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace beam {

struct Stream1NetworkDims {
    std::uint32_t state_len;
    std::uint32_t num_classes;
    std::uint32_t hidden1;
    std::uint32_t hidden2;
    std::uint32_t residual_count;
    std::uint32_t output_dim;
    std::uint32_t dtype;
    std::uint32_t normalization;
};

struct Stream1NetworkView {
    const half* input_weight;
    const half* input_bias;
    const half* input_ln_gamma;
    const half* input_ln_beta;
    const half* hidden_weight;
    const half* hidden_bias;
    const half* hidden_ln_gamma;
    const half* hidden_ln_beta;
    const half* const* residual_fc1_weight;
    const half* const* residual_fc1_bias;
    const half* const* residual_fc1_ln_gamma;
    const half* const* residual_fc1_ln_beta;
    const half* const* residual_fc2_weight;
    const half* const* residual_fc2_bias;
    const half* const* residual_fc2_ln_gamma;
    const half* const* residual_fc2_ln_beta;
    const half* output_weight;
    const half* output_bias;
    Stream1NetworkDims dims;
    bool pack_folded_rows = false;
};

// The reference CTA has 128 lanes, each maintaining four independent sums.
// Subdivide it into complete row groups only when several rows fit.
// Rounds up the lane group to a divisor of the original block size.
inline constexpr std::uint32_t folded_input_threads = 128U;
inline constexpr std::uint32_t folded_values_per_lane = 4U;
inline constexpr std::uint32_t folded_rows_per_block(std::uint32_t hidden, bool pack) {
    if (!pack || !hidden) return 1U;
    std::uint32_t rows = 1U;
    while (rows < folded_input_threads &&
           hidden <= (folded_input_threads / (2U * rows)) * folded_values_per_lane) {
        rows *= 2U;
    }
    return rows;
}

struct Stream1CutlassScratch {
    half* hidden1;
    half* hidden2;
    half* residual_tmp;
    half* output;
};

struct Stream1TransformerDims {
    std::uint32_t state_len;
    std::uint32_t num_classes;
    std::uint32_t num_pieces;
    std::uint32_t max_piece_size;
    std::uint32_t seq_len;
    std::uint32_t padded_seq_len;
    std::uint32_t sequence_alignment;
    std::uint32_t d_model;
    std::uint32_t nhead;
    std::uint32_t head_dim;
    std::uint32_t transformer_layers;
    std::uint32_t ff_dim;
    std::uint32_t output_dim;
    std::uint32_t dtype;
    std::uint32_t activation;
};

struct Stream1TransformerBlockView {
    const half* ln1_gamma;
    const half* ln1_beta;
    const half* attn_qkv_weight;
    const half* attn_qkv_bias;
    const half* attn_out_weight;
    const half* attn_out_bias;
    const half* ln2_gamma;
    const half* ln2_beta;
    const half* ff1_weight;
    const half* ff1_bias;
    const half* ff2_weight;
    const half* ff2_bias;
    // Zero means ordinary FP16 QKV. Positive scale means offline E4M3 KxN.
    float qkv_e4m3_scale = 0.f;
    float ff1_e4m3_scale = 0.f;
    float ff2_e4m3_scale = 0.f;
    bool ff2_hopper_fp16 = false;
    // Physical loaded layout, not a request reconstructed from runtime env.
    bool qkv_hopper_fp16 = false;
    bool ff1_hopper_fp16 = false;
};

struct Stream1TransformerNetworkView {
    const half* fast_slot_projected;
    const half* fast_piece_static;
    const half* cls_token;
    const half* input_ln_gamma;
    const half* input_ln_beta;
    const half* output_ln_gamma;
    const half* output_ln_beta;
    const Stream1TransformerBlockView* blocks;
    const half* output_weight;
    const half* output_bias;
    const std::uint16_t* piece_positions;
    const std::uint8_t* piece_mask;
    const std::uint8_t* piece_types;
    Stream1TransformerDims dims;
};

// Availability of the compiled host launch branch, not a fatbin/device
// compatibility attestation. Numerical admission must exercise real kernels.
bool stream1_transformer_has_hopper_launch_path();

struct Stream1TransformerScratchView {
    half* tokens;
    half* qkv;
    half* attention_scores_probs;
    half* attention_context;
    half* ff_hidden;
    half* logits;
    std::uint32_t* numeric_error = nullptr; // Sticky shared flag across all lanes.
};

// Gather a contiguous range of logical slots for consumers of dense input.
void gather_frontier_states_cuda(
    const State128* frontier,
    const std::uint32_t* logical_to_physical,
    std::uint64_t begin,
    std::uint32_t count,
    State128* output,
    cudaStream_t stream);

void initialize_frontier_identity_cuda(
    std::uint32_t* logical_to_physical,
    std::uint32_t count,
    cudaStream_t stream);

void stream1_score_contract_cuda(
    const State128* current_frontier_states,
    const std::uint64_t* parent_base,
    const std::uint32_t* count,
    std::uint32_t* score_ring,
    std::uint32_t ring,
    std::uint32_t ring_slot,
    std::uint32_t b_micro,
    cudaStream_t stream,
    const std::uint32_t* frontier_logical_to_physical = nullptr);

void stream1_inference_custom_cuda(
    const State128* current_frontier_states,
    const std::uint64_t* parent_base,
    const std::uint32_t* count,
    const Stream1NetworkView& network,
    std::uint32_t* score_ring,
    std::uint32_t ring,
    std::uint32_t ring_slot,
    std::uint32_t b_micro,
    cudaStream_t stream,
    const std::uint32_t* frontier_logical_to_physical = nullptr);

// Resolve the candidate kernel outside a timed interval on lazy-loading drivers.
void stream1_load_packed_projection();

void stream1_project_input_cuda(
    const State128* current_frontier_states,
    const std::uint64_t* parent_base,
    const std::uint32_t* count,
    const std::uint8_t* generators,
    const Stream1NetworkView& network,
    half* projected,
    std::uint32_t b_micro,
    cudaStream_t stream,
    const std::uint32_t* frontier_logical_to_physical);

void stream1_inference_cutlass_cuda(
    const State128* current_frontier_states,
    const std::uint64_t* parent_base,
    const std::uint32_t* count,
    const std::uint8_t* generators,
    const Stream1NetworkView& network,
    const Stream1CutlassScratch& scratch,
    std::uint32_t* score_ring,
    std::uint32_t b_micro,
    cudaStream_t stream,
    const std::uint32_t* frontier_logical_to_physical = nullptr);

void stream1_transformer_inference_cuda(
    const State128* current_frontier_states,
    const std::uint64_t* parent_base,
    const std::uint32_t* count,
    const Stream1TransformerNetworkView& network,
    const Stream1TransformerScratchView& scratch,
    std::uint32_t* score_ring,
    std::uint32_t b_micro,
    std::uint32_t parent_offset,
    cudaStream_t stream,
    const std::uint32_t* frontier_logical_to_physical = nullptr);

void stream1_transformer_inference_graph_job_cuda(
    const State128* current_frontier_states,
    const std::uint64_t* parent_base,
    const std::uint32_t* count,
    const std::uint32_t* graph_job_index,
    const Stream1TransformerNetworkView& network,
    const Stream1TransformerScratchView& scratch,
    std::uint32_t* score_ring,
    std::uint32_t b_micro,
    std::uint32_t slot_b_micro,
    std::uint32_t parent_offset,
    cudaStream_t stream,
    const std::uint32_t* frontier_logical_to_physical = nullptr);

void stream1_cutlass_linear_cuda(
    const half* input,
    const half* weight,
    half* output,
    std::uint32_t rows,
    std::uint32_t input_cols,
    std::uint32_t output_cols,
    std::uint32_t dtype,
    cudaStream_t stream);

void stream1_cutlass_linear_relu_cuda(
    const half* input,
    const half* weight,
    half* output,
    std::uint32_t rows,
    std::uint32_t input_cols,
    std::uint32_t output_cols,
    cudaStream_t stream);

} // namespace beam
