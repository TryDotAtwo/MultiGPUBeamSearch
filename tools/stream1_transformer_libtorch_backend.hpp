#pragma once
#include "../src/scorer_identity.hpp"
#include <ATen/ops/linear.h>
#include <ATen/ops/scaled_dot_product_attention.h>
#include <ATen/ops/relu.h>
#include <ATen/ops/silu.h>
#include <torch/cuda.h>
#include <torch/torch.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <numeric>
#include <optional>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>

namespace beam::stream1_libtorch {
namespace fs = std::filesystem;

inline constexpr double kScoreMaxQ = 300.0;
inline constexpr double kScoreScale = 1024.0;


inline std::string read_text_exact(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("failed to open text file: " + path.string());
    }
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

inline std::vector<std::uint8_t> read_binary_exact(const fs::path& path, std::uint64_t bytes) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("failed to open binary file: " + path.string());
    }
    std::vector<std::uint8_t> out(static_cast<std::size_t>(bytes));
    in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size()));
    if (in.gcount() != static_cast<std::streamsize>(out.size())) {
        throw std::runtime_error("short read: " + path.string());
    }
    char extra = 0;
    if (in.read(&extra, 1)) {
        throw std::runtime_error("file larger than expected: " + path.string());
    }
    return out;
}

inline std::string manifest_string(const std::string& text, const std::string& key) {
    const std::regex re("\"" + key + "\"\\s*:\\s*\"([^\"]*)\"");
    std::smatch match;
    if (!std::regex_search(text, match, re)) {
        throw std::runtime_error("manifest missing string key: " + key);
    }
    return match[1].str();
}

inline std::uint32_t manifest_u32(const std::string& text, const std::string& key) {
    const std::regex re("\"" + key + "\"\\s*:\\s*([0-9]+)");
    std::smatch match;
    if (!std::regex_search(text, match, re)) {
        throw std::runtime_error("manifest missing integer key: " + key);
    }
    const unsigned long value = std::stoul(match[1].str());
    if (value > UINT32_MAX) {
        throw std::runtime_error("manifest integer key too large: " + key);
    }
    return static_cast<std::uint32_t>(value);
}

inline std::uint32_t manifest_u32_any(const std::string& text, const std::string& key, const std::string& alternate) {
    const std::regex re("\"" + key + "\"\\s*:\\s*([0-9]+)");
    if (std::regex_search(text, re)) {
        return manifest_u32(text, key);
    }
    return manifest_u32(text, alternate);
}

inline std::vector<std::int64_t> parse_csv_i64(const std::string& text) {
    std::vector<std::int64_t> values;
    std::size_t start = 0;
    while (start <= text.size()) {
        const std::size_t comma = text.find(',', start);
        const std::string token = text.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        if (!token.empty()) {
            values.push_back(std::stoll(token));
        }
        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1;
    }
    if (values.empty()) {
        throw std::runtime_error("empty integer csv list");
    }
    return values;
}

inline std::int64_t product(const std::vector<std::int64_t>& shape) {
    return std::accumulate(shape.begin(), shape.end(), std::int64_t{1}, std::multiplies<std::int64_t>());
}

template<class Bytes>
inline torch::Tensor tensor_from_bytes(
    Bytes& bytes, const std::vector<std::int64_t>& shape, torch::ScalarType dtype,
    const torch::Device& device) {
    const auto size = static_cast<std::uint64_t>(product(shape)) * torch::elementSize(dtype);
    if (bytes.size() != size) throw std::runtime_error("wrong loaded tensor byte length");
    auto cpu = torch::from_blob(bytes.data(), shape, torch::TensorOptions().dtype(dtype).device(torch::kCPU));
    return cpu.clone().to(device, /*non_blocking=*/false);
}

inline torch::Tensor load_tensor(
    const fs::path& path, const std::vector<std::int64_t>& shape,
    torch::ScalarType dtype, const torch::Device& device,
    scorer::Fields* identity = nullptr, bool transpose = false) {
    auto bytes = read_binary_exact(path,
        static_cast<std::uint64_t>(product(shape)) * torch::elementSize(dtype));
    if (identity && identity->enabled()) {
        const auto key = "tensor/" + path.filename().string();
        identity->put(key, scorer::digest(bytes));
        std::string layout = std::to_string(static_cast<int>(dtype)) + (transpose ? "/T" : "/I");
        for (auto d : shape) layout += "/" + std::to_string(d);
        identity->put("layout/" + key, layout);
    }
    return tensor_from_bytes(bytes, shape, dtype, device);
}

inline torch::Tensor load_linear_weight_kxh(
    const fs::path& path, const std::vector<std::int64_t>& hxk_shape,
    torch::ScalarType dtype, const torch::Device& device, scorer::Fields* identity = nullptr) {
    return load_tensor(path, hxk_shape, dtype, device, identity, true).transpose(0, 1).contiguous();
}
inline torch::Tensor make_states(
    std::int64_t batch,
    std::int64_t state_len,
    std::int64_t num_classes,
    const torch::Device& device) {
    torch::Tensor values = torch::arange(batch * state_len, torch::TensorOptions().dtype(torch::kInt64).device(device));
    values = (values.view({batch, state_len}) * 17 + 23).remainder(num_classes);
    return values.to(torch::kUInt8);
}

inline torch::Tensor score_keys(const torch::Tensor& logits) {
    return torch::round(torch::clamp(logits.to(torch::kFloat32), 0.0, kScoreMaxQ) * kScoreScale).to(torch::kInt64);
}

struct TransformerBlock {
    torch::Tensor ln1_gamma;
    torch::Tensor ln1_beta;
    torch::Tensor qkv_weight_kxh;
    torch::Tensor qkv_bias;
    torch::Tensor attn_out_weight_kxh;
    torch::Tensor attn_out_bias;
    torch::Tensor ln2_gamma;
    torch::Tensor ln2_beta;
    torch::Tensor ff1_weight_kxh;
    torch::Tensor ff1_bias;
    torch::Tensor ff2_weight_kxh;
    torch::Tensor ff2_bias;
};

struct PieceTransformerLibTorch {
    fs::path weight_dir;
    torch::Device device;
    torch::ScalarType dtype = torch::kFloat16;
    std::string dtype_suffix;
    std::string activation;
    std::uint32_t state_len = 0;
    std::uint32_t num_classes = 0;
    std::uint32_t move_count = 0;
    std::uint32_t output_dim = 0;
    std::uint32_t num_pieces = 0;
    std::uint32_t max_piece_size = 0;
    std::uint32_t seq_len = 0;
    std::uint32_t d_model = 0;
    std::uint32_t nhead = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t num_layers = 0;
    std::uint32_t ff_dim = 0;

    torch::Tensor fast_slot_projected;
    torch::Tensor fast_piece_static;
    torch::Tensor cls_token;
    torch::Tensor input_ln_gamma;
    torch::Tensor input_ln_beta;
    torch::Tensor output_ln_gamma;
    torch::Tensor output_ln_beta;
    torch::Tensor output_weight_kxh;
    torch::Tensor output_bias;
    torch::Tensor piece_positions;
    torch::Tensor piece_mask;
    std::vector<torch::Tensor> slot_position_cols;
    std::vector<torch::Tensor> slot_projected_tables;
    std::vector<torch::Tensor> slot_mask_values;
    std::vector<TransformerBlock> blocks;

    std::string loaded_scorer;
    PieceTransformerLibTorch(fs::path dir, torch::Device target_device, bool identify = false,
                             const std::string* supplied = nullptr)
        : weight_dir(std::move(dir)), device(std::move(target_device)) {
        const std::string manifest = supplied ? *supplied : read_text_exact(weight_dir / "manifest.json");
        if (manifest_string(manifest, "backend") != "piece_transformer") {
            throw std::runtime_error("manifest backend must be piece_transformer");
        }
        const std::string manifest_dtype = manifest_string(manifest, "dtype");
        if (manifest_dtype == "fp16") {
            dtype = torch::kFloat16;
            dtype_suffix = ".fp16";
        } else if (manifest_dtype == "bf16") {
            dtype = torch::kBFloat16;
            dtype_suffix = ".bf16";
        } else {
            throw std::runtime_error("manifest dtype must be fp16 or bf16");
        }
        state_len = manifest_u32(manifest, "state_len");
        num_classes = manifest_u32(manifest, "num_classes");
        move_count = manifest_u32_any(manifest, "move_count", "output_dim");
        output_dim = manifest_u32(manifest, "output_dim");
        num_pieces = manifest_u32(manifest, "num_pieces");
        max_piece_size = manifest_u32(manifest, "max_piece_size");
        seq_len = manifest_u32(manifest, "seq_len");
        d_model = manifest_u32(manifest, "d_model");
        nhead = manifest_u32(manifest, "nhead");
        head_dim = manifest_u32(manifest, "head_dim");
        num_layers = manifest_u32_any(manifest, "num_layers", "transformer_layers");
        ff_dim = manifest_u32(manifest, "ff_dim");
        if (seq_len != num_pieces + 1U || d_model != nhead * head_dim || output_dim != move_count) {
            throw std::runtime_error("invalid piece_transformer manifest dimensions");
        }
        activation = manifest_string(manifest, "activation");
        const std::string piece_layout = manifest_string(manifest, "piece_layout");
        const std::string piece_embed_mode = manifest_string(manifest, "piece_embed_mode");
        const bool p900 = piece_layout == "p900" && piece_embed_mode == "full_s120" && activation == "silu";
        const bool cube4 = piece_layout == "cube4" && piece_embed_mode == "piece_local" && activation == "relu";
        if (manifest_string(manifest, "pooling") != "cls" || (!p900 && !cube4)) {
            throw std::runtime_error("unsupported piece_transformer manifest contract");
        }

        scorer::Fields identity(identify);
        identity.shape("piece-transformer", state_len, num_classes, move_count, output_dim, num_pieces,
                       max_piece_size, seq_len, d_model, nhead, head_dim, num_layers, ff_dim, dtype);
        identity.put("layout", piece_layout);
        identity.put("embedding", piece_embed_mode);
        identity.put("activation", activation);
        fast_slot_projected = load_tensor(
            weight_dir / ("fast_slot_projected" + dtype_suffix),
            {max_piece_size, num_classes, d_model},
            dtype,
            device, &identity);
        fast_piece_static =
            load_tensor(weight_dir / ("fast_piece_static" + dtype_suffix), {num_pieces, d_model}, dtype, device, &identity);
        cls_token = load_tensor(weight_dir / ("cls_token" + dtype_suffix), {d_model}, dtype, device, &identity);
        input_ln_gamma = load_tensor(weight_dir / ("input_ln_gamma" + dtype_suffix), {d_model}, dtype, device, &identity);
        input_ln_beta = load_tensor(weight_dir / ("input_ln_beta" + dtype_suffix), {d_model}, dtype, device, &identity);
        output_ln_gamma = load_tensor(weight_dir / ("output_ln_gamma" + dtype_suffix), {d_model}, dtype, device, &identity);
        output_ln_beta = load_tensor(weight_dir / ("output_ln_beta" + dtype_suffix), {d_model}, dtype, device, &identity);
        output_weight_kxh = load_linear_weight_kxh(weight_dir / ("output_weight_hxk" + dtype_suffix), {d_model, output_dim}, dtype, device, &identity);
        output_bias = load_tensor(weight_dir / ("output_bias" + dtype_suffix), {output_dim}, dtype, device, &identity);
        piece_positions =
            load_tensor(weight_dir / "piece_positions.u16", {num_pieces, max_piece_size}, torch::kInt16, device, &identity)
                .to(torch::kLong);
        piece_mask = load_tensor(weight_dir / "piece_mask.u8", {num_pieces, max_piece_size}, torch::kUInt8, device, &identity)
                         .to(torch::kBool);
        slot_position_cols.reserve(max_piece_size);
        slot_projected_tables.reserve(max_piece_size);
        slot_mask_values.reserve(max_piece_size);
        for (std::uint32_t slot = 0; slot < max_piece_size; ++slot) {
            slot_position_cols.push_back(
                piece_positions.index({torch::indexing::Slice(), static_cast<std::int64_t>(slot)}).contiguous());
            slot_projected_tables.push_back(
                fast_slot_projected.index({static_cast<std::int64_t>(slot)}).contiguous());
            slot_mask_values.push_back(
                piece_mask.index({torch::indexing::Slice(), static_cast<std::int64_t>(slot)})
                    .to(dtype)
                    .view({1, static_cast<std::int64_t>(num_pieces), 1})
                    .contiguous());
        }
        blocks.reserve(num_layers);
        for (std::uint32_t i = 0; i < num_layers; ++i) {
            const std::string prefix = "block" + std::to_string(i);
            blocks.push_back(TransformerBlock{
                load_tensor(weight_dir / (prefix + "_ln1_gamma" + dtype_suffix), {d_model}, dtype, device, &identity),
                load_tensor(weight_dir / (prefix + "_ln1_beta" + dtype_suffix), {d_model}, dtype, device, &identity),
                load_linear_weight_kxh(weight_dir / (prefix + "_attn_qkv_weight_hxk" + dtype_suffix), {d_model, 3U * d_model}, dtype, device, &identity),
                load_tensor(weight_dir / (prefix + "_attn_qkv_bias" + dtype_suffix), {3U * d_model}, dtype, device, &identity),
                load_linear_weight_kxh(weight_dir / (prefix + "_attn_out_weight_hxk" + dtype_suffix), {d_model, d_model}, dtype, device, &identity),
                load_tensor(weight_dir / (prefix + "_attn_out_bias" + dtype_suffix), {d_model}, dtype, device, &identity),
                load_tensor(weight_dir / (prefix + "_ln2_gamma" + dtype_suffix), {d_model}, dtype, device, &identity),
                load_tensor(weight_dir / (prefix + "_ln2_beta" + dtype_suffix), {d_model}, dtype, device, &identity),
                load_linear_weight_kxh(weight_dir / (prefix + "_ff1_weight_hxk" + dtype_suffix), {d_model, ff_dim}, dtype, device, &identity),
                load_tensor(weight_dir / (prefix + "_ff1_bias" + dtype_suffix), {ff_dim}, dtype, device, &identity),
                load_linear_weight_kxh(weight_dir / (prefix + "_ff2_weight_hxk" + dtype_suffix), {ff_dim, d_model}, dtype, device, &identity),
                load_tensor(weight_dir / (prefix + "_ff2_bias" + dtype_suffix), {d_model}, dtype, device, &identity),
            });
        }
        loaded_scorer = identity.finish();
    }

    torch::Tensor layer_norm(const torch::Tensor& x, const torch::Tensor& gamma, const torch::Tensor& beta) const {
        return torch::layer_norm(x, {static_cast<std::int64_t>(d_model)}, gamma, beta, 1.0e-5, false);
    }

    std::uint64_t element_bytes() const {
        return static_cast<std::uint64_t>(torch::elementSize(dtype));
    }

    std::uint64_t attention_score_stride() const {
        const std::uint64_t row_stride = ((static_cast<std::uint64_t>(seq_len) + 15ULL) / 16ULL) * 16ULL;
        return static_cast<std::uint64_t>(seq_len) * row_stride + row_stride * head_dim;
    }

    std::uint64_t native_equivalent_activation_bytes(std::uint64_t batch) const {
        const std::uint64_t bytes = element_bytes();
        const std::uint64_t token_values = batch * seq_len * d_model;
        const std::uint64_t qkv_values = batch * seq_len * 3ULL * d_model;
        const std::uint64_t attention_values = batch * nhead * attention_score_stride();
        const std::uint64_t context_values = batch * seq_len * d_model;
        const std::uint64_t ff_values = batch * seq_len * ff_dim;
        const std::uint64_t logits_values = batch * output_dim;
        return bytes * (token_values + qkv_values + attention_values + context_values + ff_values + logits_values);
    }

    torch::Tensor linear_kxh(const torch::Tensor& x, const torch::Tensor& weight_kxh, const torch::Tensor& bias) const {
        return at::linear(x, weight_kxh, bias);
    }
    torch::Tensor build_tokens(const torch::Tensor& state_u8) const {
        const torch::Tensor states = state_u8.narrow(1, 0, static_cast<std::int64_t>(state_len)).to(torch::kLong);
        const std::int64_t batch = states.size(0);
        torch::Tensor pieces = fast_piece_static.unsqueeze(0).expand({batch, -1, -1}).clone();
        for (std::uint32_t slot = 0; slot < max_piece_size; ++slot) {
            torch::Tensor state_values = states.index_select(1, slot_position_cols[slot]).reshape({-1});
            torch::Tensor gathered = slot_projected_tables[slot]
                                         .index_select(0, state_values)
                                         .view({batch, static_cast<std::int64_t>(num_pieces), static_cast<std::int64_t>(d_model)});
            pieces = pieces + gathered * slot_mask_values[slot];
        }
        torch::Tensor cls = cls_token.view({1, 1, static_cast<std::int64_t>(d_model)}).expand({batch, 1, -1});
        return torch::cat({cls, pieces}, 1);
    }

    torch::Tensor features(const torch::Tensor& state_u8) const {
        const std::int64_t batch = state_u8.size(0);
        torch::Tensor x = layer_norm(build_tokens(state_u8), input_ln_gamma, input_ln_beta);
        for (const TransformerBlock& block : blocks) {
            torch::Tensor y = layer_norm(x, block.ln1_gamma, block.ln1_beta);
            torch::Tensor qkv = linear_kxh(y, block.qkv_weight_kxh, block.qkv_bias);
            qkv = qkv.view({batch,
                            static_cast<std::int64_t>(seq_len),
                            3,
                            static_cast<std::int64_t>(nhead),
                            static_cast<std::int64_t>(head_dim)});
            torch::Tensor q = qkv.select(2, 0).permute({0, 2, 1, 3});
            torch::Tensor k = qkv.select(2, 1).permute({0, 2, 1, 3});
            torch::Tensor v = qkv.select(2, 2).permute({0, 2, 1, 3});
            torch::Tensor attn = at::scaled_dot_product_attention(q, k, v, std::nullopt, 0.0, false, std::nullopt, false);
            torch::Tensor context = attn.permute({0, 2, 1, 3})
                                        .reshape({batch,
                                                  static_cast<std::int64_t>(seq_len),
                                                  static_cast<std::int64_t>(d_model)});
            x = x + linear_kxh(context, block.attn_out_weight_kxh, block.attn_out_bias);

            y = layer_norm(x, block.ln2_gamma, block.ln2_beta);
            y = linear_kxh(y, block.ff1_weight_kxh, block.ff1_bias);
            if (activation == "relu") {
                y = at::relu(y);
            } else {
                y = at::silu(y);
            }
            x = x + linear_kxh(y, block.ff2_weight_kxh, block.ff2_bias);
        }
        torch::Tensor cls = layer_norm(x.index({torch::indexing::Slice(), 0, torch::indexing::Slice()}), output_ln_gamma, output_ln_beta);
        return cls.contiguous();
    }
    torch::Tensor forward(const torch::Tensor& state_u8) const {
        return linear_kxh(features(state_u8), output_weight_kxh, output_bias);
    }
};


inline void synchronize_if_cuda(const torch::Device& device) {
    if (device.is_cuda()) {
        torch::cuda::synchronize(device.index());
    }
}

} // namespace beam::stream1_libtorch
