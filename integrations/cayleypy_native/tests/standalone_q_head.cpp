// Compile against the installed LibTorch. No CUDA device is needed to
// exercise the actual manifest loader, parent projection and Q readout.
#include "stream1_mlp_libtorch_backend.hpp"

using namespace beam::stream1_libtorch;

static void save(const fs::path& path, const std::string& layer, const torch::Tensor& data) {
    auto values = data.to(torch::kFloat16).contiguous();
    std::ofstream out(path / (layer + ".fp16"), std::ios::binary);
    out.write(static_cast<const char*>(values.data_ptr()), values.nbytes());
    TORCH_CHECK(out);
}

int main(int argc, char** argv) {
    TORCH_CHECK(argc == 2);
    const fs::path path(argv[1]);
    fs::create_directories(path);
    std::ofstream(path / "manifest.json") << R"({
        "state_len":4, "num_classes":4, "hidden1":8, "hidden2":8,
        "residual_count":1, "output_dim":3, "dtype":"fp16"
    })";
    save(path, "input_weight_hxk", torch::eye(16, 8));
    save(path, "input_bias", torch::zeros({8}));
    save(path, "hidden_weight_hxk", torch::eye(8));
    save(path, "hidden_bias", torch::zeros({8}));
    for (const auto* layer : {"residual0_fc1", "residual0_fc2"}) {
        save(path, std::string(layer) + "_weight_hxk", torch::zeros({8, 8}));
        save(path, std::string(layer) + "_bias", torch::zeros({8}));
    }
    auto output = torch::zeros({8, 3});
    output[0].copy_(torch::tensor({1., 2., 3.}));
    output[1].copy_(torch::tensor({3., 1., 2.}));
    save(path, "output_weight_hxk", output);
    save(path, "output_bias", torch::zeros({3}));
    const MlpLibTorch model(path, torch::Device(torch::kCPU));
    const auto parents = torch::tensor({{0, 1, 2, 3}, {1, 0, 2, 3}}, torch::kUInt8);
    const auto actual = score_keys(model.forward(parents));
    const auto expected = torch::tensor({{1024, 2048, 3072}, {3072, 1024, 2048}}, torch::kInt64);
    TORCH_CHECK(actual.equal(expected), "wrong Q key or move order: ", actual);
    std::cout << "LibTorch CPU: 2 parents x 3 moves, all keys match\n";
}
