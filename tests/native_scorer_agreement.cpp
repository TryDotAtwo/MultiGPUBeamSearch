// Compile for the eight-position fixture in mlp_artifact_binding_cpu.py.
#define BEAM_STREAM1_WEIGHT_IO_MANIFEST_ONLY
#include "stream1_weight_io.hpp"
#include "stream1_mlp_libtorch_backend.hpp"
#include <cassert>
#include <iostream>

namespace sc = beam::scorer;
using namespace beam::stream1_weights;
struct TwoRanks {
    sc::Packet peer;
    auto gather(sc::Packet self) const {
        return std::array<sc::Packet, 2>{self, peer};
    }
};

static bool agrees(const std::string& a, const std::string& b,
                   sc::Mode other = sc::Mode::model) {
    try {
        sc::agree(TwoRanks{sc::packet(other,b)},sc::mode(nullptr),a);
        return true;
    } catch (const std::runtime_error& e) {
        if (std::string(e.what()) != "cluster ranks disagree on the loaded scorer") throw;
        return false;
    }
}

int main(int argc, char** argv) {
    assert(argc == 3);
    const auto modern = sc::readouts(8,nullptr);
    const auto legacy = sc::readouts(7,nullptr);
    assert(sc::use_cutlass(modern & sc::readouts(9,nullptr)));
    assert(!sc::use_cutlass(modern & legacy));
    assert(!sc::use_cutlass(modern & sc::readouts(8,"libtorch")));
    bool no_common = false;
    try { sc::use_cutlass(legacy & sc::readouts(8,"cutlass")); }
    catch (const std::runtime_error&) { no_common = true; }
    assert(no_common);
    const std::string graph(64, 'a');
    const std::filesystem::path a(argv[1]), b(argv[2]);
    const torch::Device cpu(torch::kCPU);
    auto eager = [&](const auto& dir) {
        return beam::stream1_libtorch::MlpLibTorch(dir, cpu, true).loaded_scorer;
    };
    const auto first = load_stream1_weights(a, graph);
    const auto second = load_stream1_weights(b, graph);
    const auto left = eager(a);
    assert(!first.loaded_scorer.empty() && first.verified_mlp_artifact.empty());
    assert(agrees(first.loaded_scorer,second.loaded_scorer));
    assert(agrees(left,eager(b)));
    assert(!agrees(left,left,sc::mode("uniform")));
    assert(sc::mode("model") == sc::mode(nullptr));
    assert(sc::mode("other") == sc::Mode::invalid);

    // Same manifest and finite shape-compatible replacement on rank 1.
    std::fstream tensor(b/"output_bias.fp16",std::ios::binary|std::ios::out|std::ios::in);
    assert(tensor);
    tensor.put('\x01');
    tensor.close();
    const auto changed = load_stream1_weights(b,graph);
    assert(!agrees(first.loaded_scorer,changed.loaded_scorer));
    const auto right = eager(b);
    assert(!agrees(left,right));
    // Both local attestations are valid, but they attest different weights.
    setenv("BEAM_MLP_GRAPH_HASH",graph.c_str(),1);
    auto bound = [&](const auto& dir, const std::string& expected) {
        setenv("BEAM_MLP_ARTIFACT_HASH",expected.c_str(),1);
        auto loaded = load_stream1_weights(dir,graph);
        assert(loaded.loaded_scorer == expected && loaded.verified_mlp_artifact == expected);
        return loaded.loaded_scorer;
    };
    const auto bound_a = bound(a,first.loaded_scorer);
    const auto bound_b = bound(b,changed.loaded_scorer);
    assert(!agrees(bound_a,bound_b));
    auto pair = [&](bool flip, float coefficient) {
        sc::Fields fields(true);
        fields.head(0,"mlp",coefficient,3,flip ? right : left);
        fields.head(1,"mlp",1.f,3,flip ? left : right);
        return fields.finish();
    };
    assert(!agrees(pair(false,1.f),pair(true,1.f)));
    assert(!agrees(pair(false,1.f),pair(false,.5f)));
    std::cout << "SCORER_AGREEMENT_PASS native_and_torch=1 relocated=1 bias_change_rejected=1 "
                 "local_rebinding_rejected=1 mode_change_rejected=1 order_and_coefficients=1\n";
}
