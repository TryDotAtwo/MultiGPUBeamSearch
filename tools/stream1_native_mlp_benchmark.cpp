// Actual native Stream1 timing, with an independent LibTorch FP16/BF16 oracle.
#include "stream1_weight_io.hpp"
#include "../cuda/stream1_capture.hpp"
#include <exception>
#include <iostream>
#include "stream1_mlp_libtorch_backend.hpp"
#include "../third_party/nlohmann/json.hpp"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include "stream1_mlp_probe_session.hpp"
#include "scorer_key_check.hpp"

int main(int argc, char** argv) try {
    const bool session=argc==6 && std::string(argv[5])=="--session";
    if(argc!=5 && !session)throw std::runtime_error("usage: native-mlp-benchmark input-dir batch parents device [--session]");
    const unsigned capacity=std::stoul(argv[2]),parents=std::stoul(argv[3]);
    const int device=std::stoi(argv[4]);
    if(!capacity||capacity>parents)throw std::runtime_error("invalid native benchmark workload");
    c10::cuda::CUDAGuard guard(device);c10::InferenceMode inference;
    cudaStream_t stream;BEAM_CUDA_CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    c10::cuda::CUDAStreamGuard stream_guard(c10::cuda::getStreamFromExternal(stream,device));
    auto spec=nlohmann::json::parse(beam::stream1_libtorch::read_text_exact(
        std::filesystem::path(argv[1])/"calibration.json"));
    auto directory=std::filesystem::path(spec.at("weights_dir").get<std::string>());
    auto host_weights=beam::stream1_weights::load_stream1_weights(directory);
    const auto& model=host_weights.model;
    if(model.backend!=beam::STREAM1_BACKEND_MLP)throw std::runtime_error("native probe requires MLP");
    auto weights=beam::stream1_weights::upload_weights(host_weights);
    const beam::Stream1NetworkView initial_network{
        weights.input_weight,weights.input_bias,weights.input_ln_gamma,weights.input_ln_beta,
        weights.hidden_weight,weights.hidden_bias,weights.hidden_ln_gamma,weights.hidden_ln_beta,
        weights.residual_fc1_weight.data(),weights.residual_fc1_bias.data(),
        weights.residual_fc1_ln_gamma.data(),weights.residual_fc1_ln_beta.data(),
        weights.residual_fc2_weight.data(),weights.residual_fc2_bias.data(),
        weights.residual_fc2_ln_gamma.data(),weights.residual_fc2_ln_beta.data(),
        weights.output_weight,weights.output_bias,beam::stream1_weights::network_dims(model)};
    auto options=torch::TensorOptions().device(torch::kCUDA,device).dtype(torch::kUInt8);
    std::vector<std::uint8_t> moves(beam::MOVE_COUNT*beam::STATE_STORAGE_LEN,0);
    const auto& generators=spec.at("generators");
    if(generators.size()!=beam::MOVE_COUNT)throw std::runtime_error("invalid move count");
    for(unsigned i=0;i<beam::MOVE_COUNT;++i){
        if(generators[i].size()!=beam::STATE_LEN)throw std::runtime_error("invalid generator shape");
        for(unsigned j=0;j<beam::STATE_STORAGE_LEN;++j)
            moves[i*beam::STATE_STORAGE_LEN+j]=j<beam::STATE_LEN?generators[i][j].get<std::uint8_t>():j;
    }
    auto indices=torch::from_blob(moves.data(),{beam::MOVE_COUNT,beam::STATE_STORAGE_LEN},options.device(torch::kCPU)).to(options.device());
    beam::stream1_libtorch::MlpLibTorch oracle(directory,torch::Device(torch::kCUDA,device));
    beam::calibration::measure_mlp(session,capacity,parents,device,[&](unsigned batch) {
        if(session) {
            // Previous sizes must not reserve space against this candidate.
            BEAM_CUDA_CHECK(cudaStreamSynchronize(stream));
            c10::cuda::CUDACachingAllocator::emptyCache();
            c10::cuda::CUDACachingAllocator::resetPeakStats(device);
        }
        auto network=initial_network;
        auto allocation=beam::stream1_weights::alloc_stream1_scratch(model,batch,1);
        beam::Stream1CutlassScratch scratch{allocation.hidden1,allocation.hidden2,
            allocation.residual,allocation.output};
        std::vector<std::uint8_t> host(batch*beam::STATE_STORAGE_LEN,0);
        const auto& samples=spec.at("calibration_states");
        if(!samples.is_array()||samples.empty())throw std::runtime_error("missing legal states");
        for(unsigned row=0;row<batch;++row){
            const auto& sample=samples[row%samples.size()];
            if(sample.size()!=beam::STATE_LEN)throw std::runtime_error("invalid sample shape");
            for(unsigned j=0;j<beam::STATE_LEN;++j)host[row*beam::STATE_STORAGE_LEN+j]=sample[j].get<std::uint8_t>();
        }
        auto states=torch::from_blob(host.data(),{batch,beam::STATE_STORAGE_LEN},options.device(torch::kCPU)).to(options.device());
        auto keys=torch::empty({batch,beam::MOVE_COUNT},options.dtype(torch::kInt32));
        auto base=torch::zeros({1},options.dtype(torch::kInt64));
        auto count=torch::full({1},batch,options.dtype(torch::kInt32));
        unsigned current_count=batch;
        auto run=[&](unsigned n){
            if(n!=current_count){count.fill_(n);current_count=n;}
            beam::stream1_inference_cutlass_cuda(reinterpret_cast<beam::State128*>(states.data_ptr<std::uint8_t>()),
                reinterpret_cast<std::uint64_t*>(base.data_ptr<std::int64_t>()),
                reinterpret_cast<std::uint32_t*>(count.data_ptr<int>()),indices.data_ptr<std::uint8_t>(),
                network,scratch,reinterpret_cast<std::uint32_t*>(keys.data_ptr<int>()),batch,stream);
        };
        run(batch);BEAM_CUDA_CHECK(cudaStreamSynchronize(stream));
        // Preserve the existing native scalar-child scoring convention. This is
        // not part of the model forward pass and must be explicit in the receipt.
        const float score_offset=model.output_dim==1?beam::STREAM1_SINGLE_OUTPUT_SCORE_OFFSET:0.f;
        // Keep the admitted, unfused score ring. Compare the replay of the
        // selected projection to all its keys, including any repeated states.
        const auto reference_keys=keys.cpu();
        // The independent backbone has different reduction arithmetic.
        // Report its distance on the distinct input prefix separately.
        const auto witnesses=static_cast<unsigned>(std::min<std::size_t>(samples.size(),batch));
        auto compare_backbone=[&](unsigned offset,unsigned n) {
            auto rows=states.narrow(0,offset,n);
            auto oracle_states=model.output_dim==1?beam::stream1_libtorch::scalar_children(rows,
                indices.data_ptr<std::uint8_t>(),beam::MOVE_COUNT,beam::STATE_LEN,beam::STATE_STORAGE_LEN):rows;
            auto reference=oracle.forward(oracle_states).to(torch::kFloat32).reshape({n,beam::MOVE_COUNT});
            reference.add_(score_offset);
            if(!torch::isfinite(reference).all().item<bool>())throw std::runtime_error("nonfinite independent backbone oracle");
            auto expected=torch::round(torch::clamp(reference,0.,beam::SCORE_MAX_Q)*beam::SCORE_SCALE).to(torch::kInt32);
            return (keys.narrow(0,offset,n).to(torch::kInt64)-expected.to(torch::kInt64)).abs().max().item<std::int64_t>();
        };
        std::int64_t error=0;
        unsigned oracle_chunk=witnesses;
        for(unsigned offset=0;offset<witnesses;) {
            const unsigned n=std::min(oracle_chunk,witnesses-offset);
            try {
                error=std::max(error,compare_backbone(offset,n));
                offset+=n;
            } catch(const c10::OutOfMemoryError&) {
                if(n==1)throw;
                // Preserve coverage when the independent dense reference
                // needs more scratch per row than the folded projection.
                oracle_chunk=n/2;
                c10::cuda::CUDACachingAllocator::emptyCache();
            }
        }
        cudaEvent_t begin,end;BEAM_CUDA_CHECK(cudaEventCreate(&begin));BEAM_CUDA_CHECK(cudaEventCreate(&end));
        nlohmann::json projection=nullptr;
        constexpr unsigned graph_warmups=1;  // One complete replay before CUDA event timing.
        const auto rows=beam::folded_rows_per_block(network.dims.hidden1,true);
        if(rows>1 && (batch>1 || (model.output_dim==1 && beam::MOVE_COUNT>1))) {
            // Compare both input projections on the same
            // resident states, preloaded kernels and scratch. The timed
            // full passes below run only the resulting graph, including tails.
            beam::stream1_load_packed_projection();
            cudaEvent_t split;
            BEAM_CUDA_CHECK(cudaEventCreate(&split));
            auto project=[&](bool packed) {
                network.pack_folded_rows=packed;
                beam::stream1_project_input_cuda(
                    reinterpret_cast<beam::State128*>(states.data_ptr<std::uint8_t>()),
                    reinterpret_cast<std::uint64_t*>(base.data_ptr<std::int64_t>()),
                    reinterpret_cast<std::uint32_t*>(count.data_ptr<int>()),
                    indices.data_ptr<std::uint8_t>(),network,scratch.hidden1,batch,stream,nullptr);
                BEAM_CUDA_CHECK(cudaGetLastError());
            };
            BEAM_CUDA_CHECK(cudaEventRecord(begin,stream));
            project(true);
            BEAM_CUDA_CHECK(cudaEventRecord(split,stream));
            project(false);
            BEAM_CUDA_CHECK(cudaEventRecord(end,stream));
            BEAM_CUDA_CHECK(cudaEventSynchronize(end));
            float packed_ms=0.f, reference_ms=0.f;
            BEAM_CUDA_CHECK(cudaEventElapsedTime(&packed_ms,begin,split));
            BEAM_CUDA_CHECK(cudaEventElapsedTime(&reference_ms,split,end));
            BEAM_CUDA_CHECK(cudaEventDestroy(split));
            network.pack_folded_rows=packed_ms>0.f && packed_ms<reference_ms;
            projection={{"packed_ms",packed_ms},{"reference_ms",reference_ms},
                        {"packed",network.pack_folded_rows},{"candidate_rows",rows}};
        }
        cudaGraph_t graph;cudaGraphExec_t executable;
        BEAM_CUDA_CHECK(cudaStreamSynchronize(stream));
        beam::Stream1Capture capture(stream,cudaStreamCaptureModeGlobal);
        run(batch);
        capture.instantiate(graph,executable);
        auto replay=[&](unsigned n){
            if(n!=current_count){count.fill_(n);current_count=n;}
            BEAM_CUDA_CHECK(cudaGraphLaunch(executable,stream));
        };
        keys.fill_(-1);
        for(unsigned i=0;i<graph_warmups;++i)replay(batch);
        BEAM_CUDA_CHECK(cudaStreamSynchronize(stream));
        beam::calibration::require_same_keys(reference_keys,keys);
        if (parents%batch) {
            const auto tail=parents%batch;
            // Poison the output so stale keys cannot validate an omitted tail.
            keys.fill_(-1);
            replay(tail);
            beam::calibration::require_same_keys(reference_keys.narrow(0,0,tail),keys.narrow(0,0,tail));
        }
        nlohmann::json seconds=nlohmann::json::array();
        for(unsigned repeat=0;repeat<beam::calibration::timing_range_size;++repeat){
            BEAM_CUDA_CHECK(cudaEventRecord(begin,stream));
            for(unsigned offset=0;offset<parents;offset+=batch)replay(std::min(batch,parents-offset));
            BEAM_CUDA_CHECK(cudaEventRecord(end,stream));BEAM_CUDA_CHECK(cudaEventSynchronize(end));
            float ms;BEAM_CUDA_CHECK(cudaEventElapsedTime(&ms,begin,end));seconds.push_back(ms/1000.);
        }
        beam::calibration::capture_mlp_keys(argv[1],device,batch,keys);
        beam::calibration::capture_comparison(argv[1],device,batch,keys,replay);
        auto receipt=nlohmann::json({{"batch",batch},{"parents",parents},{"device",device},
            {"seconds",seconds},{"correctness_passed",true},{"numeric_error",0},
            {"backbone_oracle_max_key_error",error},{"torch_reserved_peak_bytes",0},
            {"native_scalar_score_offset",score_offset},{"folded_input",projection},
            {"graph_warmups",graph_warmups},
            {"model_count",1},{"executor","native_cuda_graph"},{"oracle_parent_chunk",oracle_chunk},
            {"oracle_parents",witnesses},{"sample_protocol",beam::calibration::timing_protocol},{"repeats",beam::calibration::timing_range_size},
            {"key_protocol","scorer-keys-v1"},
            {"score_input","graph_states"}});
        BEAM_CUDA_CHECK(cudaGraphExecDestroy(executable));BEAM_CUDA_CHECK(cudaGraphDestroy(graph));
        beam::stream1_weights::free_stream1_scratch(allocation);
        BEAM_CUDA_CHECK(cudaEventDestroy(begin));BEAM_CUDA_CHECK(cudaEventDestroy(end));
        return receipt;
    });
    beam::stream1_weights::free_weights(weights);
    BEAM_CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
} catch (const std::exception& error) {
    std::cerr << "Stream1 native MLP probe failed: " << error.what() << '\n';
    return 1;
}
