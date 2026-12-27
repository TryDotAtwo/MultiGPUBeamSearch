#pragma once

#include "cuda_check.hpp"

namespace beam {

// Keep ownership on the initiating stream. An exception from a layer must
// end capture before the runner releases its streams or reuses the context.
class Stream1Capture {
    cudaStream_t stream_;
    bool active_ = true;

public:
    Stream1Capture(cudaStream_t stream, cudaStreamCaptureMode mode) : stream_(stream) {
        BEAM_CUDA_CHECK(cudaStreamBeginCapture(stream_, mode));
    }
    Stream1Capture(const Stream1Capture&) = delete;
    Stream1Capture& operator=(const Stream1Capture&) = delete;

    void instantiate(cudaGraph_t& graph, cudaGraphExec_t& exec) {
        active_ = false;
        BEAM_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
        BEAM_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    }

    ~Stream1Capture() noexcept {
        if (!active_) return;
        // Invalidated or unjoined captures can themselves return an error.
        // Preserve the original exception and never launch a partial graph.
        cudaGraph_t discarded = nullptr;
        if (cudaStreamEndCapture(stream_, &discarded) == cudaSuccess && discarded)
            (void)cudaGraphDestroy(discarded);
    }
};

} // namespace beam
