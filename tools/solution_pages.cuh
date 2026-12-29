// Included next to the runner's SolvedSnapshot definition.
// Finish copying each page before the scratch is reused by reconstruction
// or a collective. Keep only host values between scans.
struct SolvedPages {
    const SolvedSnapshotHeader header;
    const Stream2SolvedBuffers& original;
    const StaticMemoryPlan& plan;
    const StaticDeviceMemory& memory;
    const DispatcherDeviceTables& tables;
    cudaStream_t stream;
    std::uint64_t dispatched;
    std::uint32_t rank;
    std::uint32_t depth;

    template <class Emit>
    std::uint64_t visit(Emit&& emit) const {
        if (!header.found) return 0;
        SolvedSnapshot page;
        page.found = true;
        std::uint64_t total = 0;
        const auto consume = [&](const Stream2SolvedBuffers& src, std::uint32_t count) {
            if (count > src.solved_result_capacity)
                throw std::logic_error("solution list exceeds its page");
            for (std::uint64_t base = 0; base < count;) {
                const auto n = std::min<std::uint64_t>(SOLVE_GATHER_MAX_RECORDS, count - base);
                page.meta.resize(n);
                page.depth.resize(n);
                page.suffix.resize(n);
                page.count = n;
                BEAM_CUDA_CHECK(cudaMemcpyAsync(page.meta.data(), src.solved_meta_list + base,
                    n * sizeof(CandidateMeta), cudaMemcpyDeviceToHost, stream));
                BEAM_CUDA_CHECK(cudaMemcpyAsync(page.depth.data(), src.solved_depth_list + base,
                    n * sizeof(std::uint32_t), cudaMemcpyDeviceToHost, stream));
                BEAM_CUDA_CHECK(cudaMemcpyAsync(page.suffix.data(), src.solved_suffix_list + base,
                    n * sizeof(std::uint32_t), cudaMemcpyDeviceToHost, stream));
                BEAM_CUDA_CHECK(cudaStreamSynchronize(stream));
                emit(page);
                total += n;
                base += n;
            }
        };
        if (header.overflow == 0U) {
            consume(original, header.count);
            return total;
        }

        // Revisit the issued prefix, including the jobs in flight at
        // stop. Each candidate yields at most one hit. No inference,
        // expansion, communication or advancement of the beam is needed.
        const auto& tmp = memory.streams;
        const auto candidates = std::min(plan.stream3_count, plan.hash_ring_count);
        const auto step = candidates / MOVE_COUNT;
        if (step == 0 || candidates > std::numeric_limits<int>::max() ||
            dispatched > plan.frontier_states)
            throw std::logic_error("invalid solved recovery extent");
        auto out = original;
        out.solved_flag = tmp.stream3_keep_flags;
        out.solved_count = tmp.stream3_block_counts;
        out.solved_overflow = tmp.stream3_block_offsets;
        out.stop_flag = tmp.stream3_owner;
        out.stop_on_found = 0;
        out.solved_meta_list = tmp.stream3_partition_val_a;
        out.solved_depth_list = tmp.stream3_partition_key_a;
        out.solved_suffix_list = tmp.stream3_partition_key_b;
        out.solved_result_capacity = static_cast<std::uint32_t>(candidates);
        for (std::uint64_t first = 0; first < dispatched; first += step) {
            const auto rows = static_cast<std::uint32_t>(std::min(step, dispatched - first));
            BEAM_CUDA_CHECK(cudaMemcpyAsync(tmp.parent_base, &first, sizeof(first),
                cudaMemcpyHostToDevice, stream));
            BEAM_CUDA_CHECK(cudaMemcpyAsync(tmp.count, &rows, sizeof(rows),
                cudaMemcpyHostToDevice, stream));
            for (auto* word : {out.solved_flag, out.solved_count, out.solved_overflow})
                BEAM_CUDA_CHECK(cudaMemsetAsync(word, 0, sizeof(*word), stream));
            stream2_hash_goal_cuda(memory.current_frontier_states, tmp.parent_base, tmp.count,
                tables.generators, tables.central_state, tables.zobrist, tmp.hash_ring,
                0, 0, rows, depth, rank, out, stream, memory.frontier_logical_to_physical);
            BEAM_CUDA_CHECK(cudaGetLastError());
            std::uint32_t hits = 0;
            BEAM_CUDA_CHECK(cudaMemcpyAsync(&hits, out.solved_count, sizeof(hits),
                cudaMemcpyDeviceToHost, stream));
            BEAM_CUDA_CHECK(cudaStreamSynchronize(stream));
            if (hits > rows * MOVE_COUNT)
                throw std::logic_error("more solutions than examined candidates");
            consume(out, hits);
        }
        if (std::min<std::uint64_t>(total, UINT32_MAX) != header.count)
            throw std::runtime_error("recovered and captured solution counts disagree");
        std::cout << "solved_recovery=1 depth_index=" << depth - 1U
                  << " rank=" << rank << " hits=" << total
                  << " parents=" << dispatched << " page_parents=" << step << '\n';
        return total;
    }
};
