#pragma once

#include "frontier_reuse.cuh"
#include "frontier_slots.cuh"

namespace beam::ordinal {

using u32 = std::uint32_t;

struct Usage {
    u32 free;
    u32 parked;
    u32 error;
};

struct Stack {
    u32* slots;
    u32 capacity;
    Usage* usage;
};

// Both ranks know the packet order. The request needs only the parent
// ordinal and move, and even the move can be omitted when counting uses.
static __global__ void pack(const void* history, HistoryBackpointerLayout layout,
    const u32* indices, u32 count, u32 base, HistoryBackpointerLayout wire,
    void* requests, u32* targets) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const u32 target = indices[i];
    const auto entry = layout.load(history, target);
    if (!targets) {
        static_cast<u32*>(requests)[base + i] = static_cast<u32>(entry.parent_idx);
        return;
    }
    CandidateMeta meta{};
    meta.parent_idx = entry.parent_idx;
    meta.route_packed = entry.route_packed & 0xffU;
    wire.store(requests, base + i, meta);
    targets[base + i] = target;
}

static __global__ void count_uses(const u32* requests, u32 count, u32 old_count,
                                  u32* uses, Usage* usage) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto parent = requests[i];
    // Each parent generated at most one candidate per move.
    if (parent >= old_count || atomicAdd(uses + parent, 1U) >= MOVE_COUNT)
        atomicExch(&usage->error, 1U);
}

static __global__ void build(FrontierReuseParents parents, const std::uint8_t* generators,
    const void* requests, HistoryBackpointerLayout wire, u32 count, FinalResponse* responses,
    Usage* usage) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto item = wire.load(requests, i);
    if (item.parent_idx >= parents.count || item.route_packed >= MOVE_COUNT) {
        atomicExch(&usage->error, 1U);
        responses[i] = {};
        return;
    }
    const auto parent = static_cast<u32>(item.parent_idx);
    const auto physical = parents.logical_to_physical ? parents.logical_to_physical[parent] : parent;
    responses[i] = apply_final_move_device(parents.states[physical],
        static_cast<std::uint8_t>(item.route_packed), generators);
}

// This is a separate launch after build. A last atomic decrement alone
// does not order another thread's read of the old 128-byte state.
static __global__ void retire(const void* requests, HistoryBackpointerLayout wire,
    u32 count, u32 old_count, u32* uses, const u32* old_map, Stack stack) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    u32 parent = 0;
    bool release = false;
    if (i < count) {
        parent = requests ? static_cast<u32>(wire.load(requests, i).parent_idx) : i;
        if (parent >= old_count) {
            atomicExch(&stack.usage->error, 1U);
        } else if (requests) {
            const u32 before = atomicSub(uses + parent, 1U);
            if (!before) atomicExch(&stack.usage->error, 1U);
            release = before == 1U;
        } else {
            release = uses[parent] == 0;
        }
    }
    const u32 lanes = __ballot_sync(0xffffffffU, release);
    if (!release) return;
    const u32 lane = threadIdx.x & 31U;
    const int first = __ffs(lanes) - 1;
    const u32 base = lane == static_cast<u32>(first)
        ? atomicAdd(&stack.usage->free, static_cast<u32>(__popc(lanes))) : 0U;
    const u32 index = __shfl_sync(lanes, base, first) + __popc(lanes & ((1U << lane) - 1U));
    if (index >= stack.capacity) {
        atomicExch(&stack.usage->error, 1U);
        return;
    }
    stack.slots[index] = old_map ? old_map[parent] : parent;
}

static __global__ void put(const FinalResponse* responses, const u32* targets, u32 count,
                           Stack stack, State128* states, u32* next_map,
                           State128* staging, u32 capacity) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto available = stack.usage->free;
    if (available > stack.capacity) {
        atomicExch(&stack.usage->error, 1U);
        return;
    }
    auto child = responses[i];
    if (i < available) {
        const auto physical = stack.slots[available - i - 1U];
        clear_state_padding_device(child);
        states[physical] = child;
        next_map[targets[i]] = physical;
    } else if (stack.usage->parked <= capacity && i - available < capacity - stack.usage->parked) {
        final_response_set_target_local_idx_device(child, targets[i]);
        staging[stack.usage->parked + (i - available)] = child;
    } else {
        atomicExch(&stack.usage->error, 1U);
    }
}

// Leave the free and spill prefixes immutable for every block of put().
static __global__ void commit(Usage* usage, u32 count) {
    const auto taken = count < usage->free ? count : usage->free;
    usage->free -= taken;
    usage->parked += count - taken;
}

} // namespace beam::ordinal
