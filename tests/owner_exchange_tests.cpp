#include "../src/owner_exchange.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using beam::OwnerExchangePlan;
using Row = std::vector<std::uint32_t>;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template <class Exception, class F> void rejects(F operation) {
    try { operation(); } catch (const Exception&) { return; }
    throw std::runtime_error("invalid exchange accepted");
}

struct Wave {
    Row send, send_offset, recv, recv_offset;
    explicit Wave(std::uint32_t world)
        : send(world), send_offset(world + 1), recv(world), recv_offset(world + 1) {}
    std::uint32_t load(const OwnerExchangePlan& plan, std::uint64_t index) {
        return plan.wave(index, send.data(), send_offset.data(), recv.data(), recv_offset.data());
    }
};

// Give every record a unique id and emulate the actual send/recv ranges.
// Compare the reconstructed streams with an unsplit source-major exchange.
void exchange(std::uint32_t world, const Row& matrix, std::uint64_t expected_waves) {
    std::vector<Row> packed(world), expected(world), actual(world);
    std::vector<OwnerExchangePlan> plans;
    std::vector<Wave> waves;
    std::uint32_t id = 0;
    for (std::uint32_t src = 0; src < world; ++src) {
        for (std::uint32_t dst = 0; dst < world; ++dst) {
            if (src == dst) continue;
            for (std::uint32_t i = 0; i < matrix[src * world + dst]; ++i) {
                packed[src].push_back(++id);
                expected[dst].push_back(id);
            }
        }
        plans.emplace_back(matrix.data(), world, src, packed[src].size());
        require(plans.back().wave_count() == expected_waves, "ranks disagree on wave count");
        waves.emplace_back(world);
    }
    for (std::uint64_t t = 0; t < expected_waves; ++t) {
        for (std::uint32_t p = 0; p < world; ++p) {
            auto& wave = waves[p];
            const auto received = wave.load(plans[p], t);
            require(received == wave.recv_offset[world] && received <= matrix[p * world + p],
                    "receive slab overflow");
            require(wave.send_offset[world] == packed[p].size(), "wrong packed length");
            require(!wave.send[p] && !wave.recv[p], "unexpected self copy");
        }
        for (std::uint32_t dst = 0; dst < world; ++dst) {
            const auto& in = waves[dst];
            Row slab(in.recv_offset[world]);
            for (std::uint32_t src = 0; src < world; ++src) {
                const auto& out = waves[src];
                require(out.send[dst] == in.recv[src], "unmatched peer calls");
                require(out.send_offset[dst] + out.send[dst] <= packed[src].size(), "send overflow");
                for (std::uint32_t i = 0; i < in.recv[src]; ++i)
                    slab.at(in.recv_offset[src] + i) = packed[src].at(out.send_offset[dst] + i);
            }
            actual[dst].insert(actual[dst].end(), slab.begin(), slab.end());
        }
    }
    for (std::uint32_t p = 0; p < world; ++p) {
        require(plans[p].recv_total() == expected[p].size(), "incorrect receive total");
        require(actual[p] == expected[p], "lost, duplicated or reordered records");
    }
    rejects<std::out_of_range>([&] { waves.front().load(plans.front(), expected_waves); });
}

void wide_prefixes() {
    constexpr std::uint32_t world = 128;
    Row matrix(world * world);
    for (std::uint32_t p = 0; p < world; ++p) matrix[p * world + p] = 1;
    matrix[1] = matrix[world + 1] = UINT32_MAX;
    for (std::uint32_t src = 2; src < world; ++src) matrix[src * world] = UINT32_MAX;
    const OwnerExchangePlan first(matrix.data(), world, 0, UINT32_MAX);
    const OwnerExchangePlan last(matrix.data(), world, world - 1, UINT32_MAX);
    const auto total = std::uint64_t{world - 2} * UINT32_MAX;
    require(first.wave_count() == total && first.recv_total() == total, "truncated incoming prefix");
    Wave wave(world);
    wave.load(first, 0);
    require(wave.send[1] == UINT32_MAX, "maximum single send truncated");
    wave.load(first, (1ULL << 32) + 2);
    require(wave.send[1] == 0, "large wave index reactivated completed destination");
    require(wave.load(first, total - 1) == 1 && wave.recv.back() == 1, "missing final record");
    wave.load(last, total - 1);
    require(wave.send[0] == 1 && wave.send_offset[0] == UINT32_MAX - 1, "bad late send offset");
}
} // namespace

int main() {
    try {
        exchange(2, {8, 8, 0, 8}, 1);
        exchange(3, {1, 0, 0, 0, 2, 0, 0, 0, 3}, 0);
        exchange(4, {2, 5, 0, 2,
                     1, 3, 0, 4,
                     0, 0, 1, 0,
                     4, 2, 0, 5}, 3);
        exchange(4, {4, 0, 0, 4,
                     0, 4, 0, 4,
                     0, 0, 4, 4,
                     0, 0, 0, 4}, 3);
        wide_prefixes();
        const std::array<std::uint32_t, 9> matrix{1, 1, UINT32_MAX, 0, 2, 0, 0, 0, 3};
        rejects<std::invalid_argument>([&] { OwnerExchangePlan(matrix.data(), 129, 0, 1); });
        rejects<std::invalid_argument>([&] { OwnerExchangePlan(matrix.data(), 2, 2, 1); });
        rejects<std::overflow_error>([&] { OwnerExchangePlan(matrix.data(), 3, 1, 1); });
        const std::uint32_t row[] = {1, 2, 0, 1};
        rejects<std::overflow_error>([&] { OwnerExchangePlan(row, 2, 0, 1); });
        rejects<std::invalid_argument>([&] { OwnerExchangePlan(row + 2, 1, 0, 1); });
        std::cout << "owner_exchange_tests=pass\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
