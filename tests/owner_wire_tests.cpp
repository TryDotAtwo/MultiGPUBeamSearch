#include "owner_exchange.hpp"
#include "owner_wire.hpp"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace beam;

void require(bool ok) {
    if (!ok) throw std::runtime_error("owner metadata round trip failed");
}

int main() {
    static_assert(sizeof(owner_wire::Record) == 24);
    CandidateMeta value{{UINT64_MAX, 0x8000000000000001ULL}, UINT32_MAX, SCORE_MAX_KEY, 0};
    require(owner_wire::fits(value));
    auto invalid = value;
    ++invalid.parent_idx;
    require(!owner_wire::fits(invalid));
    invalid = value;
    invalid.score_key = owner_wire::score_sentinel;
    require(!owner_wire::fits(invalid));
    std::uint64_t checked = 0;
    for (unsigned world : {2U, 3U, 4U, 8U, 31U, 128U}) {
        std::vector<unsigned> matrix(world * world, 0);
        for (unsigned src = 0; src < world; ++src) {
            matrix[src * world + src] = 1 + src % 7;
            // Collide several senders at each receiver. Include repeated
            // offsets, wide empty gaps and records straddling waves.
            matrix[src * world + (src == 0 ? world - 1 : 0)] = 2 + src % 9;
        }
        for (unsigned dst = 0; dst < world; ++dst) {
            OwnerExchangePlan plan(matrix.data(), world, dst, 10);
            std::vector<unsigned> sc(world), so(world + 1), rc(world), ro(world + 1);
            for (std::uint64_t wave = 0; wave < plan.wave_count(); ++wave) {
                plan.wave(wave, sc.data(), so.data(), rc.data(), ro.data());
                for (unsigned src = 0; src < world; ++src) {
                    for (unsigned i = ro[src]; i < ro[src + 1]; ++i) {
                        const auto sender = owner_wire::source(ro.data(), i, world, dst);
                        require(sender == src);
                        for (auto key : {0U, SCORE_MAX_KEY, UINT32_MAX}) {
                            value.score_key = key;
                            value.route_packed = (src << 16) | (dst << 8) | 254U;
                            const auto decoded = owner_wire::unpack(owner_wire::pack(value), sender, dst);
                            require(decoded.hash.lo == value.hash.lo && decoded.hash.hi == value.hash.hi &&
                                    decoded.route_packed == value.route_packed &&
                                    decoded.parent_idx == value.parent_idx && decoded.score_key == key);
                            ++checked;
                        }
                    }
                }
            }
        }
    }
    std::cout << "wire_roundtrips=" << checked << " wire_bytes=" << sizeof(owner_wire::Record) << '\n';
}
