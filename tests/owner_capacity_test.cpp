#include "../src/config.hpp"
#include "../src/startup_footprint.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>

using namespace beam;

static_assert(startup_footprint(1000, 300, 500, 300, 400, 340) == 140);
static_assert(startup_footprint(1000, 300, 500, 50, 400, 300) == 150);
static_assert(startup_footprint(1000, 800, 500, 300, 400, 340) == 0);
static_assert(startup_footprint(1000, 1200, 500, 0, 0, 0) == 0);

// Mirror the two first-fit appends, including every possible local
// contribution and either initial write index. Smaller remote counts
// than the posted credit can only need less space.
static bool accepts(std::uint32_t first, std::uint32_t second,
                    std::uint32_t local, std::uint32_t credit) {
    for (std::uint32_t incoming = 0; incoming <= local; ++incoming) {
        auto a = first, b = second;
        if (incoming <= a) a -= incoming;
        else if (incoming <= b) b -= incoming;
        else return false;
        if (std::max(a, b) < credit) return false;
    }
    return true;
}

int main() {
    RuntimeConfig c;
    c.stream3_batch_candidates = 1024;
    c.global_spill_capacity = 0;
    c.world_size = 1;
    assert(owner_receive_credit(c, 2048) == 0);
    c.world_size = 2;
    assert(owner_receive_credit(c, 2048) == 1024);
    assert(owner_writes_fit(7168 - 5120, 0, 1024, owner_receive_credit(c, 2048)));
    c.global_spill_capacity = 3072;
    assert(owner_receive_credit(c, 2048) == 1024);
    c.world_size = 128;
    assert(owner_receive_credit(c, 2048) == 2048);
    assert(owner_receive_credit(c, 4096) == 3072);
    // Exhaust the small order types around the two-write threshold.
    for (unsigned a = 0; a <= 8; ++a)
        for (unsigned b = 0; b <= a; ++b)
            for (unsigned l = 0; l <= 8; ++l)
                for (unsigned r = 0; r <= 8; ++r)
                    assert(owner_writes_fit(a, b, l, r) ==
                        (accepts(a, b, l, r) && accepts(b, a, l, r)));
}
