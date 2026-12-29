#include "../tools/history/host_admission.hpp"

#include <iostream>
#include <stdexcept>
#include <type_traits>

int main() {
    using namespace beam::host_memory;
    using beam::history_host::Mode;
    const auto check = [](bool ok) {
        if (!ok) throw std::runtime_error("wrong rank demand or RAM admission");
    };
    // private limits refer to this test file, which has a real file ID;
    // all ranks on kernel A also share the enclosing node budget.
    const Limit leaf{__FILE__, 409};
    const auto key = controller(leaf);
    check(key != Identity{});
    const Identity a{111, 2}, b{222, 1};
    const RankHistory compact{Mode::Disk, 2, true, false, 0, 9};
    const RankHistory wide{Mode::Disk, 1, false, false, 0, 8};
    HistoryCohort cohort{{3, 0, 2, 0}, {{a, {key}, compact}, {b, {key}, wide}, {a, {}, wide}}};
    // 2 * (4 + 16) * 10 = 400 for this rank, (32 + 16) * 10 = 480
    // for the other local rank. Explicit headroom is a shared floor.
    const auto result = [&](std::uint64_t host, std::uint64_t group) {
        return cohort.check(10, 3, {Limit{{}, host}, Limit{leaf.file, group}});
    };
    const auto exact = result(889, 409);
    check(exact.fits && exact.rank_required == 400 && exact.rank_pinned == 80 &&
          exact.rank_staging == 320 && exact.smallest_slack == 0);
    check(!result(888, 409).fits && !result(889, 408).fits);
    cohort.members[2].controllers = {key};
    check(!result(889, 409).fits && result(889, 889).fits);
    cohort.members[2].controllers.clear();
    cohort.members[0].kernel = {};
    check(!result(889, 409).fits && result(889, 889).fits);
    // Single worker, repeated observation with tighter live room.
    const auto one = HistoryCohort::agree({1, 0, 1, 0}, compact, {Limit{{}, 489}},
        [](const auto& row) { return std::vector<std::decay_t<decltype(row)>>{row}; });
    check(one.check(12, 3, {Limit{{}, 489}}).fits);
    check(!one.check(12, 3, {Limit{{}, 488}}).fits);
    std::cout << "history_host_admission_test=pass\n";
}
