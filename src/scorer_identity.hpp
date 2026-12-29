#pragma once

#include "../third_party/picosha2/picosha2.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace beam::scorer {

enum class Mode : std::uint64_t { model, uniform, invalid };
inline Mode mode(const char* value) {
    if (!value || std::strcmp(value, "model") == 0) return Mode::model;
    return std::strcmp(value, "uniform") == 0 ? Mode::uniform : Mode::invalid;
}

// Intersect only implementations that are supported and allowed by the
// explicit request. Follow the existing ensemble ABI (all heads must
// work, including aligned GemmAligned built for SM80). The unaligned
// head alone is not a capability test for the complete model.
enum Readout : std::uint64_t { torch_only = 1, cutlass_only = 2, either = torch_only | cutlass_only };
inline std::uint64_t readouts(int major, const char* pin) {
    const auto supported = major >= 8 ? either : torch_only;
    if (!pin) return supported;
    if (std::strcmp(pin, "libtorch") == 0) return torch_only;
    if (std::strcmp(pin, "cutlass") == 0) return supported & cutlass_only;
    return 0;
}
inline bool use_cutlass(std::uint64_t common) {
    if (!common) throw std::runtime_error("no common allowed ensemble readout among ranks");
    return (common & cutlass_only) != 0;
}

template<class Bytes>
std::string digest(const Bytes& bytes) {
    picosha2::hash256_one_by_one hash;
    const auto* data = reinterpret_cast<const unsigned char*>(bytes.data());
    // Use the same bounded scratch as the public MLP artifact binding.
    constexpr std::size_t chunk = 64 * 1024;
    for (std::size_t i = 0; i < bytes.size();) {
        const auto n = std::min(chunk, bytes.size() - i);
        hash.process(data + i, data + i + n);
        i += n;
    }
    hash.finish();
    return picosha2::get_hash_hex_string(hash);
}

inline std::string float_bits(float v) {
    std::uint32_t u{};
    static_assert(sizeof(v) == sizeof(u));
    std::memcpy(&u, &v, sizeof(u));
    return std::to_string(u);
}

// Named fields remove argument-evaluation order. Use explicit indices for
// ordered heads. Local directories, devices and stream handles never enter.
class Fields {
    bool enabled_;
    std::map<std::string, std::string> entries_;
public:
    explicit Fields(bool enabled) : enabled_(enabled) {}
    bool enabled() const { return enabled_; }
    void put(const std::string& role, const std::string& value) {
        if (enabled_ && !entries_.emplace(role, value).second)
            throw std::logic_error("duplicate scorer identity field " + role);
    }
    template<class... Args>
    void shape(const std::string& role, Args... args) {
        if (enabled_) put(role, ((std::to_string(static_cast<std::int64_t>(args)) + ",") + ...));
    }
    void head(std::size_t index, const std::string& family, float coefficient,
              std::uint32_t outputs, const std::string& model) {
        if (!enabled_) return;
        if (model.empty()) throw std::logic_error("missing loaded ensemble member");
        const auto prefix = "head/" + std::to_string(index) + "/";
        put(prefix + "family", family);
        put(prefix + "coefficient", float_bits(coefficient));
        shape(prefix + "outputs", outputs);
        put(prefix + "model", model);
    }
    std::string finish() const {
        if (!enabled_) return {};
        if (entries_.empty()) throw std::logic_error("missing loaded scorer fields");
        std::string packed("beam-loaded-scorer-v1/");
        for (const auto& [key, value] : entries_) {
            packed += std::to_string(key.size()) + ":" + key;
            packed += std::to_string(value.size()) + ":" + value;
        }
        return digest(packed);
    }
};

using Packet = std::array<std::uint64_t, 1 + 64 / sizeof(std::uint64_t)>;
inline Packet packet(Mode selected, const std::string& loaded) {
    Packet row{};
    row[0] = static_cast<std::uint64_t>(selected);
    if (selected == Mode::uniform) return row;
    if (selected != Mode::model || loaded.size() != 64 ||
        loaded.find_first_not_of("0123456789abcdef") != std::string::npos)
        throw std::runtime_error("missing loaded scorer identity");
    std::memcpy(row.data()+1, loaded.data(), loaded.size());
    return row;
}

template<class Votes>
void agree(const Votes& votes, Mode selected, const std::string& loaded) {
    const auto local = packet(selected, loaded);
    for (const auto& row : votes.gather(local))
        if (row != local) throw std::runtime_error("cluster ranks disagree on the loaded scorer");
}

} // namespace beam::scorer
