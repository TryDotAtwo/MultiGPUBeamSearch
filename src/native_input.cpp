#include "native_input.hpp"
#include "../third_party/nlohmann/json.hpp"
#include "../third_party/picosha2/picosha2.h"
#include <algorithm>
#include <array>
#include <charconv>
#include <cstring>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string_view>

namespace beam::input {
bool lowercase_sha256(const std::string& value) {
    return value.size() == 64 && std::all_of(value.begin(), value.end(), [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    });
}

std::string loaded_permutation_graph_sha256(const State128& center,
                                           const std::vector<std::uint8_t>& generators) {
    if (generators.size() != static_cast<std::size_t>(MOVE_COUNT) * STATE_STORAGE_LEN)
        throw std::runtime_error("loaded generator buffer size mismatch");
    picosha2::hash256_one_by_one hasher;
    std::array<char, 4096> buffer{};
    std::size_t used = 0;
    const auto flush = [&] {
        hasher.process(buffer.data(), buffer.data() + used);
        used = 0;
    };
    const auto append = [&](std::string_view text) {
        while (!text.empty()) {
            const auto count = std::min(text.size(), buffer.size() - used);
            std::memcpy(buffer.data() + used, text.data(), count);
            used += count;
            text.remove_prefix(count);
            if (used == buffer.size()) flush();
        }
    };
    const auto array = [&](const std::uint8_t* values) {
        append("[");
        for (std::size_t i = 0; i < STATE_LEN; ++i) {
            if (i) append(", ");
            char digits[3];
            const auto result = std::to_chars(digits, digits + sizeof digits,
                                              static_cast<unsigned>(values[i]));
            append(std::string_view(digits, static_cast<std::size_t>(result.ptr - digits)));
        }
        append("]");
    };
    append("{\"central_state\": ");
    array(center.v);
    append(", \"generators\": [");
    for (std::size_t i = 0; i < MOVE_COUNT; ++i) {
        if (i) append(", ");
        array(generators.data() + i * STATE_STORAGE_LEN);
    }
    append("], \"generators_type\": \"PERMUTATION\"}");
    flush();
    hasher.finish();
    return picosha2::get_hash_hex_string(hasher);
}

namespace {
// The legacy packet stored a boolean repair flag here. Both layouts can
// reject a mixed group after the same fixed-width AllGather.
constexpr std::size_t cluster_version_word = 18;
constexpr std::uint64_t cluster_version = 2;
constexpr std::size_t digest_words = 4;

void append_u64(picosha2::hash256_one_by_one& hasher, std::uint64_t value) {
    std::array<std::uint8_t, 8> bytes{};
    for (auto it = bytes.rbegin(); it != bytes.rend(); ++it) {
        *it = static_cast<std::uint8_t>(value);
        value >>= 8;
    }
    hasher.process(bytes.begin(), bytes.end());
}

std::array<std::uint64_t, digest_words> finish_digest(picosha2::hash256_one_by_one& hasher) {
    std::array<std::uint8_t, 8 * digest_words> bytes{};
    hasher.finish();
    hasher.get_hash_bytes(bytes.begin(), bytes.end());
    std::array<std::uint64_t, digest_words> words{};
    for (std::size_t i = 0; i < words.size(); ++i)
        for (std::size_t j = 0; j < 8; ++j)
            words[i] = (words[i] << 8) | bytes[8 * i + j];
    return words;
}
}  // namespace

ClusterAdmissionFields cluster_admission_fields(
    const ClusterAdmissionFields& geometry, const std::string& graph_sha256,
    const std::vector<std::string>& move_names, const State128& initial,
    const State128& target, bool bind_endpoints) {
    picosha2::hash256_one_by_one geometry_hasher;
    for (auto field : geometry) append_u64(geometry_hasher, field);
    const auto geometry_digest = finish_digest(geometry_hasher);

    picosha2::hash256_one_by_one input_hasher;
    input_hasher.process(graph_sha256.begin(), graph_sha256.end());
    append_u64(input_hasher, move_names.size());
    for (const auto& name : move_names) {
        append_u64(input_hasher, name.size());
        input_hasher.process(name.begin(), name.end());
    }
    append_u64(input_hasher, bind_endpoints);
    if (bind_endpoints) {
        input_hasher.process(initial.v, initial.v + STATE_LEN);
        input_hasher.process(target.v, target.v + STATE_LEN);
    }
    const auto input_digest = finish_digest(input_hasher);

    ClusterAdmissionFields fields{};
    std::copy(geometry_digest.begin(), geometry_digest.end(), fields.begin());
    std::copy(input_digest.begin(), input_digest.end(), fields.begin() + digest_words);
    fields[cluster_version_word] = cluster_version;
    return fields;
}

void require_cluster_admission(const std::vector<ClusterAdmissionFields>& rows) {
    if (rows.empty()) throw std::runtime_error("cluster admission returned no ranks");
    const auto& first = rows.front();
    for (const auto& row : rows)
        if (row[cluster_version_word] != cluster_version)
            throw std::runtime_error("cluster ranks use different startup protocol versions");
    for (std::size_t rank = 1; rank < rows.size(); ++rank) {
        const auto& row = rows[rank];
        if (!std::equal(first.begin(), first.begin() + digest_words, row.begin()))
            throw std::runtime_error("cluster ranks disagree on search or exchange geometry: rank " +
                                     std::to_string(rank));
        if (row != first)
            throw std::runtime_error("cluster ranks disagree on the loaded permutation inputs: rank " +
                                     std::to_string(rank));
    }
}

std::string mlp_artifact_sha256(const std::string& manifest, const std::string& graph_hash,
                                std::vector<NamedHostBytes> tensors) {
    if (!lowercase_sha256(graph_hash))
        throw std::runtime_error("MLP graph hash must be a lowercase SHA256 digest");
    std::sort(tensors.begin(), tensors.end(), [](const auto& left, const auto& right) {
        return left.name < right.name;
    });
    picosha2::hash256_one_by_one hasher;
    // PicoSHA2 uses its own scratch buffer. Bound it even for large weights;
    // no additional full-sized copy or second file read is required.
    const auto append = [&](const unsigned char* data, std::size_t size) {
        constexpr std::size_t chunk_size = 64 * 1024;
        for (std::size_t offset = 0; offset < size;) {
            const auto count = std::min(chunk_size, size - offset);
            hasher.process(data + offset, data + offset + count);
            offset += count;
        }
    };
    const auto append_string = [&](const std::string& value) {
        append(reinterpret_cast<const unsigned char*>(value.data()), value.size());
    };
    append_string(manifest);
    append_string(graph_hash);
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        const auto& tensor = tensors[i];
        if (tensor.bytes == nullptr || tensor.name.empty() ||
            (i && tensors[i - 1].name == tensor.name))
            throw std::runtime_error("invalid or duplicate MLP host tensor view");
        append_string(tensor.name);
        append(reinterpret_cast<const unsigned char*>(tensor.bytes->data()), tensor.bytes->size());
    }
    hasher.finish();
    return picosha2::get_hash_hex_string(hasher);
}

namespace {
using Json = nlohmann::ordered_json;
[[noreturn]] void fail(const std::string& message) { throw std::runtime_error(message); }
Json json(const std::string& text) {
    std::vector<std::set<std::string>> keys;
    auto callback = [&](int depth, Json::parse_event_t event, Json& value) {
        if (depth > 64) fail("JSON nesting exceeds 64");
        if (event == Json::parse_event_t::object_start) keys.emplace_back();
        if (event == Json::parse_event_t::key && !keys.back().insert(value.get<std::string>()).second)
            fail("duplicate JSON key");
        if (event == Json::parse_event_t::object_end) keys.pop_back();
        return true;
    };
    return Json::parse(text, callback);
}
std::uint64_t bounded(const Json& value, std::uint64_t limit) {
    if (!value.is_number_unsigned() || value.get<std::uint64_t>() >= limit)
        fail("expected bounded unsigned integer");
    return value.get<std::uint64_t>();
}
State128 state(const Json& value) {
    if (!value.is_array() || value.size() != STATE_LEN) fail("state length mismatch");
    State128 result{};
    for (unsigned i = 0; i < STATE_LEN; ++i)
        result.v[i] = static_cast<std::uint8_t>(bounded(value[i], STATE_VALUE_PAD));
    return result;
}
NativeMoves moves(const std::filesystem::path& path) {
    const auto root = json(read_text_file(path));
    if (!root.is_object()) fail("generator root must be object");
    const Json* entries = nullptr;
    for (const char* key : {"actions", "moves", "generators"}) {
        if (!root.contains(key)) continue;
        if (entries) fail("ambiguous generator definitions");
        entries = &root.at(key);
    }
    if (!entries || (!entries->is_array() && !entries->is_object()) || entries->size() != MOVE_COUNT)
        fail("generator count/type mismatch");
    NativeMoves result;
    result.data.reserve(MOVE_COUNT * STATE_STORAGE_LEN);
    result.names.reserve(MOVE_COUNT);
    for (auto it = entries->begin(); it != entries->end(); ++it) {
        if (!it->is_array() || it->size() != STATE_LEN) fail("permutation length mismatch");
        std::array<bool, STATE_LEN> seen{};
        for (const auto& value : *it) {
            const auto index = bounded(value, STATE_LEN);
            if (seen[index]) fail("permutation is not bijective");
            seen[index] = true;
            result.data.push_back(static_cast<std::uint8_t>(index));
        }
        for (unsigned i = STATE_LEN; i < STATE_STORAGE_LEN; ++i)
            result.data.push_back(static_cast<std::uint8_t>(i));
        if (entries->is_object()) result.names.push_back(it.key());
    }
    const Json* names = nullptr;
    for (const char* key : {"names", "move_names"}) {
        if (!root.contains(key)) continue;
        if (names) fail("ambiguous move names");
        names = &root.at(key);
    }
    if (names) {
        if (!names->is_array() || names->size() != MOVE_COUNT) fail("move names mismatch");
        auto explicit_names = names->get<std::vector<std::string>>();
        if (!result.names.empty() && result.names != explicit_names) fail("move order mismatch");
        result.names = std::move(explicit_names);
    }
    std::set<std::string> unique;
    if (result.names.size() != MOVE_COUNT) fail("missing move names");
    for (const auto& name : result.names)
        if (name.empty() || !unique.insert(name).second) fail("empty/duplicate move name");
    return result;
}
// RFC4180 quoting, including escaped quotes and newlines within quoted fields.
std::vector<std::vector<std::string>> csv(const std::string& text) {
    std::vector<std::vector<std::string>> rows;
    std::vector<std::string> row;
    std::string field;
    bool quoted = false, closed = false, started = false;
    for (std::size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (quoted) {
            if (c == '"') {
                if (i + 1 < text.size() && text[i + 1] == '"') { field += '"'; ++i; }
                else { quoted = false; closed = true; }
            } else field += c;
            continue;
        }
        if (c == ',' || c == '\n' || c == '\r') {
            row.push_back(field); field.clear(); closed = started = false;
            if (c != ',') {
                rows.push_back(std::move(row)); row.clear();
                if (c == '\r' && i + 1 < text.size() && text[i + 1] == '\n') ++i;
            }
        } else if (c == '"' && !started && !closed) { quoted = started = true; }
        else {
            if (closed || c == '"') fail("malformed CSV quoting");
            field += c; started = true;
        }
    }
    if (quoted) fail("unterminated CSV quote");
    if (started || closed || !row.empty()) { row.push_back(field); rows.push_back(std::move(row)); }
    return rows;
}
}
TensorBinding::TensorBinding(const std::string& manifest, bool required) {
    const auto root = json(manifest);
    if (!root.is_object()) fail("tensor manifest must be object");
    if (!root.contains("tensor_files")) {
        if (required) fail("missing tensor_files binding");
        return;
    }
    const auto& files = root.at("tensor_files");
    if (!files.is_object() || files.empty()) fail("invalid tensor_files binding");
    for (auto it = files.begin(); it != files.end(); ++it) {
        const auto& name = it.key();
        if (name.empty() || name == "." || name == ".." ||
            name.find_first_of("/\\:") != std::string::npos || name.find('\0') != std::string::npos)
            fail("invalid tensor filename");
        const auto& entry = it.value();
        if (!entry.is_object() || !entry.contains("size_bytes") || !entry.contains("sha256") ||
            !entry.at("size_bytes").is_number_unsigned() || !entry.at("sha256").is_string())
            fail("invalid tensor binding: " + name);
        const auto digest = entry.at("sha256").get<std::string>();
        if (digest.size() != 64 || digest.find_first_not_of("0123456789abcdef") != std::string::npos)
            fail("invalid tensor SHA-256: " + name);
        expected_.emplace(name, std::make_pair(entry.at("size_bytes").get<std::uint64_t>(), digest));
    }
    active_ = true;
}
void TensorBinding::verify(const std::string& name, const std::vector<std::byte>& bytes) {
    if (!active_) return;
    const auto it = expected_.find(name);
    if (it == expected_.end()) fail("unlisted tensor: " + name);
    if (it->second.first != bytes.size()) fail("tensor binding size mismatch: " + name);
    static const unsigned char empty = 0;
    const auto* begin = bytes.empty() ? &empty : reinterpret_cast<const unsigned char*>(bytes.data());
    if (picosha2::hash256_hex_string(begin, begin + bytes.size()) != it->second.second)
        fail("tensor SHA-256 mismatch: " + name);
    seen_.insert(name);
}
void TensorBinding::finish() const {
    if (active_ && seen_.size() != expected_.size()) fail("manifest contains unloaded tensors");
}
std::uint64_t parse_u64(const char* text, const char* context) {
    if (!text || !*text) fail(std::string(context) + ": empty integer");
    const char* end = text + std::strlen(text);
    for (const char* p = text; p != end; ++p)
        if (*p < '0' || *p > '9') fail(std::string(context) + ": invalid unsigned integer");
    std::uint64_t result{};
    const auto parsed = std::from_chars(text, end, result);
    if (parsed.ec != std::errc{} || parsed.ptr != end) fail(std::string(context) + ": integer overflow");
    return result;
}
std::uint32_t parse_u32(const char* text, const char* context) {
    const auto value = parse_u64(text, context);
    if (value > UINT32_MAX) fail(std::string(context) + ": uint32 overflow");
    return static_cast<std::uint32_t>(value);
}
bool json_has_field(const std::string& text, const char* key) try {
    const auto root = json(text);
    if (!root.is_object()) fail("JSON manifest root must be object");
    return root.contains(key);
} catch (const std::exception& error) {
    fail(std::string("manifest field ") + key + ": " + error.what());
}
std::uint32_t json_u32_field(const std::string& text, const char* key) try {
    const auto root = json(text);
    if (!root.is_object()) fail("JSON manifest root must be object");
    return static_cast<std::uint32_t>(bounded(root.at(key), std::uint64_t{UINT32_MAX} + 1));
} catch (const std::exception& error) {
    fail(std::string("manifest field ") + key + ": " + error.what());
}
std::string json_string_field(const std::string& text, const char* key) try {
    const auto root = json(text);
    if (!root.is_object()) fail("JSON manifest root must be object");
    return root.at(key).get<std::string>();
} catch (const std::exception& error) {
    fail(std::string("manifest field ") + key + ": " + error.what());
}
std::string read_text_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) fail("cannot open " + path.string());
    std::string result{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    if (file.bad()) fail("cannot read " + path.string());
    return result;
}
State128 parse_state_text(const std::string& text, const char* context) {
    try {
        const auto first = text.find_first_not_of(" \t\r\n");
        return state(json(first != std::string::npos && text[first] == '[' ? text : "[" + text + "]"));
    } catch (const std::exception& error) { fail(std::string(context) + ": " + error.what()); }
}
State128 load_central_state(const std::filesystem::path& path) {
    return state(json(read_text_file(path)).at("central_state"));
}
void validate_state(const State128& value, const State128& central, std::uint32_t classes, const char* context) {
    if (classes == 0 || classes > STATE_VALUE_PAD) fail(std::string(context) + ": invalid model alphabet");
    std::array<std::uint32_t, STATE_VALUE_PAD> actual{}, expected{};
    for (unsigned i = 0; i < STATE_LEN; ++i) {
        if (value.v[i] >= classes || central.v[i] >= classes)
            fail(std::string(context) + ": state exceeds model alphabet");
        ++actual[value.v[i]];
        ++expected[central.v[i]];
    }
    for (unsigned i = STATE_LEN; i < STATE_STORAGE_LEN; ++i)
        if (value.v[i] != 0 || central.v[i] != 0) fail(std::string(context) + ": nonzero state padding");
    if (actual != expected) fail(std::string(context) + ": state multiset differs from central state");
}
std::vector<std::uint8_t> load_p900_generators(const std::filesystem::path& path) { return moves(path).data; }
std::vector<std::string> load_p900_move_names(const std::filesystem::path& path) { return moves(path).names; }
NativeMoves load_p900_moves(const std::filesystem::path& path) { return moves(path); }
std::map<std::uint64_t, State128> load_initial_states_from_test_csv(const std::filesystem::path& path) {
    const auto rows = csv(read_text_file(path));
    if (rows.empty()) fail("missing CSV header");
    std::map<std::string, std::size_t> columns;
    for (std::size_t i = 0; i < rows[0].size(); ++i)
        if (!columns.emplace(rows[0][i], i).second) fail("duplicate CSV column");
    if (!columns.count("initial_state_id") || !columns.count("initial_state")) fail("missing CSV columns");
    std::map<std::uint64_t, State128> result;
    for (std::size_t r = 1; r < rows.size(); ++r) {
        if (rows[r].size() != rows[0].size()) fail("CSV row width mismatch");
        const auto id = parse_u64(rows[r][columns.at("initial_state_id")].c_str(), "initial_state_id");
        const auto value = parse_state_text(rows[r][columns.at("initial_state")], "initial_state");
        if (!result.emplace(id, value).second) fail("duplicate puzzle ID");
    }
    return result;
}
State128 load_initial_state_from_test_csv(const std::filesystem::path& path, std::uint64_t id) {
    const auto states = load_initial_states_from_test_csv(path);
    const auto found = states.find(id);
    if (found == states.end()) fail("requested puzzle ID not found");
    return found->second;
}
}
