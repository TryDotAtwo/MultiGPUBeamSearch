#pragma once

#include "../third_party/nlohmann/json.hpp"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace beam::calibration {

// Optional paired benchmark evidence. Save exact emitted keys only on the
// worker, outside the CUDA event interval. The public API leaves this off.
template<class Tensor>
void capture_mlp_keys(const char* inputs, int device, unsigned batch, const Tensor& keys) {
    const char* enabled = std::getenv("MGB_CAPTURE_PROBE_KEYS");
    if (!enabled || std::string(enabled) != "1") return;
    auto host = keys.cpu().contiguous();
    const auto name = "keys-" + std::to_string(device) + "-" + std::to_string(batch) + ".bin";
    std::ofstream out(std::filesystem::path(inputs) / name, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.write(static_cast<const char*>(host.data_ptr()), host.numel() * host.element_size());
    out.close();
}

// The process owns the CUDA context and immutable model. The callback owns
// everything whose allocation, capture or precision depends on the batch.
// Reply only after it has released those objects, including on the last row.
template<class Measure>
void measure_mlp(bool session, unsigned capacity, unsigned parents, int device, Measure measure) {
    using json = nlohmann::json;
    if (!session) {
        std::cout << measure(capacity).dump() << std::endl;
        return;
    }
    std::cout << json({{"ready", true}, {"device", device}, {"capacity", capacity}}).dump()
              << std::endl;
    std::string command;
    while (std::getline(std::cin, command)) {
        const auto request = json::parse(command);
        if (request.value("stop", false)) return;
        const auto& rows = request.at("batch");
        const auto& count = request.at("parents");
        if (!rows.is_number_unsigned() || !count.is_number_unsigned() ||
            rows == 0 || rows > capacity || count != parents) {
            throw std::runtime_error("invalid session batch or changed MLP parent workload");
        }
        std::cout << measure(rows.get<unsigned>()).dump() << std::endl;
    }
}

}  // namespace beam::calibration
