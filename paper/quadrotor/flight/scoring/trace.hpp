#pragma once

#include "flight_record.hpp"

#include <filesystem>
#include <vector>

namespace flight
{
    void writeTrace(const std::filesystem::path &path, const std::vector<FlightSample> &flight);
} // namespace flight
