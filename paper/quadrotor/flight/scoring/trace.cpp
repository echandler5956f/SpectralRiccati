#include "trace.hpp"

#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace flight
{
    void writeTrace(const std::filesystem::path &path, const std::vector<FlightSample> &flight)
    {
        std::ofstream output(path);
        output << std::setprecision(17);
        const auto write = [&output](const auto &values)
        {
            for (const double value : values) output << ',' << value;
        };
        for (const FlightSample &sample : flight)
        {
            output << sample.time;
            write(sample.control);
            write(sample.state);
            write(sample.reference.position);
            write(sample.reference.attitude.coeffs());
            write(sample.reference.velocity);
            write(sample.reference.body_rate);
            output << '\n';
        }
        if (!output) throw std::runtime_error("cannot write the trace " + path.string());
    }
} // namespace flight
