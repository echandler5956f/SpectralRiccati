#include "options.hpp"

#include <stdexcept>
#include <string>

namespace flight
{
    namespace
    {
        constexpr const char *kUsage =
            "<intervals or stages> [option value]...\n"
            "Flies the paper's Lissajous curve: a 4 s ramp from rest, the warm-up cycles, then the scored cycles of 3 "
            "s.\n"
            "  --cycles K               scored cycles (3)\n"
            "  --warm-up-cycles W       cycles before them (1)\n"
            "  --plan-period S          time between plans, unless a solve takes longer (0.001)\n"
            "  --measurement-offset S   measure the states this far into each command period (0)\n"
            "  --clock lockstep|real    wait for every solve, or fly on while the controller solves (lockstep)\n"
            "  --trace FILE             write the flight as CSV\n"
            "in lock step:\n"
            "  --solve-time S           every solve takes this long of the flight's time (0)\n"
            "in real time:\n"
            "  --vehicle-cpu C          the processor of the vehicle's thread (any)\n"
            "  --controller-cpu C       the processor of the controller's thread (any)\n";

        Clock parseClock(const std::string &value)
        {
            if (value == "lockstep") return Clock::Lockstep;
            if (value == "real") return Clock::Realtime;
            throw std::invalid_argument("unknown clock " + value);
        }

        void set(Options &options, const std::string &name, const std::string &value)
        {
            if (name == "--cycles") options.scored_cycles = std::stoi(value);
            else if (name == "--warm-up-cycles") options.warm_up_cycles = std::stoi(value);
            else if (name == "--plan-period") options.timing.plan_period = std::stod(value);
            else if (name == "--clock") options.clock = parseClock(value);
            else if (name == "--trace") options.trace = value;
            else if (name == "--solve-time") options.solve_time = std::stod(value);
            else if (name == "--measurement-offset") options.timing.measurement_offset = std::stod(value);
            else if (name == "--vehicle-cpu") options.vehicle_cpu = std::stoi(value);
            else if (name == "--controller-cpu") options.controller_cpu = std::stoi(value);
            else throw std::invalid_argument("unknown option " + name);
        }

        void rejectMixedClocks(const Options &options)
        {
            const bool lockstep_only = options.solve_time != 0.0;
            const bool realtime_only = options.vehicle_cpu || options.controller_cpu;
            if (options.clock == Clock::Realtime ? lockstep_only : realtime_only)
                throw std::invalid_argument("an option belongs to the other clock");
        }
    } // namespace

    Options parseOptions(int argc, char **argv)
    try
    {
        if (argc < 2 || argc % 2 != 0) throw std::invalid_argument("a resolution, then pairs of options and values");
        Options options;
        options.resolution = std::stoi(argv[1]);
        for (int i = 2; i < argc; i += 2) set(options, argv[i], argv[i + 1]);
        rejectMixedClocks(options);
        return options;
    }
    catch (const std::logic_error &error)
    {
        throw std::invalid_argument(std::string(error.what()) + "\nusage: " + argv[0] + " " + kUsage);
    }
} // namespace flight
