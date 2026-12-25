#include "iteration_history.hpp"

#include <stdexcept>

namespace birkhoff
{
    void printHeader(std::FILE *log)
    {
        std::fprintf(log, "  %-6s%-15s%-15s%-15s%-15s%-10s%-10s%-10s%-8s%-8s%-8s%-14s%s\n", "iter", "fval", "cnorm",
                     "gLnorm", "snorm", "delta", "nnorm", "tnorm", "iterCG", "flagCG", "accept", "linsys", "seconds");
    }

    void printRow(std::FILE *log, const IterationRecord &r)
    {
        const std::string linear_solves = std::to_string(r.kkt_solves) + "/" + std::to_string(r.krylov_steps);
        std::fprintf(log, "  %-6d%-15.6e%-15.6e%-15.6e%-15.6e%-10.2e%-10.2e%-10.2e%-8d%-8d%-8d%-14s%.3f\n", r.iteration,
                     r.value, r.constraint_norm, r.gradient_norm, r.step_norm, r.radius, r.normal_norm,
                     r.tangential_norm, r.tangential.iterations, int(r.tangential.exit), int(r.accepted),
                     linear_solves.c_str(), r.seconds);
        std::fflush(log);
    }

    void writeCsv(const std::string &path, const std::vector<IterationRecord> &history)
    {
        std::FILE *file = std::fopen(path.c_str(), "w");
        if (file == nullptr) throw std::runtime_error("cannot write " + path);
        std::fprintf(file, "iter,fval,cnorm,gLnorm,snorm,delta,nnorm,tnorm,iterCG,flagCG,accept,linsys,"
                           "linsys_iterations,seconds\n");
        for (const IterationRecord &r : history)
            std::fprintf(file, "%d,%.16e,%.16e,%.16e,%.16e,%.16e,%.16e,%.16e,%d,%d,%d,%ld,%ld,%.9e\n", r.iteration,
                         r.value, r.constraint_norm, r.gradient_norm, r.step_norm, r.radius, r.normal_norm,
                         r.tangential_norm, r.tangential.iterations, int(r.tangential.exit), int(r.accepted),
                         r.kkt_solves, r.krylov_steps, r.seconds);
        std::fclose(file);
    }
} // namespace birkhoff
