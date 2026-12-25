#pragma once

#include "tangential_step.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace birkhoff
{
    struct IterationRecord
    {
        int iteration;
        double value;
        double constraint_norm, gradient_norm;
        double step_norm, radius, normal_norm, tangential_norm;
        TangentialResult tangential;
        bool accepted;
        long kkt_solves, krylov_steps;
        double seconds;
    };

    void printHeader(std::FILE *log);
    void printRow(std::FILE *log, const IterationRecord &record);
    void writeCsv(const std::string &path, const std::vector<IterationRecord> &history);
} // namespace birkhoff
