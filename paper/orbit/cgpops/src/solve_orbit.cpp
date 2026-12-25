// This driver solves the 775.6-revolution orbital transfer of Section VIII-A on a fixed Legendre-Gauss-Radau
// mesh in CGPOPS [20]. Passing a single interval places one global polynomial across the entire horizon.
#include "nlpGlobVarDec.hpp"

#include "cgpops_gov.hpp"
#include "cold_start.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace
{
    double secondsSince(std::chrono::steady_clock::time_point start)
    {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }

    std::vector<double> intervalEnds(int intervals, bool by_angle)
    {
        std::vector<double> ends(intervals + 1);
        if (!by_angle)
        {
            for (int i = 0; i <= intervals; ++i) ends[i] = orbit::kHorizon * i / intervals;
            return ends;
        }
        constexpr int kSamples = 1200000;
        std::vector<double> angles(kSamples + 1);
        orbit::ColdStart cold_start;
        for (int i = 0; i <= kSamples; ++i) angles[i] = cold_start.at(orbit::kHorizon * i / kSamples)[3];
        for (int interval = 1, i = 0; interval < intervals; ++interval)
        {
            const double angle = angles[kSamples] * interval / intervals;
            while (angles[i + 1] < angle) ++i;
            ends[interval] = orbit::kHorizon * (i + (angle - angles[i]) / (angles[i + 1] - angles[i])) / kSamples;
        }
        ends[intervals] = orbit::kHorizon;
        return ends;
    }

    // Differencing physical boundary times before dividing by T preserves the exact rounding of the recorded runs.
    std::vector<double> intervalFractions(int intervals, bool by_angle)
    {
        const std::vector<double> ends = intervalEnds(intervals, by_angle);
        std::vector<double> fractions(intervals);
        for (int i = 0; i < intervals; ++i) fractions[i] = (ends[i + 1] - ends[i]) / orbit::kHorizon;
        return fractions;
    }

    void writeColdStart(const char *path)
    {
        systemInfo guess(PG, nsG, nxG, nuG, nqG, NtG);
        orbit::ColdStart cold_start;
        phaseInfo &info = guess.phaseinfo[0];
        info.t0 = 0.0;
        info.tf = orbit::kHorizon;
        info.q[0] = 0.0;
        for (int k = 0; k <= NtG[0]; ++k)
        {
            pointInfo &point = info.ptInfo[k];
            point.tau = rpmdG[0].tauO[k];
            point.t = 0.5 * (point.tau + 1.0) * orbit::kHorizon;
            point.u[0] = 0.0;
            const orbit::State x = cold_start.at(point.t);
            for (int c = 0; c < 4; ++c)
            {
                point.x[c] = x[c];
                point.lam[c] = 0.0;
                if (k == 0) info.x0[c] = x[c];
                if (k == NtG[0]) info.xf[c] = x[c];
            }
        }
        printf4BIN(path, guess);
    }
} // namespace

int main(int argc, char **argv)
{
    if (argc != 5)
    {
        std::fprintf(stderr, "usage: %s <intervals> <points per interval> <tolerance> <time | angle>\n", argv[0]);
        return 1;
    }
    const int intervals = std::atoi(argv[1]), points = std::atoi(argv[2]);
    const bool by_angle = std::strcmp(argv[4], "angle") == 0;
    // Line buffering flushes iteration progress before an out-of-memory MUMPS factorization can terminate the process.
    std::setvbuf(stdout, nullptr, _IOLBF, 1 << 16);

    derivativeSupplierG = 0;
    maxMeshIterG = 1;
    NLPtolG = std::atof(argv[3]);
    runIPOPTFlagG = 1;
    TimeStatsFlagG = 1;
    // Mode 2 writes IPOPT output before the post-solve N + 1 mesh check can abort on 50-point stock intervals.
    saveIPOPTFlagG = 2;

    const auto setup_start = std::chrono::steady_clock::now();
    PG = 1;
    nsG = nbG = nepG = 0;
    initGlobalVars();
    nxG[0] = 4;
    nuG[0] = 1;
    nqG[0] = 1;
    ncG[0] = nppG[0] = 0;
    std::vector<double> fractions = intervalFractions(intervals, by_angle);
    std::vector<int> interval_points(intervals, points);
    setRPMDG(0, intervals, fractions.data(), interval_points.data());
    setInfoNLPG();

    double lower[4] = {0.5, -0.5, 0.1, -10.0}, upper[4] = {10.0, 0.5, 2.0, 6000.0};
    double control_lower[1] = {-M_PI}, control_upper[1] = {M_PI};
    double integral_lower[1] = {-0.2}, integral_upper[1] = {0.2};
    double initial[4], zero[1] = {0.0}, none[1] = {0.0};
    for (int c = 0; c < 4; ++c) initial[c] = orbit::ColdStart::kInitialState[c];
    setNLPPBG(0, initial, initial, lower, upper, lower, upper, control_lower, control_upper, integral_lower,
              integral_upper, none, none, 0.0, 0.0, orbit::kHorizon, orbit::kHorizon);
    setNLPPGG(0, initial, initial, zero, zero, zero, 0.0, orbit::kHorizon);
    setNLPWBG(none, none, none, none);
    setNLPWGG(none);
    static char guess_path[] = "cold_start.bin";
    writeColdStart(guess_path);
    strFileBinG = guess_path;
    warmStartBinFlagG = 1;

    objEqG = new orbit::Objective;
    odeEqVecG = {
        {new orbit::RadiusRate, new orbit::RadialSpeedRate, new orbit::TangentialSpeedRate, new orbit::AngleRate}};
    igdEqVecG = {{new orbit::SteeringCost}};

    const int stages = intervals * points;
    std::printf("\norbit: s = %d, %d intervals of %d points by %s, tolerance %g, mesh set up in %.3f s\n", stages,
                intervals, points, by_angle ? "angle" : "time", NLPtolG, secondsSince(setup_start));
    doubleMat results;
    CGPOPS_IPOPT_caller(results);
    std::printf("\norbit: s = %d done, %g IPOPT iterations, J = %.16e, whole run %.3f s\n", stages, results.val[0],
                results.val[3], secondsSince(setup_start));
    return 0;
}
