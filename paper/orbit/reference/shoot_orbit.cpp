// Indirect Pontryagin shooting establishes the ground-truth optimal cost J^* = 2.535084846690e-4 in
// Section VIII-A without any collocation mesh. At terminal weight sigma = 0 the ballistic coast u = 0 with
// zero costates solves the boundary-value problem analytically. Homotopy continuation advances sigma to 1 in
// 80-bit arithmetic before polishing in 128-bit arithmetic to tolerance 10^-23.
#include "newton.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>

using namespace shooting;

namespace
{
    template <class Real>
    void report(const char *label, const Transfer<Real> &problem, const std::array<Real, 3> &p, const Real &tolerance,
                bool extrapolation, std::chrono::steady_clock::time_point start)
    {
        std::size_t steps;
        const auto y = problem.integrate(p, tolerance, extrapolation, steps);
        const Quad objective = Quad(problem.objective(y));
        std::printf("%s: J = %s, end residual %.1e, r(T) = %.6f, theta(T) = %.4f, %zu steps, %.0f s\n", label,
                    objective.str(22, std::ios::scientific).c_str(), double(size(problem.residual(y, Real(1)))),
                    double(y[0]), double(y[7]), steps,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        std::fflush(stdout);
    }
} // namespace

int main()
{
    const auto start = std::chrono::steady_clock::now();
    using Long = long double;
    const Transfer<Long> problem;
    std::array<Long, 3> p = {0, 0, 0};
    report<Long>("no terminal cost yet, u = 0", problem, p, 1e-14L, false, start);
    Long sigma = 0, step = 1e-3L;
    while (sigma < 1)
    {
        const Long next = std::min<Long>(1, sigma + step);
        auto trial = p;
        if (shoot<Long>(problem, trial, next, 1e-13L, 1e-10L, 1e-8L, false, false))
        {
            p = trial, sigma = next, step *= 2;
            std::printf("terminal cost at %.4f: p(0) = %.6Le %.6Le %.6Le\n", double(sigma), p[0], p[1], p[2]),
                std::fflush(stdout);
        }
        else if ((step /= 4) < 1e-9L)
        {
            std::printf("continuation stopped at %.6Lf\n", sigma);
            return 1;
        }
    }
    for (const Long tolerance : {1e-15L, 1e-17L})
        for (const bool extrapolation : {false, true})
        {
            auto q = p;
            const bool converged = shoot<Long>(problem, q, 1, tolerance, 1e-16L, 1e-10L, extrapolation, false);
            const std::string label = std::string("80-bit, ") +
                                      (extrapolation ? "Bulirsch-Stoer" : "Runge-Kutta-Fehlberg 7(8)") +
                                      (tolerance < 1e-16L ? ", tolerance 1e-17" : ", tolerance 1e-15") +
                                      (converged ? "" : " (residual floor)");
            report<Long>(label.c_str(), problem, q, tolerance, extrapolation, start);
            p = q;
        }
    const Transfer<Quad> quad;
    std::array<Quad, 3> q = {Quad(p[0]), Quad(p[1]), Quad(p[2])};
    for (const char *tolerance : {"1e-20", "1e-23"})
    {
        shoot<Quad>(quad, q, Quad(1), Quad(tolerance), Quad("1e-22"), Quad("1e-14"), false, true);
        report<Quad>((std::string("128-bit, Runge-Kutta-Fehlberg 7(8), tolerance ") + tolerance).c_str(), quad, q,
                     Quad(tolerance), false, start);
    }
    for (int j = 0; j < 3; ++j) std::printf("p%d(0) = %s\n", j, q[j].str(30, std::ios::scientific).c_str());
}
