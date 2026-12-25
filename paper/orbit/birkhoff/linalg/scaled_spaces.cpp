#include "scaled_spaces.hpp"

#include <cmath>
#include <utility>

namespace birkhoff
{
    namespace
    {
        double weightedDot(const Vector &a, const Vector &b, const Vector &weights)
        {
            double sum = 0.0;
            for (int i = 0; i < a.size(); ++i) sum += (a[i] * weights[i]) * b[i];
            return sum;
        }
    } // namespace

    ScaledSpaces::ScaledSpaces(Vector primal_weights, Vector constraint_weights)
        : primal_(std::move(primal_weights)), constraint_(std::move(constraint_weights))
    {
    }

    double ScaledSpaces::dotPrimal(const Vector &a, const Vector &b) const { return weightedDot(a, b, primal_); }
    double ScaledSpaces::dotConstraint(const Vector &a, const Vector &b) const
    {
        return weightedDot(a, b, constraint_);
    }
    double ScaledSpaces::normPrimal(const Vector &a) const { return std::sqrt(dotPrimal(a, a)); }
    double ScaledSpaces::normConstraint(const Vector &a) const { return std::sqrt(dotConstraint(a, a)); }
    double ScaledSpaces::normPrimalDual(const Vector &a) const
    {
        double sum = 0.0;
        for (int i = 0; i < a.size(); ++i) sum += (a[i] / primal_[i]) * a[i];
        return std::sqrt(sum);
    }

    void ScaledSpaces::primalToDual(const Vector &x, Vector &g) const
    {
        for (int i = 0; i < x.size(); ++i) g[i] = primal_[i] * x[i];
    }

    void ScaledSpaces::dualToPrimal(const Vector &g, Vector &x) const
    {
        for (int i = 0; i < g.size(); ++i) x[i] = g[i] / primal_[i];
    }

    void ScaledSpaces::constraintToDual(const Vector &c, Vector &l) const
    {
        for (int i = 0; i < c.size(); ++i) l[i] = constraint_[i] * c[i];
    }
} // namespace birkhoff
