#pragma once

#include "transfer_layout.hpp"

namespace birkhoff
{
    // Evaluating the terminal cost of (57) on the dedicated endpoint variable x^b rather than on X_N follows [19].
    // That separation keeps the Riesz gradient bounded under Clenshaw-Curtis weights as w_N shrinks with degree N.
    class OrbitObjective
    {
    public:
        OrbitObjective(TransferLayout layout, const Vector &weights) : layout_(layout), weights_(weights) {}

        double terminalCost(const Vector &x) const;
        double runningCost(const Vector &x) const;
        double value(const Vector &x) const { return terminalCost(x) + runningCost(x); }
        void gradient(const Vector &x, Vector &g) const;
        void applyHessian(const Vector &x, const Vector &v, Vector &hv) const;

    private:
        TransferLayout layout_;
        const Vector &weights_;
    };
} // namespace birkhoff
