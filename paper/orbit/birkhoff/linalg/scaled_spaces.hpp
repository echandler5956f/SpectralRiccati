#pragma once

#include "blasfeo_storage.hpp"

namespace birkhoff
{
    // Primal space X and constraint space C carry Clenshaw-Curtis quadrature weights in their Hilbert inner
    // products [19]. Dual spaces X* and C* carry reciprocal weights so the canonical dual pairing reduces to the
    // unweighted Euclidean dot product.
    class ScaledSpaces
    {
    public:
        ScaledSpaces(Vector primal_weights, Vector constraint_weights);

        const Vector &get_primal_weights() const { return primal_; }
        const Vector &get_constraint_weights() const { return constraint_; }

        double dotPrimal(const Vector &a, const Vector &b) const;
        double dotConstraint(const Vector &a, const Vector &b) const;
        double normPrimal(const Vector &a) const;
        double normPrimalDual(const Vector &a) const;
        double normConstraint(const Vector &a) const;

        void primalToDual(const Vector &x, Vector &g) const;
        void dualToPrimal(const Vector &g, Vector &x) const;
        void constraintToDual(const Vector &c, Vector &l) const;

    private:
        Vector primal_, constraint_;
    };
} // namespace birkhoff
