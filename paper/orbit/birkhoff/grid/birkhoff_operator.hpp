#pragma once

#include "../linalg/blasfeo_storage.hpp"
#include "dct.hpp"

namespace birkhoff
{
    // Two O(N log N) Type-I discrete cosine transforms evaluate the Chebyshev Birkhoff integration operator B^a
    // of [19] and its exact algebraic transpose across N + 1 Chebyshev-Gauss-Lobatto nodes.
    class BirkhoffOperator
    {
    public:
        explicit BirkhoffOperator(int degree);

        int get_degree() const { return degree_; }
        int get_num_nodes() const { return degree_ + 1; }
        const Vector &get_nodes() const { return nodes_; }
        const Vector &get_weights() const { return weights_; }

        void applyB(const double *v, double *out);
        void applyBTranspose(const double *y, double *out);

    private:
        int degree_;
        DctI dct_;
        Vector modal_;
        Vector nodes_;
        Vector weights_;
    };
} // namespace birkhoff
