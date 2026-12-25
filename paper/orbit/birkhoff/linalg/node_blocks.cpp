#include "node_blocks.hpp"

#include <blasfeo_d_kernel.h>

namespace birkhoff
{
    namespace
    {
        double *blockData(const Matrix &blocks, int node) { return blocks.get_dmat()->pA + BlockEntries * node; }

        void gather(const double *v, int node, int num_nodes, double *local)
        {
            for (int c = 0; c < StateSize; ++c) local[c] = v[c * num_nodes + node];
        }

        void scatter(const double *local, int node, int num_nodes, double *v)
        {
            for (int c = 0; c < StateSize; ++c) v[c * num_nodes + node] = local[c];
        }
    } // namespace

    void blockMultiply(const Matrix &blocks, const double *v, double *out, int num_nodes)
    {
        double one = 1.0, zero = 0.0;
        for (int k = 0; k < num_nodes; ++k)
        {
            alignas(32) double in[StateSize], result[StateSize];
            gather(v, k, num_nodes, in);
            kernel_dgemv_n_4_lib4(StateSize, &one, blockData(blocks, k), in, &zero, result, result);
            scatter(result, k, num_nodes, out);
        }
    }

    void blockMultiplyTranspose(const Matrix &blocks, const double *v, double *out, int num_nodes)
    {
        double one = 1.0, zero = 0.0;
        const int panel_stride = blocks.get_dmat()->cn;
        for (int k = 0; k < num_nodes; ++k)
        {
            alignas(32) double in[StateSize], result[StateSize];
            gather(v, k, num_nodes, in);
            kernel_dgemv_t_4_lib4(StateSize, &one, 0, blockData(blocks, k), panel_stride, in, &zero, result, result);
            scatter(result, k, num_nodes, out);
        }
    }

    void invertBlock(Matrix &a, Matrix &out)
    {
        int pivots[StateSize];
        blasfeo_dgetrf_rp(StateSize, StateSize, a.get_dmat(), 0, 0, a.get_dmat(), 0, 0, pivots);
        blasfeo_dgese(StateSize, StateSize, 0.0, out.get_dmat(), 0, 0);
        blasfeo_ddiare(StateSize, 1.0, out.get_dmat(), 0, 0);
        blasfeo_drowpe(StateSize, pivots, out.get_dmat());
        blasfeo_dtrsm_llnu(StateSize, StateSize, 1.0, a.get_dmat(), 0, 0, out.get_dmat(), 0, 0, out.get_dmat(), 0, 0);
        blasfeo_dtrsm_lunn(StateSize, StateSize, 1.0, a.get_dmat(), 0, 0, out.get_dmat(), 0, 0, out.get_dmat(), 0, 0);
    }
} // namespace birkhoff
