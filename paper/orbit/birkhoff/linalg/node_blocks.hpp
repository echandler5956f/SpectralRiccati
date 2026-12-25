#pragma once

#include "blasfeo_storage.hpp"

namespace birkhoff
{
    inline constexpr int StateSize = 4;
    inline constexpr int BlockEntries = StateSize * StateSize;

    // Nodal vectors store each state component contiguously across nodes, whereas per-node 4x4 matrices pack
    // column-major into a single 4-row BLASFEO panel.
    void blockMultiply(const Matrix &blocks, const double *v, double *out, int num_nodes);
    void blockMultiplyTranspose(const Matrix &blocks, const double *v, double *out, int num_nodes);

    void invertBlock(Matrix &a, Matrix &out);
} // namespace birkhoff
