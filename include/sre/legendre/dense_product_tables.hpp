#pragma once

#include "sre/runtime/host_device.hpp"

namespace sre
{
    enum class Product
    {
        Synthesis,
        Analysis,
        ViewProjection
    };

    enum class ProductReal
    {
        Double,
        DoubleFloat,
        Float
    };

    // Reflection symmetry of shifted Legendre polynomials lets the dense tables store only the lower half of nodes and
    // views. Odd stage counts halve the midpoint weight in quadrature analysis.
    //
    // Entry synthesis[k * half_nodes + i] holds P_k(c_i), while analysis[(parity * half_nodes + i) * half_modes + m]
    // holds b_i P_{2m + parity}(c_i). Entry views[l * (view_modes * half_views) + g * half_views + v] holds the view
    // overlap integral of P_g(t) against P_l(c_{v-1} + sigma_v t) on [0, 1].
    struct DenseProductTables
    {
        int stages, view_modes;
        ProductReal real;
        const void *synthesis, *analysis, *views;

        SRE_HD unsigned long entryBytes() const { return real == ProductReal::Float ? sizeof(float) : sizeof(double); }
        SRE_HD unsigned long synthesisBytes() const { return entryBytes() * stages * ((stages + 1) / 2); }
        SRE_HD unsigned long analysisBytes() const
        {
            return entryBytes() * 2 * ((stages + 1) / 2) * ((stages + 1) / 2);
        }
        SRE_HD unsigned long viewsBytes() const { return entryBytes() * stages * view_modes * ((stages + 2) / 2); }
    };
} // namespace sre
