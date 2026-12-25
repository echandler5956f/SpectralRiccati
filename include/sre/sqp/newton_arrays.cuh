#pragma once

#include "sre/collocation/collocation_operator.cuh"
#include "sre/gains/chart_phases.cuh"
#include "sre/lattice/lattice_storage.hpp"
#include "sre/linalg/double_float.hpp"
#include "sre/runtime/host_device.hpp"
#include "sre/sqp/sqp_storage.hpp"

namespace sre
{
    template <int N, int M, int Rho, class LatticeReal, class K>
    struct NewtonArrays
    {
        SqpArrays<N, M, K> sqp;
        LatticeArrays<N, Rho, FieldReal<LatticeReal>> lattice;
        LatticeScratch<N, Rho, FieldReal<LatticeReal>, K> lattice_scratch;
        CollocationScratch<N, K> collocation;
        ChartArrays<N, M> chart;

        template <class Visit>
        SRE_HD void forEachArray(Visit &&visit)
        {
            sqp.forEachArray(visit);
            lattice.forEachArray(visit);
            lattice_scratch.forEachArray(visit);
            collocation.forEachArray(visit);
            chart.forEachArray(visit);
        }
    };
} // namespace sre
