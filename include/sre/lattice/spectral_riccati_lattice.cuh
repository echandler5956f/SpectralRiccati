#pragma once

#include "sre/collocation/node_geometry.hpp"
#include "sre/lattice/lattice_phases.cuh"
#include "sre/lattice/lattice_resources.cuh"
#include "sre/lattice/lattice_storage.hpp"
#include "sre/lattice/view_stencil_kernel.cuh"
#include "sre/linalg/double_float.hpp"
#include "sre/runtime/batch_storage.hpp"

namespace sre
{
    // SpectralRiccatiLattice owns the precomputed view tables and batched device buffers of Algorithm 2, while
    // phases() binds the current SQP step's nodal Hamiltonians and terminal Hessians into LatticePhases.
    template <int N, int Rho, int Depth, class Real = double, class KrylovReal = double>
    class SpectralRiccatiLattice
    {
    public:
        using Phases = LatticePhases<N, Rho, Depth, Real, KrylovReal>;
        using Field = FieldReal<Real>;

        SpectralRiccatiLattice(const NodeGeometry &geometry, int batch)
            : resources_((const void *)viewStencilsKernel<Rho>, geometry, batch, Rho, Depth),
              arrays_(LatticeArrays<N, Rho, Field>{get_shape().views, resources_.get_plan().upper_items}, batch),
              scratch_(LatticeScratch<N, Rho, Field, KrylovReal>{geometry.stages, resources_.get_plan().upper_items},
                       batch)
        {
        }

        Phases phases(const KrylovReal *nodal_hamiltonians, const double *horizons, const double *terminal_hessians,
                      bool filter) const
        {
            return {tables(), get_arrays(), get_scratch(), nodal_hamiltonians, horizons, terminal_hessians, filter};
        }

        LatticeTables<Real> tables() const { return resources_.tables(); }
        const LatticeShape &get_shape() const { return resources_.get_shape(); }
        const LatticeArrays<N, Rho, Field> &get_arrays() const { return arrays_.get_arrays(); }
        const LatticeScratch<N, Rho, Field, KrylovReal> &get_scratch() const { return scratch_.get_arrays(); }

    private:
        LatticeResources<Real> resources_;
        BatchStorage<LatticeArrays<N, Rho, Field>> arrays_;
        BatchStorage<LatticeScratch<N, Rho, Field, KrylovReal>> scratch_;
    };
} // namespace sre
