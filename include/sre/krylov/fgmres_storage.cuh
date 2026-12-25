#pragma once

#include "sre/krylov/fgmres.cuh"
#include "sre/krylov/fgmres_limits.hpp"
#include "sre/runtime/batch_storage.hpp"

#include <vector>

namespace sre
{
    template <class K>
    class FgmresStorage
    {
    public:
        FgmresStorage(int batch, long length, int cycle_length)
            : batch_(batch), arrays_(FgmresArrays<K>{length, batch * length, cycle_length}, batch)
        {
            requireFgmresShape<K>(length, cycle_length);
        }

        Fgmres<K> solver(int max_iterations, double tolerance) const
        {
            requireFgmresTolerance<K>(tolerance);
            upload(arrays_.get_arrays().tolerances, std::vector<K>(batch_, K(tolerance)));
            return {arrays_.get_arrays(), max_iterations};
        }
        const FgmresArrays<K> &get_arrays() const { return arrays_.get_arrays(); }

    private:
        int batch_;
        BatchStorage<FgmresArrays<K>> arrays_;
    };
} // namespace sre
