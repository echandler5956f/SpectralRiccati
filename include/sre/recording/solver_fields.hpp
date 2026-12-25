#pragma once

#include "sre/runtime/host_device.hpp"

#include <type_traits>

namespace sre
{
    enum class FieldScalar : int
    {
        Double,
        Float,
        Int,
    };

    inline constexpr int kMaxFieldExtents = 4;
    inline constexpr int kFieldNameBytes = 32;
    inline constexpr int kMaxFields = 64;

    struct SolverField
    {
        char name[kFieldNameBytes];
        FieldScalar scalar;
        void *data;
        int rank;
        long extents[kMaxFieldExtents];
    };

    SRE_HD unsigned long fieldBytes(const SolverField &field)
    {
        unsigned long bytes = field.scalar == FieldScalar::Double ? sizeof(double) : sizeof(int);
        for (int k = 0; k < field.rank; ++k) bytes *= field.extents[k];
        return bytes;
    }

    struct SolverFields
    {
        int count;
        SolverField fields[kMaxFields];

        template <class T, class... Extents>
        SRE_HD void add(const char *name, T *data, Extents... extents)
        {
            static_assert(sizeof...(Extents) <= kMaxFieldExtents);
            SolverField &field = fields[count++];
            int c = 0;
            for (; name[c] != '\0' && c < kFieldNameBytes - 1; ++c) field.name[c] = name[c];
            field.name[c] = '\0';
            field.scalar = std::is_same_v<T, double>  ? FieldScalar::Double
                           : std::is_same_v<T, float> ? FieldScalar::Float
                                                      : FieldScalar::Int;
            field.data = data;
            field.rank = 0;
            ((field.extents[field.rank++] = extents), ...);
        }
    };
} // namespace sre
