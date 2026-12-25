#pragma once

#include "sre/runtime/host_device.hpp"

#include <cstddef>
#include <type_traits>

namespace sre
{
    // Batched pointer structs declare their layout once in forEachArray(visit) so byte sizing, 16-byte-aligned carving,
    // and per-problem offsetting derive from one definition. Multi-field bundles pack all batch problems of each field
    // contiguously before the next field begins.
    inline constexpr std::size_t kArrayAlignment = 16;

    SRE_HD std::size_t alignedBytes(std::size_t bytes)
    {
        return (bytes + kArrayAlignment - 1) / kArrayAlignment * kArrayAlignment;
    }

    template <class Arrays>
    SRE_HD std::size_t arrayBytes(Arrays arrays, long batch)
    {
        std::size_t bytes = 0;
        arrays.forEachArray([&](auto *&array, long per_problem, long fields = 1)
                            { bytes += alignedBytes(sizeof(*array) * batch * per_problem * fields); });
        return bytes;
    }

    template <class Arrays>
    SRE_HD Arrays arraysAt(Arrays arrays, char *memory, long batch)
    {
        arrays.forEachArray(
            [&](auto *&array, long per_problem, long fields = 1)
            {
                array = reinterpret_cast<std::remove_reference_t<decltype(array)>>(memory);
                memory += alignedBytes(sizeof(*array) * batch * per_problem * fields);
            });
        return arrays;
    }

    template <class Arrays>
    SRE_HD Arrays fromProblem(Arrays arrays, long b)
    {
        arrays.forEachArray([b](auto *&array, long per_problem, long = 1) { array += b * per_problem; });
        return arrays;
    }
} // namespace sre
