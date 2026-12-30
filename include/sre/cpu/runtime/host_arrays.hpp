#pragma once

#include "sre/runtime/batch_arrays.hpp"

#include <sys/mman.h>

#include <cstddef>
#include <cstring>
#include <memory>
#include <new>

namespace sre::cpu
{
    // Nodal matrices stride consecutive entries by s, so 2 MiB huge pages prevent TLB misses across multi-field sweeps.
    inline constexpr std::align_val_t kPage{2 << 20};
    struct PageRelease
    {
        void operator()(char *memory) const { ::operator delete[](memory, kPage); }
    };
    using PageMemory = std::unique_ptr<char[], PageRelease>;

    inline PageMemory pageMemory(std::size_t bytes)
    {
        PageMemory memory(new (kPage) char[bytes]);
        madvise(memory.get(), bytes, MADV_HUGEPAGE);
        std::memset(memory.get(), 0, bytes);
        return memory;
    }

    template <class Arrays>
    class HostArrays
    {
    public:
        HostArrays(const Arrays &shape, long batch)
            : memory_(pageMemory(arrayBytes(shape, batch) + 1)), arrays_(arraysAt(shape, memory_.get(), batch))
        {
        }

        const Arrays &get_arrays() const { return arrays_; }

    private:
        PageMemory memory_;
        Arrays arrays_;
    };
} // namespace sre::cpu
