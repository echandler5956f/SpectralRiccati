#pragma once

#include "sre/runtime/batch_arrays.hpp"

#include <cstddef>
#include <memory>
#include <new>

namespace sre::cpu
{
    inline constexpr std::align_val_t kPage{4096};
    struct PageRelease
    {
        void operator()(char *memory) const { ::operator delete[](memory, kPage); }
    };
    using PageMemory = std::unique_ptr<char[], PageRelease>;

    inline PageMemory pageMemory(std::size_t bytes) { return PageMemory(new (kPage) char[bytes]()); }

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
