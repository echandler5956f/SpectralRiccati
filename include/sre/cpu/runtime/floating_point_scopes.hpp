#pragma once

#include <pmmintrin.h>
#include <xmmintrin.h>

namespace sre::cpu
{
    class FloatingPointScope
    {
    public:
        explicit FloatingPointScope(unsigned cleared, unsigned set) : saved_(_mm_getcsr())
        {
            _mm_setcsr((saved_ & ~cleared) | set);
        }
        FloatingPointScope(const FloatingPointScope &) = delete;
        FloatingPointScope &operator=(const FloatingPointScope &) = delete;
        ~FloatingPointScope() { _mm_setcsr(saved_); }

    protected:
        static constexpr unsigned kFlush = _MM_FLUSH_ZERO_ON | _MM_DENORMALS_ZERO_ON;

    private:
        unsigned saved_;
    };

    // Subnormal numbers trap to microcode on x86, so solver threads flush decaying spectral tail modes to zero.
    struct FlushSubnormals : FloatingPointScope
    {
        FlushSubnormals() : FloatingPointScope(0, kFlush) {}
    };

    struct UpwardRounding : FloatingPointScope
    {
        UpwardRounding() : FloatingPointScope(_MM_ROUND_MASK, _MM_ROUND_UP | kFlush) {}
    };
} // namespace sre::cpu
