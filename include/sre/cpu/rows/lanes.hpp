#pragma once

#include "sre/team/row_stride.hpp"

#include <immintrin.h>

#include <cstring>
#include <type_traits>

// Force inlining on SIMD register helpers so large specialized solver translation units never spill lane operations
// to function calls.
#define SRE_LANES [[gnu::always_inline]] inline

namespace sre::cpu
{
    template <class Real>
    inline constexpr int RegisterLanes = kRegisterBytes / int(sizeof(Real));

    template <class Real>
    using Lanes [[gnu::vector_size(kRegisterBytes), gnu::may_alias]] = Real;

    template <class Real>
    SRE_LANES Lanes<Real> loadLanes(const Real *x)
    {
        Lanes<Real> lanes;
        std::memcpy(&lanes, x, kRegisterBytes);
        return lanes;
    }
    template <class Real>
    SRE_LANES void storeLanes(Real *x, const Lanes<Real> &lanes)
    {
        std::memcpy(x, &lanes, kRegisterBytes);
    }

    template <class Real>
    SRE_LANES __m256i firstLanes(int count)
    {
        static constexpr int kWords[16] = {-1, -1, -1, -1, -1, -1, -1, -1};
        const int words = count * int(sizeof(Real) / sizeof(int));
        return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(kWords + 8 - words));
    }
    template <class Real>
    SRE_LANES Lanes<Real> loadFirstLanes(const Real *x, int count)
    {
        if constexpr (std::is_same_v<Real, float>)
        {
            const __m256 lanes = _mm256_maskload_ps(x, firstLanes<Real>(count));
            return reinterpret_cast<const Lanes<Real> &>(lanes);
        }
        else
        {
            const __m256d lanes = _mm256_maskload_pd(x, firstLanes<Real>(count));
            return reinterpret_cast<const Lanes<Real> &>(lanes);
        }
    }
    template <class Real>
    SRE_LANES void storeFirstLanes(Real *x, const Lanes<Real> &lanes, int count)
    {
        if constexpr (std::is_same_v<Real, float>)
            _mm256_maskstore_ps(x, firstLanes<Real>(count), reinterpret_cast<const __m256 &>(lanes));
        else _mm256_maskstore_pd(x, firstLanes<Real>(count), reinterpret_cast<const __m256d &>(lanes));
    }

    template <class Real>
    class LaneMasks
    {
    public:
        SRE_LANES static const Lanes<Real> &from(int lane) { return lanes(kTables.from[lane]); }
        SRE_LANES static const Lanes<Real> &before(int lane)
        {
            return lanes(kTables.before[lane < Size ? lane : Size]);
        }
        SRE_LANES static const Lanes<Real> &except(int lane) { return lanes(kTables.except[lane]); }

    private:
        static constexpr int Size = RegisterLanes<Real>;
        struct Tables
        {
            alignas(64) Real from[Size][Size] = {}, before[Size + 1][Size] = {}, except[Size][Size] = {};
            constexpr Tables()
            {
                for (int row = 0; row <= Size; ++row)
                    for (int lane = 0; lane < Size; ++lane)
                    {
                        before[row][lane] = lane < row ? Real(1) : Real(0);
                        if (row == Size) continue;
                        from[row][lane] = lane >= row ? Real(1) : Real(0);
                        except[row][lane] = lane != row ? Real(1) : Real(0);
                    }
            }
        };
        SRE_LANES static const Lanes<Real> &lanes(const Real (&row)[Size])
        {
            return reinterpret_cast<const Lanes<Real> &>(row);
        }
        static constexpr Tables kTables{};
    };
} // namespace sre::cpu
