#pragma once

// NVRTC compiles device sources without host system headers, so KernelCompiler injects this minimal <type_traits>,
// <concepts>, <bit>, and <limits> subset virtually under standard header names.
#define SRE_STD __host__ __device__ constexpr

#define INFINITY __int_as_float(0x7f800000)
#define __builtin_popcountll __popcll

using size_t = decltype(sizeof(0));

namespace std
{
    using ::size_t;
    using uintptr_t = unsigned long;

    template <class T, T Value>
    struct integral_constant
    {
        static constexpr T value = Value;
        SRE_STD operator T() const { return Value; }
    };

    template <class A, class B>
    inline constexpr bool is_same_v = false;
    template <class A>
    inline constexpr bool is_same_v<A, A> = true;
    template <class T>
    inline constexpr bool is_const_v = false;
    template <class T>
    inline constexpr bool is_const_v<const T> = true;
    template <class T>
    inline constexpr bool is_pointer_v = false;
    template <class T>
    inline constexpr bool is_pointer_v<T *> = true;

    template <class T>
    struct remove_reference
    {
        using type = T;
    };
    template <class T>
    struct remove_reference<T &>
    {
        using type = T;
    };
    template <class T>
    using remove_reference_t = typename remove_reference<T>::type;

    template <class T>
    struct remove_const
    {
        using type = T;
    };
    template <class T>
    struct remove_const<const T>
    {
        using type = T;
    };
    template <class T>
    using remove_const_t = typename remove_const<T>::type;

    template <class T>
    struct type_identity
    {
        using type = T;
    };
    template <class T>
    using type_identity_t = typename type_identity<T>::type;

    template <bool Condition, class T, class F>
    struct conditional
    {
        using type = T;
    };
    template <class T, class F>
    struct conditional<false, T, F>
    {
        using type = F;
    };
    template <bool Condition, class T, class F>
    using conditional_t = typename conditional<Condition, T, F>::type;

    template <class A, class B>
    concept same_as = is_same_v<A, B> && is_same_v<B, A>;
    template <class From, class To>
    concept convertible_to = requires(void (&take)(To), From from) { take(static_cast<From &&>(from)); };

    template <class T, T... Values>
    struct integer_sequence
    {
    };
    template <class T, T Count>
    using make_integer_sequence = __make_integer_seq<integer_sequence, T, Count>;

    template <class T>
    SRE_STD const T &min(const T &a, const T &b)
    {
        return b < a ? b : a;
    }
    template <class T>
    SRE_STD const T &max(const T &a, const T &b)
    {
        return a < b ? b : a;
    }
    SRE_STD int gcd(int a, int b) { return b == 0 ? a : gcd(b, a % b); }
    SRE_STD unsigned bit_ceil(unsigned x)
    {
        unsigned power = 1;
        while (power < x) power *= 2;
        return power;
    }
    template <class To, class From>
    SRE_STD To bit_cast(const From &from) noexcept
    {
        return __builtin_bit_cast(To, from);
    }

    template <class T>
    struct numeric_limits;
    template <>
    struct numeric_limits<float>
    {
        SRE_STD static float epsilon() { return 0x1p-23f; }
    };
    template <>
    struct numeric_limits<double>
    {
        SRE_STD static double epsilon() { return 0x1p-52; }
    };
} // namespace std

#undef SRE_STD

// NVRTC omits cuda_runtime.h's nvcc-only declaration of the CUDA Graph conditional handle intrinsic.
extern "C" __device__ void cudaGraphSetConditional(cudaGraphConditionalHandle handle, unsigned int value);
