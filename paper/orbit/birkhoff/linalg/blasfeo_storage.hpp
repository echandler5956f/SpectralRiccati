#pragma once

#include <blasfeo.h>

#include <cstddef>
#include <cstdlib>
#include <memory>

namespace birkhoff
{
    struct FreeDeleter
    {
        void operator()(void *ptr) const { std::free(ptr); }
    };

    using AlignedMemory = std::unique_ptr<void, FreeDeleter>;

    // Panel-major BLASFEO storage and SIMD microkernels require 64-byte cache-line alignment.
    inline constexpr std::size_t BlasfeoAlignment = 64;

    AlignedMemory allocateAligned(std::size_t bytes);

    class Vector
    {
    public:
        explicit Vector(int size);

        int size() const { return vec_.m; }
        double *data() { return vec_.pa; }
        const double *data() const { return vec_.pa; }
        double &operator[](int i) { return vec_.pa[i]; }
        double operator[](int i) const { return vec_.pa[i]; }

        // Upstream BLASFEO C routines omit const qualifiers on read-only descriptor arguments.
        blasfeo_dvec *get_dvec() const { return const_cast<blasfeo_dvec *>(&vec_); }

    private:
        AlignedMemory memory_;
        blasfeo_dvec vec_;
    };

    class Matrix
    {
    public:
        Matrix(int rows, int cols);

        int rows() const { return mat_.m; }
        int cols() const { return mat_.n; }

        blasfeo_dmat *get_dmat() const { return const_cast<blasfeo_dmat *>(&mat_); }

    private:
        AlignedMemory memory_;
        blasfeo_dmat mat_;
    };

    double dot(const Vector &x, const Vector &y);
    void axpy(double alpha, const Vector &x, Vector &y);
    void scale(double alpha, Vector &x);
    void copy(const Vector &source, Vector &destination);
    void setZero(Vector &x);
} // namespace birkhoff
