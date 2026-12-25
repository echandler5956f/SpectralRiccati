#include "blasfeo_storage.hpp"

#include <new>

namespace birkhoff
{
    AlignedMemory allocateAligned(std::size_t bytes)
    {
        const std::size_t padded = (bytes + BlasfeoAlignment - 1) / BlasfeoAlignment * BlasfeoAlignment;
        void *ptr = std::aligned_alloc(BlasfeoAlignment, padded);
        if (ptr == nullptr) throw std::bad_alloc();
        return AlignedMemory(ptr);
    }

    Vector::Vector(int size) : memory_(allocateAligned(blasfeo_memsize_dvec(size)))
    {
        blasfeo_create_dvec(size, &vec_, memory_.get());
    }

    Matrix::Matrix(int rows, int cols) : memory_(allocateAligned(blasfeo_memsize_dmat(rows, cols)))
    {
        blasfeo_create_dmat(rows, cols, &mat_, memory_.get());
    }

    double dot(const Vector &x, const Vector &y) { return blasfeo_ddot(x.size(), x.get_dvec(), 0, y.get_dvec(), 0); }

    void axpy(double alpha, const Vector &x, Vector &y)
    {
        blasfeo_daxpy(x.size(), alpha, x.get_dvec(), 0, y.get_dvec(), 0, y.get_dvec(), 0);
    }

    void scale(double alpha, Vector &x) { blasfeo_dvecsc(x.size(), alpha, x.get_dvec(), 0); }

    void copy(const Vector &source, Vector &destination)
    {
        blasfeo_dveccp(source.size(), source.get_dvec(), 0, destination.get_dvec(), 0);
    }

    void setZero(Vector &x) { blasfeo_dvecse(x.size(), 0.0, x.get_dvec(), 0); }
} // namespace birkhoff
