#pragma once

#include "taylor_series.hpp"

#include <Eigen/Core>

#include <array>

namespace flight
{
    template <int Order>
    struct SeriesVector
    {
        std::array<TaylorSeries<Order>, 3> entries{};

        TaylorSeries<Order> &operator[](int axis) { return entries[axis]; }
        const TaylorSeries<Order> &operator[](int axis) const { return entries[axis]; }

        Eigen::Vector3d derivative(int order) const
        {
            return {entries[0].derivative(order), entries[1].derivative(order), entries[2].derivative(order)};
        }

        friend SeriesVector operator*(const TaylorSeries<Order> &scale, const SeriesVector &vector)
        {
            SeriesVector scaled;
            for (int axis = 0; axis < 3; ++axis) scaled[axis] = scale * vector[axis];
            return scaled;
        }
    };

    template <int Order>
    TaylorSeries<Order> dot(const SeriesVector<Order> &lhs, const SeriesVector<Order> &rhs)
    {
        TaylorSeries<Order> sum;
        for (int axis = 0; axis < 3; ++axis) sum += lhs[axis] * rhs[axis];
        return sum;
    }

    template <int Order>
    SeriesVector<Order> cross(const SeriesVector<Order> &lhs, const SeriesVector<Order> &rhs)
    {
        SeriesVector<Order> product;
        product[0] = lhs[1] * rhs[2] - lhs[2] * rhs[1];
        product[1] = lhs[2] * rhs[0] - lhs[0] * rhs[2];
        product[2] = lhs[0] * rhs[1] - lhs[1] * rhs[0];
        return product;
    }

    template <int Order>
    SeriesVector<Order> normalized(const SeriesVector<Order> &vector)
    {
        return reciprocal(squareRoot(dot(vector, vector))) * vector;
    }
} // namespace flight
