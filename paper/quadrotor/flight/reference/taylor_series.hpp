#pragma once

#include <array>
#include <cmath>
#include <utility>

namespace flight
{
    template <int Order>
    struct TaylorSeries
    {
        std::array<double, Order + 1> coefficients{};

        TaylorSeries() = default;
        TaylorSeries(double constant) { coefficients[0] = constant; }

        static TaylorSeries fromDerivatives(const std::array<double, Order + 1> &derivatives)
        {
            TaylorSeries series;
            double factorial = 1.0;
            for (int degree = 0; degree <= Order; ++degree)
            {
                if (degree > 1) factorial *= degree;
                series.coefficients[degree] = derivatives[degree] / factorial;
            }
            return series;
        }

        static TaylorSeries time(double value)
        {
            TaylorSeries series(value);
            series.coefficients[1] = 1.0;
            return series;
        }

        double value() const { return coefficients[0]; }

        double derivative(int order) const
        {
            double factorial = 1.0;
            for (int index = 2; index <= order; ++index) factorial *= index;
            return factorial * coefficients[order];
        }

        TaylorSeries &operator+=(const TaylorSeries &other)
        {
            for (int degree = 0; degree <= Order; ++degree) coefficients[degree] += other.coefficients[degree];
            return *this;
        }

        TaylorSeries &operator-=(const TaylorSeries &other)
        {
            for (int degree = 0; degree <= Order; ++degree) coefficients[degree] -= other.coefficients[degree];
            return *this;
        }

        TaylorSeries &operator*=(double scale)
        {
            for (double &coefficient : coefficients) coefficient *= scale;
            return *this;
        }

        friend TaylorSeries operator+(TaylorSeries lhs, const TaylorSeries &rhs) { return lhs += rhs; }
        friend TaylorSeries operator-(TaylorSeries lhs, const TaylorSeries &rhs) { return lhs -= rhs; }
        friend TaylorSeries operator*(double scale, TaylorSeries series) { return series *= scale; }

        friend TaylorSeries operator*(const TaylorSeries &lhs, const TaylorSeries &rhs)
        {
            TaylorSeries product;
            for (int degree = 0; degree <= Order; ++degree)
                for (int part = 0; part <= degree; ++part)
                    product.coefficients[degree] += lhs.coefficients[part] * rhs.coefficients[degree - part];
            return product;
        }
    };

    template <int Order>
    TaylorSeries<Order> reciprocal(const TaylorSeries<Order> &series)
    {
        TaylorSeries<Order> result(1.0 / series.value());
        for (int degree = 1; degree <= Order; ++degree)
        {
            double known = 0.0;
            for (int part = 1; part <= degree; ++part)
                known += series.coefficients[part] * result.coefficients[degree - part];
            result.coefficients[degree] = -known / series.value();
        }
        return result;
    }

    template <int Order>
    TaylorSeries<Order> squareRoot(const TaylorSeries<Order> &series)
    {
        TaylorSeries<Order> result(std::sqrt(series.value()));
        for (int degree = 1; degree <= Order; ++degree)
        {
            double known = 0.0;
            for (int part = 1; part < degree; ++part)
                known += result.coefficients[part] * result.coefficients[degree - part];
            result.coefficients[degree] = (series.coefficients[degree] - known) / (2.0 * result.value());
        }
        return result;
    }

    template <int Order>
    std::pair<TaylorSeries<Order>, TaylorSeries<Order>> sineCosine(const TaylorSeries<Order> &angle)
    {
        TaylorSeries<Order> sine(std::sin(angle.value())), cosine(std::cos(angle.value()));
        for (int degree = 1; degree <= Order; ++degree)
        {
            double sine_sum = 0.0, cosine_sum = 0.0;
            for (int part = 1; part <= degree; ++part)
            {
                const double derivative = part * angle.coefficients[part];
                sine_sum += derivative * cosine.coefficients[degree - part];
                cosine_sum -= derivative * sine.coefficients[degree - part];
            }
            sine.coefficients[degree] = sine_sum / degree;
            cosine.coefficients[degree] = cosine_sum / degree;
        }
        return {sine, cosine};
    }
} // namespace flight
