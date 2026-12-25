#pragma once

#include "sre/cpu/rows/table_product.hpp"
#include "sre/legendre/dense_product_tables.hpp"

#include <algorithm>
#include <vector>

namespace sre::cpu
{
    // RowTransform evaluates the parity-split dense W-transform and view-projection products of DenseProductTables on
    // one CPU thread, interleaving TableProduct::Fields fields per pass.
    class RowTransform
    {
    public:
        explicit RowTransform(const DenseProductTables &tables)
            : tables_(tables), stages_(tables.stages), half_((tables.stages + 1) / 2), views_(tables.stages + 1),
              half_views_((tables.stages + 2) / 2)
        {
            const std::size_t outputs = std::max(half_, tables.view_modes * half_views_);
            inputs_.resize(2 * kFields * std::size_t(stages_ + 1));
            even_.resize(kFields * outputs);
            odd_.resize(kFields * outputs);
        }

        template <class Field>
        void product(Product product, const Field *in, Field *out, int fields)
        {
            const long out_stride = product == Product::ViewProjection ? long(tables_.view_modes) * views_ : stages_;
            for (int f = 0; f < fields; f += kFields)
            {
                const int count = std::min(kFields, fields - f);
                const Field *from = in + long(f) * stages_;
                Field *to = out + f * out_stride;
                switch (product)
                {
                case Product::Synthesis:
                    evenOdd(static_cast<const double *>(tables_.synthesis), half_, 1, stages_, from, to, count);
                    break;
                case Product::ViewProjection:
                    evenOdd(static_cast<const double *>(tables_.views), half_views_, tables_.view_modes, views_, from,
                            to, count);
                    break;
                case Product::Analysis:
                    analyze(from, to, count);
                    break;
                }
            }
        }

    private:
        static constexpr int kFields = TableProduct::Fields;

        // Shifted Legendre polynomials satisfy P_k(1 - c) = (-1)^k P_k(c), so even and odd mode sums recombine onto
        // mirrored node pairs.
        template <class Field>
        void evenOdd(const double *table, int rows, int groups, int full, const Field *in, Field *out, int fields)
        {
            const int outputs = groups * rows, evens = (stages_ + 1) / 2, odds = stages_ / 2;
            double *even_modes = inputs_.data(), *odd_modes = even_modes + long(kFields) * evens;
            for (int f = 0; f < kFields; ++f)
            {
                const Field *modes = in + long(std::min(f, fields - 1)) * stages_;
                for (int k = 0; k < evens; ++k) even_modes[k * kFields + f] = modes[2 * k];
                for (int k = 0; k < odds; ++k) odd_modes[k * kFields + f] = modes[2 * k + 1];
            }
            const long stride = outputs;
            TableProduct::apply(even_modes, evens, table, 2L * outputs, outputs, even_.data(), stride);
            TableProduct::apply(odd_modes, odds, table + outputs, 2L * outputs, outputs, odd_.data(), stride);
            for (int f = 0; f < fields; ++f)
                for (int g = 0; g < groups; ++g)
                {
                    const double *e = even_.data() + f * stride + long(g) * rows,
                                 *o = odd_.data() + f * stride + long(g) * rows;
                    const double sign = g % 2 ? -1.0 : 1.0;
                    Field *to = out + (long(f) * groups + g) * full;
                    for (int i = 0; i < rows; ++i) to[full - 1 - i] = Field(sign * (e[i] - o[i]));
                    for (int i = 0; i < rows; ++i) to[i] = Field(e[i] + o[i]);
                }
        }

        template <class Field>
        void analyze(const Field *in, Field *out, int fields)
        {
            const long s = stages_;
            double *sums = inputs_.data(), *differences = sums + long(kFields) * half_;
            for (int f = 0; f < kFields; ++f)
            {
                const Field *values = in + std::min(f, fields - 1) * s;
                for (int i = 0; i < half_; ++i)
                {
                    const double x = values[i], y = values[s - 1 - i];
                    sums[i * kFields + f] = x + y;
                    differences[i * kFields + f] = x - y;
                }
            }
            const double *table = static_cast<const double *>(tables_.analysis);
            const long stride = half_;
            TableProduct::apply(sums, half_, table, half_, half_, even_.data(), stride);
            TableProduct::apply(differences, half_, table + long(half_) * half_, half_, half_, odd_.data(), stride);
            for (int f = 0; f < fields; ++f)
            {
                const double *e = even_.data() + f * stride, *o = odd_.data() + f * stride;
                for (int k = 0; k < s; ++k) out[f * s + k] = Field(k % 2 ? o[k / 2] : e[k / 2]);
            }
        }

        DenseProductTables tables_;
        int stages_, half_, views_, half_views_;
        std::vector<double> inputs_, even_, odd_;
    };
} // namespace sre::cpu
