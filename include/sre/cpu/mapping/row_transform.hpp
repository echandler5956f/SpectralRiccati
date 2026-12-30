#pragma once

#include "sre/cpu/rows/table_product.hpp"
#include "sre/cpu/runtime/thread_scratch.hpp"
#include "sre/legendre/dense_product_tables.hpp"

#include <algorithm>
#include <cstddef>

namespace sre::cpu
{
    // RowTransform evaluates the parity-split dense W-transform and view-projection products of DenseProductTables
    // across L1-resident column tiles, optionally distributing the split, tile-multiply, and recombination steps across
    // worker threads.
    class RowTransform
    {
    public:
        explicit RowTransform(const DenseProductTables &tables)
            : tables_(tables), stages_(tables.stages), half_((tables.stages + 1) / 2), views_(tables.stages + 1),
              half_views_((tables.stages + 2) / 2)
        {
        }

        template <class Field>
        void product(Product product, const Field *in, Field *out, int fields) const
        {
            this->product(product, in, out, fields,
                          [](int count, auto &&task)
                          {
                              for (int index = 0; index < count; ++index) task(index);
                          });
        }
        template <class Field, class Share>
        void product(Product product, const Field *in, Field *out, int fields, Share &&share) const
        {
            const Halves halves = halvesOf(product);
            const int groups = (fields + kFields - 1) / kFields, tiles = TableProduct::tiles(halves.outputs);
            const long inputs = long(kFields) * halves.evens, sums = long(kFields) * halves.outputs;
            const std::size_t entries = std::size_t(groups) * 2 * (inputs + sums);
            double *staged = reinterpret_cast<double *>(threadScratch(entries * sizeof(double))),
                   *results = staged + groups * 2 * inputs;
            share(groups,
                  [&](int group)
                  {
                      double *even = staged + group * 2 * inputs;
                      for (int f = 0; f < kFields; ++f)
                          split(product, in + long(std::min(group * kFields + f, fields - 1)) * stages_, f, even,
                                even + inputs);
                  });
            share(2 * tiles,
                  [&](int task)
                  {
                      const int odd = task / tiles;
                      for (int group = 0; group < groups; ++group)
                          TableProduct::applyTile(staged + (group * 2 + odd) * inputs, odd ? halves.odds : halves.evens,
                                                  odd ? halves.odd_table : halves.even_table, halves.step,
                                                  halves.outputs, task % tiles, results + (group * 2 + odd) * sums,
                                                  halves.outputs);
                  });
            share(fields,
                  [&](int f)
                  {
                      const double *even = results + f / kFields * 2 * sums + long(f % kFields) * halves.outputs;
                      if (product == Product::Analysis) interleave(even, even + sums, out + long(f) * stages_);
                      else if (product == Product::Synthesis)
                          mirror(even, even + sums, half_, 1, stages_, out + long(f) * stages_);
                      else
                          mirror(even, even + sums, half_views_, tables_.view_modes, views_,
                                 out + long(f) * tables_.view_modes * views_);
                  });
        }

    private:
        static constexpr int kFields = TableProduct::Fields;

        struct Halves
        {
            const double *even_table, *odd_table;
            long step;
            int evens, odds, outputs;
        };
        Halves halvesOf(Product product) const
        {
            if (product == Product::Analysis)
            {
                const double *table = static_cast<const double *>(tables_.analysis);
                return {table, table + long(half_) * half_, half_, half_, half_, half_};
            }
            const bool views = product == Product::ViewProjection;
            const double *table = static_cast<const double *>(views ? tables_.views : tables_.synthesis);
            const int outputs = views ? tables_.view_modes * half_views_ : half_;
            return {table, table + outputs, 2L * outputs, (stages_ + 1) / 2, stages_ / 2, outputs};
        }

        template <class Field>
        void split(Product product, const Field *field, int f, double *even, double *odd) const
        {
            if (product == Product::Analysis)
                for (int i = 0; i < half_; ++i)
                {
                    const double x = field[i], y = field[stages_ - 1 - i];
                    even[i * kFields + f] = x + y;
                    odd[i * kFields + f] = x - y;
                }
            else
            {
                for (int k = 0; k < (stages_ + 1) / 2; ++k) even[k * kFields + f] = field[2 * k];
                for (int k = 0; k < stages_ / 2; ++k) odd[k * kFields + f] = field[2 * k + 1];
            }
        }
        template <class Field>
        void interleave(const double *even, const double *odd, Field *out) const
        {
            for (int k = 0; k < stages_; ++k) out[k] = Field(k % 2 ? odd[k / 2] : even[k / 2]);
        }
        // Shifted Legendre polynomials satisfy P_k(1 - c) = (-1)^k P_k(c), so even and odd mode sums recombine onto
        // mirrored node pairs.
        template <class Field>
        void mirror(const double *even, const double *odd, int rows, int groups, int full, Field *out) const
        {
            for (int g = 0; g < groups; ++g)
            {
                const double *e = even + long(g) * rows, *o = odd + long(g) * rows;
                const double sign = g % 2 ? -1.0 : 1.0;
                Field *to = out + long(g) * full;
                for (int i = 0; i < rows; ++i) to[full - 1 - i] = Field(sign * (e[i] - o[i]));
                for (int i = 0; i < rows; ++i) to[i] = Field(e[i] + o[i]);
            }
        }

        DenseProductTables tables_;
        int stages_, half_, views_, half_views_;
    };
} // namespace sre::cpu
