#pragma once

#include "sre/legendre/dense_product_tables.hpp"
#include "sre/linalg/double_float.hpp"
#include "sre/runtime/entry_runs.hpp"
#include "sre/runtime/load_batches.hpp"
#include "sre/team/team.cuh"

#include <type_traits>

namespace sre
{
    // Small and medium dense Legendre transforms in (7) and (46) are bound by memory bandwidth. Grouping fields into
    // aligned vector packs amortizes each scalar table load across PackFields fused multiply-adds, while Legendre
    // reflection symmetry halves the mode loop in synthesis, analysis, and view projection.
    template <class Real>
    inline constexpr int PackFields = WidestRun<Real>;
    template <class Real>
    using FieldPack = EntryRun<PackFields<Real>, Real>;

    SRE_HD int fieldPacks(int fields, int pack_fields) { return (fields + pack_fields - 1) / pack_fields; }

    template <class Field, class Real>
    SRE_HD Field denseEntry(Real sum)
    {
        if constexpr (std::is_same_v<Real, DoubleFloat>) return Field(double(sum));
        else return Field(sum);
    }

    SRE_HD unsigned long denseStagingBytes(const DenseProductTables &tables, int fields)
    {
        return (unsigned long)(fieldPacks(fields, PackFields<double>)) * (tables.stages + 1) *
               sizeof(FieldPack<double>);
    }

    template <class Real, int W, class Value>
    __device__ void stagePacks(const Team<W> &team, int fields, int nodes, FieldPack<Real> *staged, Value &&value)
    {
        constexpr int P = PackFields<Real>;
        team.forRange(0, fieldPacks(fields, P) * nodes,
                      [&](int item)
                      {
                          const int pack = item / nodes, i = item % nodes;
                          FieldPack<Real> values;
#pragma unroll
                          for (int u = 0; u < P; ++u)
                              values.v[u] = Real(value(pack * P + u < fields ? pack * P + u : fields - 1, i));
                          staged[item] = values;
                      });
        team.sync();
    }

    template <class Real, class Field, int W>
    __device__ void evenOddProduct(const Team<W> &team, const Real *table, int stages, int rows, int groups, int full,
                                   const Field *in, Field *out, int fields, FieldPack<Real> *staged)
    {
        constexpr int P = PackFields<Real>;
        stagePacks(team, fields, stages, staged, [&](int f, int k) { return in[long(f) * stages + k]; });
        const int table_rows = groups * rows;
        team.forRange(0, fieldPacks(fields, P) * table_rows,
                      [&](int item)
                      {
                          const int pack = item / table_rows, row = item % table_rows, g = row / rows, i = row % rows;
                          const FieldPack<Real> *x = staged + long(pack) * stages;
                          const Real *column = table + row;
                          Real even[P] = {}, odd[P] = {};
                          auto add = [&](int k, Real *sum)
                          {
                              const Real entry = column[k * table_rows];
                              const FieldPack<Real> values = x[k];
#pragma unroll
                              for (int u = 0; u < P; ++u) sum[u] = multiplyAdd(entry, values.v[u], sum[u]);
                          };
                          forBatches(stages / 2,
                                     [&](int pair)
                                     {
                                         add(2 * pair, even);
                                         add(2 * pair + 1, odd);
                                     });
                          if (stages % 2) add(stages - 1, even);
#pragma unroll
                          for (int u = 0; u < P; ++u)
                          {
                              const int f = pack * P + u;
                              if (f >= fields) break;
                              Field *field = out + (long(f) * groups + g) * full;
                              field[i] = denseEntry<Field>(even[u] + odd[u]);
                              if (full - 1 - i != i)
                                  field[full - 1 - i] = denseEntry<Field>(g % 2 ? odd[u] - even[u] : even[u] - odd[u]);
                          }
                      });
        team.sync();
    }

    template <class Real, class Field, int W>
    __device__ void foldedProduct(const Team<W> &team, const Real *table, int stages, const Field *in, Field *out,
                                  int fields, FieldPack<Real> *staged)
    {
        constexpr int P = PackFields<Real>;
        const int half = (stages + 1) / 2;
        stagePacks(team, fields, 2 * half, staged,
                   [&](int f, int node)
                   {
                       const int i = node % half;
                       const Field *field = in + long(f) * stages;
                       return node < half ? field[i] + field[stages - 1 - i] : field[i] - field[stages - 1 - i];
                   });
        team.forRange(0, fieldPacks(fields, P) * 2 * half,
                      [&](int item)
                      {
                          const int pack = item / (2 * half), parity = item / half % 2, m = item % half;
                          const int mode = 2 * m + parity;
                          if (mode >= stages) return;
                          const FieldPack<Real> *x = staged + (long(pack) * 2 + parity) * half;
                          const Real *column = table + parity * half * half + m;
                          Real sum[P] = {};
                          forBatches(half,
                                     [&](int i)
                                     {
                                         const Real entry = column[i * half];
                                         const FieldPack<Real> values = x[i];
#pragma unroll
                                         for (int u = 0; u < P; ++u) sum[u] = multiplyAdd(entry, values.v[u], sum[u]);
                                     });
#pragma unroll
                          for (int u = 0; u < P; ++u)
                              if (pack * P + u < fields)
                                  out[long(pack * P + u) * stages + mode] = denseEntry<Field>(sum[u]);
                      });
        team.sync();
    }

    template <class Real, class Field, int W>
    __device__ void denseProductIn(const Team<W> &team, const DenseProductTables &tables, Product product,
                                   const Field *in, Field *out, int fields, char *staged)
    {
        const int s = tables.stages, half_nodes = (s + 1) / 2, half_views = (s + 2) / 2;
        FieldPack<Real> *packs = reinterpret_cast<FieldPack<Real> *>(staged);
        switch (product)
        {
        case Product::Synthesis:
            return evenOddProduct(team, static_cast<const Real *>(tables.synthesis), s, half_nodes, 1, s, in, out,
                                  fields, packs);
        case Product::Analysis:
            return foldedProduct(team, static_cast<const Real *>(tables.analysis), s, in, out, fields, packs);
        case Product::ViewProjection:
            return evenOddProduct(team, static_cast<const Real *>(tables.views), s, half_views, tables.view_modes,
                                  s + 1, in, out, fields, packs);
        }
    }

    template <class Field, int W>
    __device__ void denseProduct(const Team<W> &team, const DenseProductTables &tables, Product product,
                                 const Field *in, Field *out, int fields, char *staged)
    {
        switch (tables.real)
        {
        case ProductReal::Double:
            return denseProductIn<double>(team, tables, product, in, out, fields, staged);
        case ProductReal::DoubleFloat:
            return denseProductIn<DoubleFloat>(team, tables, product, in, out, fields, staged);
        case ProductReal::Float:
            return denseProductIn<float>(team, tables, product, in, out, fields, staged);
        }
    }
} // namespace sre
