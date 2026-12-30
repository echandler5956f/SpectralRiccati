#pragma once

#include "sre/linalg/double_float.hpp"
#include "sre/runtime/batch_mask.hpp"
#include "sre/runtime/load_batches.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <type_traits>

namespace sre::legendre
{
    // Splitting the inner Legendre summation across eight warps breaks serial FMA dependency chains while saturating
    // FP64 throughput. Each warp stages field strips into its shared-memory slice and reuses that region for final
    // cross-warp partial sums.
    inline constexpr int LanesPerWarp = 32;
    inline constexpr int Slices = 8;

    template <class Real, int F>
    struct alignas(F * sizeof(Real) < 16 ? F * sizeof(Real) : 16) FieldValues
    {
        Real value[F];
    };

    inline constexpr int ChunkEntries = 2 * LanesPerWarp;

    template <class Real, int F>
    struct ProductShared
    {
        static constexpr std::size_t StagedBytes = sizeof(FieldValues<Real, F>) * ChunkEntries;
        static constexpr std::size_t PartialBytes = sizeof(Real) * 2 * F * LanesPerWarp;
        static constexpr std::size_t WarpBytes = StagedBytes > PartialBytes ? StagedBytes : PartialBytes;
        static constexpr std::size_t Bytes = Slices * WarpBytes;

        template <class T>
        __device__ static T *region(unsigned char *shared, int slice)
        {
            return reinterpret_cast<T *>(shared + slice * WarpBytes);
        }
    };

    template <int F>
    __device__ unsigned liveFields(const BatchItems &fields, int first)
    {
        const long remaining = fields.count - first;
        unsigned live = remaining >= F ? (1u << F) - 1 : (1u << remaining) - 1;
        if (!fields.mask.flags) return live;
        const int per_problem = int(fields.per_problem);
        int problem = first / per_problem, offset = first % per_problem;
#pragma unroll
        for (int c = 0; c < F; ++c)
        {
            if (!fields.mask.keeps(problem)) live &= ~(1u << c);
            if (++offset == per_problem) offset = 0, ++problem;
        }
        return live;
    }

    __device__ inline int sliceBegin(int count, int slice) { return int(long(count) * slice / Slices); }

    template <class Real, int F, class Value>
    __device__ void stageFields(int lane, FieldValues<Real, F> *staged, int count, Value &&value)
    {
        forStagedBatches((F * count - lane + LanesPerWarp - 1) / LanesPerWarp,
                         [&](int i) { return value((lane + i * LanesPerWarp) % F, (lane + i * LanesPerWarp) / F); },
                         [&](int i, Real x)
                         { staged[(lane + i * LanesPerWarp) / F].value[(lane + i * LanesPerWarp) % F] = x; });
    }

    struct EvenOddShape
    {
        int inner;
        int rows;
        int groups;
        int full;
    };

    template <class Field, class Real>
    __device__ Field fieldEntry(Real sum)
    {
        if constexpr (std::is_same_v<Real, DoubleFloat>) return Field(double(sum));
        else return Field(sum);
    }

    template <class Real, int F, class Field>
    __global__ void __launch_bounds__(Slices *LanesPerWarp)
        evenOddProduct(EvenOddShape shape, const Real *matrix, const Field *in, Field *out, BatchItems fields)
    {
        __shared__ __align__(16) unsigned char shared[ProductShared<Real, F>::Bytes];
        const int first = blockIdx.y * F;
        const unsigned live = liveFields<F>(fields, first);
        if (!live) return;
        const int lane = threadIdx.x % LanesPerWarp, slice = threadIdx.x / LanesPerWarp;
        const int table_rows = shape.groups * shape.rows;
        const int row = blockIdx.x * LanesPerWarp + lane;
        const int pairs = (shape.inner + 1) / 2;
        using Shared = ProductShared<Real, F>;
        auto *staged = Shared::template region<FieldValues<Real, F>>(shared, slice);
        Real even[F] = {}, odd[F] = {};
        for (int chunk = sliceBegin(pairs, slice), end = sliceBegin(pairs, slice + 1); chunk < end;
             chunk += ChunkEntries / 2)
        {
            const int count = min(ChunkEntries / 2, end - chunk);
            const int entries = min(2 * count, shape.inner - 2 * chunk);
            __syncwarp();
            stageFields(
                lane, staged, entries, [&](int c, int j)
                { return live >> c & 1u ? Real(in[std::size_t(first + c) * shape.inner + 2 * chunk + j]) : Real(0); });
            __syncwarp();
            if (row >= table_rows) continue;
            for (int p = 0; p < count; ++p)
            {
                const int k = 2 * (chunk + p);
                const Real even_entry = matrix[std::size_t(k) * table_rows + row];
                const FieldValues<Real, F> even_values = staged[2 * p];
#pragma unroll
                for (int c = 0; c < F; ++c) even[c] = multiplyAdd(even_entry, even_values.value[c], even[c]);
                if (k + 1 >= shape.inner) continue;
                const Real odd_entry = matrix[std::size_t(k + 1) * table_rows + row];
                const FieldValues<Real, F> odd_values = staged[2 * p + 1];
#pragma unroll
                for (int c = 0; c < F; ++c) odd[c] = multiplyAdd(odd_entry, odd_values.value[c], odd[c]);
            }
        }
        __syncwarp();
        auto *partial = Shared::template region<Real[F][LanesPerWarp]>(shared, slice);
#pragma unroll
        for (int c = 0; c < F; ++c) partial[0][c][lane] = even[c], partial[1][c][lane] = odd[c];
        __syncthreads();
        for (int e = threadIdx.x; e < F * LanesPerWarp; e += blockDim.x)
        {
            const int c = e / LanesPerWarp, r = blockIdx.x * LanesPerWarp + e % LanesPerWarp;
            if (r >= table_rows || !(live >> c & 1u)) continue;
            Real sum_even = Real(0), sum_odd = Real(0);
            for (int w = 0; w < Slices; ++w)
            {
                const auto *sums = Shared::template region<Real[F][LanesPerWarp]>(shared, w);
                sum_even += sums[0][c][e % LanesPerWarp], sum_odd += sums[1][c][e % LanesPerWarp];
            }
            const int group = r / shape.rows, i = r % shape.rows, mirror = shape.full - 1 - i;
            Field *field = out + (std::size_t(first + c) * shape.groups + group) * shape.full;
            field[i] = fieldEntry<Field>(sum_even + sum_odd);
            if (mirror != i) field[mirror] = fieldEntry<Field>(group % 2 ? sum_odd - sum_even : sum_even - sum_odd);
        }
    }

    struct FoldedShape
    {
        int stages;
        int half_nodes;
        int half_modes;
    };

    template <class Real, int F, class Field>
    __global__ void __launch_bounds__(Slices *LanesPerWarp)
        foldedProduct(FoldedShape shape, const Real *matrix, const Field *in, Field *out, BatchItems fields)
    {
        __shared__ __align__(16) unsigned char shared[ProductShared<Real, F>::Bytes];
        const int first = blockIdx.y * F;
        const unsigned live = liveFields<F>(fields, first);
        if (!live) return;
        const int parity = blockIdx.x % 2, tile = blockIdx.x / 2;
        const int lane = threadIdx.x % LanesPerWarp, slice = threadIdx.x / LanesPerWarp;
        const int m = tile * LanesPerWarp + lane;
        using Shared = ProductShared<Real, F>;
        auto *folded = Shared::template region<FieldValues<Real, F>>(shared, slice);
        Real sum[F] = {};
        for (int chunk = sliceBegin(shape.half_nodes, slice), end = sliceBegin(shape.half_nodes, slice + 1);
             chunk < end; chunk += ChunkEntries)
        {
            const int count = min(ChunkEntries, end - chunk);
            __syncwarp();
            stageFields(lane, folded, count,
                        [&](int c, int j)
                        {
                            const Field *field = in + std::size_t(first + c) * shape.stages;
                            const int i = chunk + j;
                            return live >> c & 1u ? Real(parity ? field[i] - field[shape.stages - 1 - i]
                                                                : field[i] + field[shape.stages - 1 - i])
                                                  : Real(0);
                        });
            __syncwarp();
            if (2 * m + parity >= shape.stages) continue;
            for (int j = 0; j < count; ++j)
            {
                const Real entry = matrix[(std::size_t(parity) * shape.half_nodes + chunk + j) * shape.half_modes + m];
                const FieldValues<Real, F> values = folded[j];
#pragma unroll
                for (int c = 0; c < F; ++c) sum[c] = multiplyAdd(entry, values.value[c], sum[c]);
            }
        }
        __syncwarp();
        auto *partial = Shared::template region<Real[LanesPerWarp]>(shared, slice);
#pragma unroll
        for (int c = 0; c < F; ++c) partial[c][lane] = sum[c];
        __syncthreads();
        for (int e = threadIdx.x; e < F * LanesPerWarp; e += blockDim.x)
        {
            const int c = e / LanesPerWarp, mode = 2 * (tile * LanesPerWarp + e % LanesPerWarp) + parity;
            if (mode >= shape.stages || !(live >> c & 1u)) continue;
            Real total = Real(0);
            for (int w = 0; w < Slices; ++w)
                total += Shared::template region<Real[LanesPerWarp]>(shared, w)[c][e % LanesPerWarp];
            out[std::size_t(first + c) * shape.stages + mode] = fieldEntry<Field>(total);
        }
    }
} // namespace sre::legendre
