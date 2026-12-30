#include "sre/banded/depth_bound_table.hpp"
#include "sre/banded/depth_certificate.cuh"
#include "sre/banded/depth_majorant.cuh"
#include "sre/runtime/cuda_check.hpp"
#include "sre/runtime/device_buffer.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <vector>

namespace sre
{
    namespace
    {
        constexpr int Rho = 2, Depth = 16, Samples = 4096;
        using Tables = DepthBoundTables<Rho, Depth>;

        __device__ void sampleBounds(int sample, float (&norm_bounds)[Rho])
        {
            norm_bounds[0] = 0.02f + 7.0f * float(sample) / Samples;
            norm_bounds[1] = 0.01f * float(sample % 7);
        }

        template <int W>
        __global__ void __launch_bounds__(W) certifyKernel(Tables tables, float *workspace, int *candidates)
        {
            extern __shared__ __align__(16) char scratch[];
            const Team<W> team{int(threadIdx.x), 0xffffffffu, scratch};
            for (int sample = int(blockIdx.x); sample < Samples; sample += int(gridDim.x))
            {
                float norm_bounds[Rho];
                sampleBounds(sample, norm_bounds);
                const int c = teamCertifiedCandidate(team, tables, norm_bounds, kUnitRoundoff<float>,
                                                     workspace + long(blockIdx.x) * Tables::WorkSize);
                if (team.lane == 0) candidates[sample] = c;
                __syncthreads();
            }
        }

        template <int W>
        std::vector<int> certify(const DeviceBuffer<float> &table)
        {
            constexpr int Blocks = 256;
            DeviceBuffer<float> workspace(std::size_t(Blocks) * Tables::WorkSize);
            DeviceBuffer<int> candidates(Samples);
            certifyKernel<W><<<Blocks, W, blockTeamScratch(W)>>>({table.data()}, workspace.data(), candidates.data());
            SRE_CUDA(cudaDeviceSynchronize());
            return candidates.download();
        }

        template <int W>
        void expectAgreement(const DeviceBuffer<float> &table, const std::vector<int> &expected)
        {
            constexpr int Repeats = 40;
            for (int k = 0; k < Repeats; ++k) ASSERT_EQ(certify<W>(table), expected) << W << " lanes, repeat " << k;
        }

        TEST(CertificateTeams, BlocksCertifyLikeWarps)
        {
            const std::vector<float> bounds = depthBoundTable({{Rho, Depth}});
            DeviceBuffer<float> table(bounds.size());
            table.upload(bounds);
            const std::vector<int> expected = certify<kWarpLanes>(table);
            EXPECT_EQ(expected.front(), 0);
            EXPECT_EQ(expected.back(), int(FixedCandidateDepths<Rho, Depth>::Bounded));
            expectAgreement<256>(table, expected);
            expectAgreement<512>(table, expected);
        }
    } // namespace
} // namespace sre
