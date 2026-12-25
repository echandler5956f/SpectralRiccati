#include "sre/legendre/gauss_legendre_rule.hpp"
#include "sre/legendre/legendre_transform.hpp"
#include "sre/linalg/double_float.hpp"
#include "sre/mapping/grid_mapping.cuh"
#include "sre/runtime/device_buffer.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace sre
{
    namespace
    {
        constexpr int Rho = 2;

        struct Products
        {
            int fields, stages, view_modes;
            const double *in;
            double *values, *modes, *local;

            SRE_HD Products from(long b) const
            {
                const long f = b * fields;
                return {fields,
                        stages,
                        view_modes,
                        in + f * stages,
                        values + f * stages,
                        modes + f * stages,
                        local + f * view_modes * (stages + 1)};
            }
            SRE_MAPPED
            template <class Map>
            SRE_HD void operator()(Map &map) const
            {
                map.transform(Product::Synthesis, in, values, fields);
                map.transform(Product::Analysis, in, modes, fields);
                map.transform(Product::ViewProjection, in, local, fields);
            }
        };

        template <class TransformReal>
        double productDisagreement(int stages)
        {
            constexpr int kBatch = 3, kFields = 5;
            const GaussLegendreRule rule(stages);
            const auto transform = makeLegendreTransform<TransformReal>(rule, Rho);
            const long count = long(kBatch) * kFields * stages,
                       local_count = long(kBatch) * kFields * Rho * (stages + 1);
            std::vector<double> fields(count);
            for (long e = 0; e < count; ++e) fields[e] = std::sin(0.37 * double(e)) + 0.25 * std::cos(1.3 * double(e));
            DeviceBuffer<double> in(count);
            in.upload(fields);
            double worst = 0;
            std::vector<double> outputs[2];
            for (const bool fused : {false, true})
            {
                DeviceBuffer<double> values(count), modes(count), local(local_count);
                const Products program{kFields, stages, Rho, in.data(), values.data(), modes.data(), local.data()};
                GridMapping map(kBatch, *transform);
                map.on(nullptr, {},
                       [&]
                       {
                           if (fused) map.fuse(program);
                           else program(map);
                       });
                SRE_CUDA(cudaDeviceSynchronize());
                for (const DeviceBuffer<double> *out : {&values, &modes, &local})
                {
                    const std::vector<double> host = out->download();
                    outputs[fused].insert(outputs[fused].end(), host.begin(), host.end());
                }
            }
            double scale = 0;
            for (std::size_t e = 0; e < outputs[0].size(); ++e)
            {
                worst = std::max(worst, std::fabs(outputs[1][e] - outputs[0][e]));
                scale = std::max(scale, std::fabs(outputs[0][e]));
            }
            return worst / scale;
        }
    } // namespace

    TEST(TeamMapping, DenseProductsMatchTheTransforms)
    {
        for (const int stages : {32, 33, 64})
        {
            EXPECT_LT(productDisagreement<double>(stages), 1e-14) << stages;
            EXPECT_LT(productDisagreement<DoubleFloat>(stages), 1e-12) << stages;
            EXPECT_LT(productDisagreement<float>(stages), 1e-5) << stages;
        }
    }
} // namespace sre
