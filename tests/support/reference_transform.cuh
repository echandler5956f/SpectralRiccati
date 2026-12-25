#pragma once

#include "reference_legendre.hpp"

#include "sre/collocation/node_geometry.hpp"
#include "sre/legendre/legendre_transform.hpp"
#include "sre/runtime/device_buffer.hpp"
#include "sre/runtime/launch.hpp"

#include <vector>

namespace sre::test
{
    __global__ inline void denseProductKernel(int rows, int cols, BatchItems fields, const double *matrix,
                                              const double *in, double *out)
    {
        const long t = long(blockIdx.x) * blockDim.x + threadIdx.x;
        const long f = t / rows;
        if (fields.skips(f)) return;
        const int r = int(t % rows);
        double sum = 0;
        for (int c = 0; c < cols; ++c) sum += matrix[long(c) * rows + r] * in[long(f) * cols + c];
        out[long(f) * rows + r] = sum;
    }

    class ReferenceTransform final : public LegendreTransform
    {
    public:
        ReferenceTransform(int stages, int view_modes)
            : stages_(stages), view_modes_(view_modes), rule_(referenceRule(stages)),
              synthesis_(std::size_t(stages) * stages), analysis_(std::size_t(stages) * stages),
              projection_(std::size_t(stages + 1) * view_modes * stages), widths_(std::size_t(stages + 1)),
              weights_(std::size_t(stages)), nodes_(std::size_t(stages)), complements_(std::size_t(stages))
        {
            constexpr int kViewPoints = 16;
            const int s = stages, v = s + 1;
            std::vector<double> w(std::size_t(s) * s), a(std::size_t(s) * s), p(std::size_t(v) * view_modes * s);
            for (int i = 0; i < s; ++i)
            {
                const std::vector<long double> values = legendreValues(s, rule_.nodes[i]);
                for (int k = 0; k < s; ++k)
                {
                    w[std::size_t(k) * s + i] = double(values[k]);
                    a[std::size_t(i) * s + k] = double(rule_.weights[i] * values[k]);
                }
            }
            const ReferenceRule local = referenceRule(kViewPoints);
            for (int j = 0; j < v; ++j)
            {
                const long double start = j == 0 ? 0.0L : rule_.nodes[j - 1];
                for (int r = 0; r < kViewPoints; ++r)
                {
                    const std::vector<long double> global =
                        legendreValues(s, start + rule_.view_widths[j] * local.nodes[r]);
                    const std::vector<long double> own = legendreValues(view_modes, local.nodes[r]);
                    for (int k = 0; k < view_modes; ++k)
                        for (int l = 0; l < s; ++l)
                            p[std::size_t(l) * v * view_modes + std::size_t(k) * v + j] +=
                                double(local.weights[r] * own[k] * global[l]);
                }
            }
            synthesis_.upload(w);
            analysis_.upload(a);
            projection_.upload(p);
            std::vector<double> widths(v);
            for (int j = 0; j < v; ++j) widths[j] = double(rule_.view_widths[j]);
            widths_.upload(widths);
            std::vector<double> weights(s);
            for (int i = 0; i < s; ++i) weights[i] = double(rule_.weights[i]);
            weights_.upload(weights);
            std::vector<double> nodes(s), complements(s);
            for (int i = 0; i < s; ++i)
            {
                nodes[i] = double(rule_.nodes[i]);
                complements[i] = double(1.0L - rule_.nodes[i]);
            }
            nodes_.upload(nodes);
            complements_.upload(complements);
        }

        void synthesize(const double *modes, double *values, const BatchItems &fields, char *,
                        cudaStream_t stream) const override
        {
            run(synthesis_.data(), stages_, modes, values, fields, stream);
        }
        void analyze(const double *values, double *modes, const BatchItems &fields, char *,
                     cudaStream_t stream) const override
        {
            run(analysis_.data(), stages_, values, modes, fields, stream);
        }
        void projectViews(const double *modes, double *local, const BatchItems &fields, char *,
                          cudaStream_t stream) const override
        {
            run(projection_.data(), (stages_ + 1) * view_modes_, modes, local, fields, stream);
        }

        const ReferenceRule &get_rule() const { return rule_; }
        NodeGeometry get_geometry() const
        {
            return {stages_, nodes_.data(), complements_.data(), weights_.data(), widths_.data()};
        }

    private:
        void run(const double *matrix, int rows, const double *in, double *out, const BatchItems &fields,
                 cudaStream_t stream) const
        {
            denseProductKernel<<<blocksFor(rows * fields.count), kThreadsPerBlock, 0, stream>>>(rows, stages_, fields,
                                                                                                matrix, in, out);
        }

        int stages_;
        int view_modes_;
        ReferenceRule rule_;
        DeviceBuffer<double> synthesis_, analysis_, projection_, widths_, weights_, nodes_, complements_;
    };
} // namespace sre::test
