#include "rule/device_rule.hpp"

#include "sre/runtime/cuda_check.hpp"

namespace sre::legendre
{
    namespace
    {
        constexpr int ThreadsPerBlock = 256;
        constexpr double kPi = 3.14159265358979323846;
        // Tabulating j_{0,k} - pi (k - 1/4) and J_1(j_{0,k})^2 for the first 32 Bessel J_0 zeros bridges into
        // McMahon's and Hankel's asymptotic series below 1.3e-16 relative error without leading-digit cancellation.
        // Both 32-entry tables round 40-digit reference values to IEEE-754 double, and the asymptotic expansions follow
        // DLMF 10.21.19 and 10.17.3.
        constexpr int TabulatedZeros = 32;

        __device__ double besselZeroTail(int k, double beta)
        {
            static const double table[TabulatedZeros] = {
                0.04863106750342784,   0.022290966504172482,  0.014348115539080811,  0.01056198805255697,
                0.0083526039362680651, 0.006906209769611422,  0.0058862181481545995, 0.005128465428405139,
                0.0045434131295639593, 0.0040780959314910425, 0.0036991874832913708, 0.0033846739839734278,
                0.0031194313583755044, 0.0028927263170733287, 0.0026967312123637514, 0.0025256033585736678,
                0.002374893485959285,  0.002241153801149329,  0.0021216712723189117, 0.0020142818287534232,
                0.0019172382186507425, 0.0018291142787953344, 0.00174873442593665,   0.0016751209442484703,
                0.0016074540406723858, 0.0015450412004519734, 0.001487293411221029,  0.0014337065243912839,
                0.0013838465039244499, 0.0013373376484253269, 0.0012938531101266954, 0.0012531072046611491};
            if (k <= TabulatedZeros) return table[k - 1];
            const double r = 0.125 / beta, x = r * r;
            return r * (1.0 + x * (-124.0 / 3.0 +
                                   x * (120928.0 / 15.0 + x * (-401743168.0 / 105.0 + x * (1071187749376.0 / 315.0)))));
        }

        __device__ double besselJ1Squared(int k, double beta)
        {
            static const double table[TabulatedZeros] = {
                0.26951412394191693,   0.1157801385822037,    0.073686351136408215,  0.054037573198116282,
                0.042661429017243091,  0.035242103490996101,  0.030021070103054673,  0.026147391495308089,
                0.023159121824691392,  0.020783829122267858,  0.018850450669317668,  0.017246157569665008,
                0.015893518105923598,  0.01473762609647219,   0.013738465145387118,  0.012866181737615133,
                0.012098051548626798,  0.011416471224491609,  0.010807592791180204,  0.010260372926280763,
                0.0097658971397910505, 0.0093168903876271651, 0.0089073567540019896, 0.0085323101613580829,
                0.0081875703627081552, 0.0078696064697207692, 0.0075754155772976472, 0.0073024276314776409,
                0.0070484301509903626, 0.0068115081310140862, 0.0065899956730273955, 0.0063824367554747262};
            if (k <= TabulatedZeros) return table[k - 1];
            const double y = 1.0 / (beta * beta);
            return (2.0 + y * y *
                              (-7.0 / 24.0 + y * (151.0 / 80.0 + y * (-172913.0 / 8064.0 +
                                                                      y * (461797.0 / 1152.0 +
                                                                           y * (-171497088497.0 / 15206400.0)))))) /
                   (kPi * beta);
        }

        __global__ void asymptoticRule(int stages, RuleArrays out)
        {
            const int j = blockIdx.x * blockDim.x + threadIdx.x;
            if (j >= (stages + 1) / 2) return;
            const int k = j + 1, mirror = stages - 1 - j;
            const double v = 1.0 / (stages + 0.5), v2 = v * v;
            const double beta = kPi * (k - 0.25);
            const double tail = besselZeroTail(k, beta);
            // Near a = 0, internal cancellation in Bogaert's F_m(a) terms costs at most v / 19 ULPs in angle, roughly
            // 60x below the cosine-grid interpolation floor.
            const double a = (beta + tail) * v;
            double sin_a, cos_a;
            sincos(a, &sin_a, &cos_a);
            const double u = cos_a / sin_a, u2 = u * u;
            const double ia = 1.0 / a, ia2 = ia * ia, ia3 = ia2 * ia;
            const double f1 = (u - ia) / 8.0;
            const double f2 = (6.0 * (1.0 + u2) * ia + 25.0 * ia3 - u * (31.0 * u2 + 33.0)) / 384.0;
            const double f3 = u * (2595.0 + u2 * (6350.0 + u2 * 3779.0)) / 15360.0 - 1073.0 / 5120.0 * ia3 * ia2 +
                              (1.0 + u2) * (-(31.0 * u2 + 11.0) / 1024.0 * ia + u / 512.0 * ia2 - 25.0 / 3072.0 * ia3);
            const double offset = v * tail + v2 * (f1 + v2 * (f2 + v2 * f3));
            const double ua = u * a;
            const double w1 = ((ua - 1.0) * ia2 + 1.0) / 8.0;
            const double w2 = ((-27.0 + u2 * (-84.0 - 56.0 * u2)) +
                               ia2 * ((-3.0 * (1.0 - 2.0 * u2) + 6.0 * ua) + ia2 * (81.0 - 31.0 * ua))) /
                              384.0;
            const double w3 = (153.0 / 1024.0 + u2 * (295.0 / 256.0 + u2 * (187.0 / 96.0 + u2 * 151.0 / 160.0))) +
                              ia * (u * (-65.0 / 1024.0 + u2 * (-119.0 / 768.0 + u2 * -35.0 / 384.0)) +
                                    ia * ((5.0 / 512.0 + u2 * (15.0 / 512.0 + u2 * 7.0 / 384.0)) +
                                          ia * (u * (u2 / 512.0 - 13.0 / 1536.0) +
                                                ia * ((-7.0 / 384.0 * u2 + 53.0 / 3072.0) +
                                                      ia * (3749.0 / 15360.0 * u + ia * (-1125.0 / 1024.0))))));
            const double weight = sin_a / (besselJ1Squared(k, beta) * a * (1.0 / v2 + w1 + v2 * (w2 + v2 * w3)));
            double sin_half, cos_half;
            sincos(0.5 * (beta * v + offset), &sin_half, &cos_half);
            const bool middle = j == mirror;
            out.angle_offsets[j] = middle ? 0.0 : offset;
            out.angle_offsets[mirror] = middle ? 0.0 : -offset;
            out.nodes[j] = out.complements[mirror] = middle ? 0.5 : sin_half * sin_half;
            out.nodes[mirror] = out.complements[j] = middle ? 0.5 : cos_half * cos_half;
            out.weights[j] = out.weights[mirror] = weight;
        }

        __global__ void viewWidths(int stages, const double *angle_offsets, const double *nodes, double *view_widths)
        {
            const int view = blockIdx.x * blockDim.x + threadIdx.x;
            if (view > stages / 2) return;
            double width = nodes[0];
            if (view > 0)
            {
                const double spacing = 2.0 * kPi / (2 * stages + 1);
                const double below = (4.0 * view - 1.0) * kPi / (4 * stages + 2) + angle_offsets[view - 1];
                const double gap = spacing + angle_offsets[view] - angle_offsets[view - 1];
                width = sin(below + 0.5 * gap) * sin(0.5 * gap);
            }
            view_widths[view] = view_widths[stages - view] = width;
        }
    } // namespace

    void computeDeviceRule(int stages, RuleArrays arrays, cudaStream_t stream)
    {
        const int half_blocks = ((stages + 1) / 2 + ThreadsPerBlock - 1) / ThreadsPerBlock;
        asymptoticRule<<<half_blocks, ThreadsPerBlock, 0, stream>>>(stages, arrays);
        viewWidths<<<(stages / 2 + ThreadsPerBlock) / ThreadsPerBlock, ThreadsPerBlock, 0, stream>>>(
            stages, arrays.angle_offsets, arrays.nodes, arrays.view_widths);
        SRE_CUDA(cudaGetLastError());
    }
} // namespace sre::legendre
