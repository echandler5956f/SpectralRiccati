#include "sre/legendre/legendre_transform.hpp"

#include "dense/dense_transform.hpp"
#include "fast/fast_transform.hpp"
#include "sre/legendre/dense_limit.hpp"

#include <stdexcept>
#include <type_traits>

namespace sre
{
    template <class Real>
    std::unique_ptr<LegendreTransform> makeLegendreTransform(const GaussLegendreRule &rule, int view_modes)
    {
        if (view_modes < 1) throw std::invalid_argument("makeLegendreTransform: at least one local mode per view");
        if (rule.get_stage_count() <= DenseMaxStages)
            return std::make_unique<legendre::DenseTransform<Real>>(
                legendre::DenseShape{rule.get_stage_count(), view_modes});
        if (std::is_same_v<Real, float>)
            throw std::invalid_argument("makeLegendreTransform: FP32 products exist up to DenseMaxStages stages only");
        return std::make_unique<legendre::FastTransform>(rule, view_modes);
    }

    template std::unique_ptr<LegendreTransform> makeLegendreTransform<double>(const GaussLegendreRule &, int);
    template std::unique_ptr<LegendreTransform> makeLegendreTransform<DoubleFloat>(const GaussLegendreRule &, int);
    template std::unique_ptr<LegendreTransform> makeLegendreTransform<float>(const GaussLegendreRule &, int);
} // namespace sre
