#include "sre/legendre/host_legendre.hpp"

#include "dense/dense_tables.hpp"
#include "rule/host_rule.hpp"
#include "sre/legendre/dense_limit.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace sre
{
    HostLegendre::HostLegendre(int stages, int view_modes) : stages_(stages), view_modes_(view_modes)
    {
        if (stages < 1 || stages > DenseMaxStages)
            throw std::invalid_argument("the CPU solver takes 1 to " + std::to_string(DenseMaxStages) + " stages");
        legendre::HostNodes rule = legendre::nodesOf(legendre::computeHostRule(stages));
        nodes_ = std::move(rule.nodes);
        complements_ = std::move(rule.complements);
        weights_ = std::move(rule.weights);
        view_widths_ = std::move(rule.view_widths);
        legendre::DenseTables dense = legendre::buildDenseTables({stages, view_modes});
        synthesis_ = std::move(dense.synthesis);
        analysis_ = std::move(dense.analysis);
        views_ = std::move(dense.view_modes);
    }

    NodeGeometry HostLegendre::geometry() const
    {
        return {stages_, nodes_.data(), complements_.data(), weights_.data(), view_widths_.data()};
    }

    DenseProductTables HostLegendre::tables() const
    {
        return {stages_, view_modes_, ProductReal::Double, synthesis_.data(), analysis_.data(), views_.data()};
    }
} // namespace sre
