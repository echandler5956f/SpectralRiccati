#include "sre/legendre/gauss_legendre_rule.hpp"

#include "rule/device_rule.hpp"
#include "rule/host_rule.hpp"
#include "sre/legendre/dense_limit.hpp"

#include <stdexcept>
#include <vector>

namespace sre
{
    GaussLegendreRule::GaussLegendreRule(int stages)
        : stages_(stages), nodes_(stages), complements_(stages), weights_(stages), view_widths_(stages + 1),
          angle_offsets_(stages)
    {
        if (stages < 1) throw std::invalid_argument("GaussLegendreRule: at least one stage");
        // Closed-form GPU asymptotics reach full double precision above DenseMaxStages, whereas smaller rules use
        // long-double host Newton iteration.
        if (stages > DenseMaxStages)
        {
            legendre::computeDeviceRule(
                stages,
                {angle_offsets_.data(), nodes_.data(), complements_.data(), weights_.data(), view_widths_.data()},
                nullptr);
            SRE_CUDA(cudaDeviceSynchronize());
            return;
        }
        const legendre::HostRule rule = legendre::computeHostRule(stages);
        const legendre::HostNodes host = legendre::nodesOf(rule);
        nodes_.upload(host.nodes);
        complements_.upload(host.complements);
        weights_.upload(host.weights);
        view_widths_.upload(host.view_widths);
        angle_offsets_.upload(std::vector<double>(rule.angle_offsets.begin(), rule.angle_offsets.end()));
    }
} // namespace sre
