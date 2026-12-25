#include "crocoddyl_controller.hpp"

#include "../flight/program/fly.hpp"

int main(int argc, char **argv)
{
    return flight::fly(
        argc, argv, [](const auto &vehicle, const auto &weights, const auto &timing, int intervals)
        { return std::make_unique<crocoddyl_mpc::CrocoddylController>(vehicle, weights, timing, intervals); });
}
