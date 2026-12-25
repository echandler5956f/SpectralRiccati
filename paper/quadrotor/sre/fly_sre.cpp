#include "sre_controller.hpp"

#include "../flight/program/fly.hpp"

int main(int argc, char **argv)
{
    return flight::fly(argc, argv, [](const auto &vehicle, const auto &weights, const auto &timing, int stages)
                       { return std::make_unique<sre_mpc::SreController>(vehicle, weights, timing, stages); });
}
