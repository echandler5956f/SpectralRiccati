#include "sre/cpu/program/solver_program.hpp"

#include "solver/pendulum_model.cuh"

SRE_EXPORT_CPU_SOLVER(sre::Problem, 2, 16, sre::ResolventStep, float, double)
