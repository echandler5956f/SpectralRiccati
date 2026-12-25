add_library(flight SHARED
  control/command_source.cpp
  program/fly.cpp
  program/options.cpp
  reference/flatness.cpp
  reference/fourier_curve.cpp
  reference/reference.cpp
  scoring/solve_summary.cpp
  scoring/trace.cpp
  scoring/tracking_error.cpp
  shooting/shooting_plan.cpp
  simulation/lockstep_flight.cpp
  simulation/realtime_flight.cpp
  simulation/simulator.cpp
  vehicle/rigid_body.cpp
)
target_compile_options(flight PRIVATE -Wall -Wextra)
# Fixing Eigen alignment at 16 bytes keeps matrix memory layouts ABI-compatible with controller libraries compiled
# under -march=native.
target_compile_definitions(flight PUBLIC EIGEN_MAX_ALIGN_BYTES=16 EIGEN_MAX_STATIC_ALIGN_BYTES=16)
target_link_libraries(flight PUBLIC Eigen3::Eigen Threads::Threads)
