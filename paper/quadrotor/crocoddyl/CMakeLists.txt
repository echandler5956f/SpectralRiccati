# Crocoddyl's CMake package links OpenMP targets without calling find_package(OpenMP) first.
find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(pinocchio 3.7.0 REQUIRED CONFIG)
find_package(crocoddyl 3.0.1 REQUIRED CONFIG)

add_library(crocoddyl_controller SHARED
  model/quadrotor_actuation.cpp
  model/quadrotor_model.cpp
  model/transported_velocity_residual.cpp
  ocp/quadratic_controls.cpp
  ocp/tracking_problem.cpp
  crocoddyl_controller.cpp
)
target_compile_definitions(crocoddyl_controller PUBLIC COAL_DISABLE_HPP_FCL_WARNINGS)
target_link_libraries(crocoddyl_controller PUBLIC flight crocoddyl::crocoddyl pinocchio::pinocchio)

add_executable(fly_crocoddyl fly_crocoddyl.cpp)
target_link_libraries(fly_crocoddyl PRIVATE crocoddyl_controller)
