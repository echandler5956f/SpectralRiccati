if(NOT TARGET sre_rti_controller)
  message(FATAL_ERROR "SRE's flights need the quadrotor controller: configure with -DSRE_BUILD_APPLICATIONS=ON")
endif()

add_library(sre_controller STATIC
  dual_quaternion_state.cpp
  sre_controller.cpp
  tracking_constants.cpp
)
target_compile_options(sre_controller PRIVATE -Wall -Wextra -Wno-unknown-pragmas)
target_link_libraries(sre_controller PUBLIC flight sre_rti_controller)

add_executable(fly_sre fly_sre.cpp)
target_link_libraries(fly_sre PRIVATE sre_controller)
