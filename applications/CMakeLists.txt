# Each lattice pair in SRE_RTI_PAIRS compiles in its own translation unit so NVCC instantiates controller templates in
# parallel.
set(SRE_RTI_PAIRS "2_16" CACHE STRING "(rho, s_j) pairs of the RTI controller, as rho_sj;rho_sj;...")
set(rti_pairs_directory ${CMAKE_CURRENT_BINARY_DIR}/rti_pairs)
set(rti_pair_sources "")
set(rti_pair_types "")
foreach(pair ${SRE_RTI_PAIRS})
  string(REPLACE "_" ";" sizes ${pair})
  list(GET sizes 0 RHO)
  list(GET sizes 1 DEPTH)
  configure_file(quadrotor/controller/rti_controller_pair.cu.in ${rti_pairs_directory}/rti_controller_${pair}.cu @ONLY)
  list(APPEND rti_pair_sources ${rti_pairs_directory}/rti_controller_${pair}.cu)
  list(APPEND rti_pair_types "LatticePair<${RHO}, ${DEPTH}>")
endforeach()
list(JOIN rti_pair_types ", " SRE_RTI_PAIR_TYPES)
configure_file(quadrotor/controller/compiled_pairs.hpp.in ${rti_pairs_directory}/compiled_pairs.hpp @ONLY)

if("cpu" IN_LIST SRE_BACKENDS)
  add_library(sre_cpu_rti_controller STATIC quadrotor/cpu/cpu_rti_factory.cpp)
  target_include_directories(sre_cpu_rti_controller
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE ${rti_pairs_directory})
  target_link_libraries(sre_cpu_rti_controller PUBLIC sre_cpu)

  add_executable(rti_scorecard_cpu quadrotor/cpu/cpu_rti_scorecard.cpp quadrotor/scorecard/report.cpp)
  target_link_libraries(rti_scorecard_cpu PRIVATE sre_cpu_rti_controller)
endif()
if(NOT "gpu" IN_LIST SRE_BACKENDS)
  return()
endif()

add_library(sre_rti_controller STATIC
  ${rti_pair_sources}
  quadrotor/controller/rti_factory.cpp
  quadrotor/controller/fourier_window.cu
  quadrotor/controller/sampled_window.cpp)
target_include_directories(sre_rti_controller
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/quadrotor/controller ${rti_pairs_directory})
target_link_libraries(sre_rti_controller PUBLIC sre_legendre)

add_executable(rti_scorecard quadrotor/scorecard/rti_scorecard.cpp quadrotor/scorecard/report.cpp)
target_link_libraries(rti_scorecard PRIVATE sre_rti_controller)

# Each tuple in SRE_ORBIT_INSTANCES compiles solve_orbit_instance.cu as a separate object target for parallel template
# instantiation.
set(SRE_ORBIT_INSTANCES "2_16_64" CACHE STRING "Lattices of the orbit transfer, as rho_sj_bits;rho_sj_bits;...")
add_executable(solve_orbit astrodynamics/solve_orbit.cu)
target_link_libraries(solve_orbit PRIVATE sre_legendre)
foreach(sizes ${SRE_ORBIT_INSTANCES})
  set(instance solve_orbit_${sizes})
  string(REPLACE "_" ";" sizes ${sizes})
  list(GET sizes 0 rho)
  list(GET sizes 1 depth)
  list(GET sizes 2 bits)
  add_library(${instance} OBJECT astrodynamics/solve_orbit_instance.cu)
  target_compile_definitions(${instance} PRIVATE ORBIT_RHO=${rho} ORBIT_DEPTH=${depth} ORBIT_LATTICE_BITS=${bits})
  target_link_libraries(${instance} PRIVATE sre_legendre)
  target_link_libraries(solve_orbit PRIVATE ${instance})
endforeach()
