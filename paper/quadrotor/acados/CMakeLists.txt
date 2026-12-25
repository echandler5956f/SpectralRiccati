set(ACADOS_ROOT "$ENV{ACADOS_SOURCE_DIR}" CACHE PATH "acados's installation")
find_library(ACADOS_LIBRARY acados HINTS ${ACADOS_ROOT}/lib NO_DEFAULT_PATH REQUIRED)

add_library(acados_controller SHARED
  ocp/solver_options.cpp
  ocp/tracking_ocp.cpp
  acados_controller.cpp
)
target_compile_options(acados_controller PRIVATE -march=${SRE_PAPER_CPU})
target_include_directories(acados_controller SYSTEM PUBLIC ${ACADOS_ROOT}/include ${ACADOS_ROOT}/include/blasfeo/include
  ${ACADOS_ROOT}/include/hpipm/include)
target_link_libraries(acados_controller PUBLIC flight ${ACADOS_LIBRARY})
# Emitting DT_RPATH rather than DT_RUNPATH lets libacados.so resolve its bundled BLASFEO and HPIPM shared libraries
# transitively from the executable rpath.
target_link_options(acados_controller INTERFACE LINKER:--disable-new-dtags)

add_executable(fly_acados fly_acados.cpp)
target_link_libraries(fly_acados PRIVATE acados_controller)
