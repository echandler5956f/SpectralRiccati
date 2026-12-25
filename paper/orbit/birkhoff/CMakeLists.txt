find_path(BLASFEO_INCLUDE_DIR NAMES blasfeo.h HINTS /opt/blasfeo/include REQUIRED)
find_library(BLASFEO_LIBRARY NAMES libblasfeo.a HINTS /opt/blasfeo/lib REQUIRED)
set(MKL_ROOT $ENV{MKLROOT} CACHE PATH "oneMKL's installation")
if(NOT MKL_ROOT)
  set(MKL_ROOT /opt/intel/oneapi/mkl/latest)
endif()
find_path(MKL_FFTW_INCLUDE_DIR NAMES fftw3.h HINTS ${MKL_ROOT}/include/fftw NO_DEFAULT_PATH REQUIRED)
# Host SQP evaluations run single-threaded alongside the GPU KKT solver.
foreach(component intel_lp64 sequential core)
  find_library(MKL_${component}_LIBRARY NAMES libmkl_${component}.a HINTS ${MKL_ROOT}/lib NO_DEFAULT_PATH REQUIRED)
endforeach()

add_library(birkhoff STATIC
  linalg/blasfeo_storage.cpp
  linalg/node_blocks.cpp
  linalg/scaled_spaces.cpp
  grid/dct.cpp
  grid/birkhoff_operator.cpp
  transfer/orbit_dynamics.cpp
  transfer/orbit_objective.cpp
  transfer/orbit_constraint.cpp
  transfer/orbit_transfer.cpp
  kkt/hessenberg_least_squares.cpp
  kkt/augmented_solver.cu
  sqp/kkt_problem.cpp
  sqp/quasinormal_step.cpp
  sqp/projected_residuals.cpp
  sqp/tangential_step.cpp
  sqp/merit_model.cpp
  sqp/iteration_history.cpp
  sqp/composite_step_sqp.cpp
)
target_compile_options(birkhoff PUBLIC $<$<COMPILE_LANGUAGE:CXX>:-march=${SRE_PAPER_CPU}>)
# Disabling fused multiply-add contraction keeps GMRES Givens rotations reproducible to all 17 digits across compilers.
set_source_files_properties(kkt/hessenberg_least_squares.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
target_include_directories(birkhoff PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${BLASFEO_INCLUDE_DIR}
  PRIVATE ${MKL_FFTW_INCLUDE_DIR})
target_link_libraries(birkhoff PUBLIC sre_headers CUDA::cufft ${BLASFEO_LIBRARY}
  -Wl,--start-group ${MKL_intel_lp64_LIBRARY} ${MKL_sequential_LIBRARY} ${MKL_core_LIBRARY} -Wl,--end-group
  pthread m dl)

add_executable(solve_orbit_transfer solve_orbit_transfer.cpp)
target_link_libraries(solve_orbit_transfer PRIVATE birkhoff)

if(SRE_BUILD_TESTS_AND_BENCHES)
  add_subdirectory(tests)
endif()
