cmake_minimum_required(VERSION 3.24)
# Default to native code generation for the host GPU. Pass -DCMAKE_CUDA_ARCHITECTURES=120 (without the dot) when
# cross-compiling or configuring on a machine without an NVIDIA GPU.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()
project(SpectralRiccati LANGUAGES CXX)

set(SRE_BACKENDS "gpu" CACHE STRING "Solvers to build, of gpu;cpu")
if("gpu" IN_LIST SRE_BACKENDS)
  enable_language(CUDA)
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(Threads REQUIRED)

if("gpu" IN_LIST SRE_BACKENDS)
  find_package(CUDAToolkit REQUIRED)

  add_library(sre_headers INTERFACE)
  target_include_directories(sre_headers INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(sre_headers INTERFACE CUDA::cudart)
  target_compile_features(sre_headers INTERFACE cxx_std_20 cuda_std_20)
  # Host setup precomputes quadrature tables in long double inside generic lambdas. Under --expt-relaxed-constexpr, nvcc
  # inspects those lambdas for device code as well and emits warning 20208 because devices lack long double. Warning 554
  # fires on const-view conversion operators when a view template is already instantiated on a const element type.
  target_compile_options(sre_headers INTERFACE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -lineinfo -diag-suppress=20208,554>)
endif()

add_subdirectory(src/legendre)
add_subdirectory(src/solver)
if("cpu" IN_LIST SRE_BACKENDS)
  add_subdirectory(src/cpu)
endif()

# External projects consuming this repository via add_subdirectory build only the core libraries by default.
option(SRE_BUILD_APPLICATIONS "Build the orbit transfer and the quadrotor controller" ${PROJECT_IS_TOP_LEVEL})
option(SRE_BUILD_TESTS_AND_BENCHES "Build SRE's tests and benchmarks" ${PROJECT_IS_TOP_LEVEL})
if(SRE_BUILD_APPLICATIONS OR SRE_BUILD_TESTS_AND_BENCHES)
  add_subdirectory(applications)
endif()
if(SRE_BUILD_TESTS_AND_BENCHES)
  enable_testing()
  find_package(GTest REQUIRED)
  find_package(Eigen3 REQUIRED NO_MODULE)

  function(sre_add_test name)
    add_executable(${name} ${ARGN})
    target_link_libraries(${name} PRIVATE sre_headers GTest::gtest GTest::gtest_main Eigen3::Eigen)
    add_test(NAME ${name} COMMAND ${name})
  endfunction()

  add_subdirectory(tests)
  if("gpu" IN_LIST SRE_BACKENDS)
    add_subdirectory(bench/legendre)
    add_subdirectory(bench/sqp)
    add_subdirectory(bench/mapping)
  endif()
endif()

option(SRE_BUILD_PYTHON "Build the extension module of the Python package" OFF)
if(SRE_BUILD_PYTHON)
  add_subdirectory(python)
endif()

# Optional external baselines and flight comparisons from Section VIII (see paper/README.md).
set(SRE_PAPER_PARTS "" CACHE STRING "Parts of the comparison to build, of birkhoff;cgpops;shooting;sre;acados;crocoddyl")
if(SRE_PAPER_PARTS)
  add_subdirectory(paper)
endif()
