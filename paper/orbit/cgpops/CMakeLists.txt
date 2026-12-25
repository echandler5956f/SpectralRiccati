cmake_minimum_required(VERSION 3.24)
# Support standalone configuration when the installed benchmark wheel builds CGPOPS against a user's licensed copy.
if(NOT PROJECT_NAME)
  project(CgpopsBaseline LANGUAGES CXX)
endif()

# Two CGPOPS [20] executables benchmark the Section VIII-A orbital transfer.
# The stock target links the unmodified release capped at 50 points per interval, whereas the global target links the patched copy.
set(CGPOPS_DIR $ENV{HOME}/Downloads/CGPOPS-Release-2026 CACHE PATH "The CGPOPS release")
set(CGPOPS_GLOBAL_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third-party/cgpops CACHE PATH "Its copy without the limit of points")
set(IPOPT_PREFIX ${CMAKE_CURRENT_SOURCE_DIR}/third-party/install CACHE PATH "IPOPT, from scripts/build_ipopt.sh")
find_library(IPOPT_LIBRARY NAMES ipopt HINTS ${IPOPT_PREFIX}/lib NO_DEFAULT_PATH REQUIRED)

set(CMAKE_CXX_FLAGS_RELEASE "-O3")
set(cgpops_sources cgpopsClassFuncDef.cpp MatClasses.cpp ASCIItable.cpp Bicomplex.cpp HyperDual.cpp LGRClass.cpp
  cgpopsFuncDef.cpp NLPDerivativesHD.cpp NLPDerivativesBC.cpp NLPDerivativesCD.cpp cgpops_nlp.cpp cgpopsMeshRef.cpp
  cgpopsHamiltonianDef.cpp find_polynomial_roots_jenkins_traub.cc polynomial.cc OCPFunctions.cpp)

function(add_cgpops_solver name cgpops_dir)
  list(TRANSFORM cgpops_sources PREPEND ${cgpops_dir}/src/ OUTPUT_VARIABLE sources)
  add_executable(${name} src/solve_orbit.cpp ${sources})
  set_target_properties(${name} PROPERTIES CXX_STANDARD 17)
  target_compile_definitions(${name} PRIVATE IPOPT_BUILD SRC_PATH="${cgpops_dir}/src")
  target_compile_options(${name} PRIVATE -w)
  target_include_directories(${name} PRIVATE src ${cgpops_dir}/src ${IPOPT_PREFIX}/include/coin-or)
  target_link_libraries(${name} PRIVATE ${IPOPT_LIBRARY})
endfunction()

add_cgpops_solver(solve_orbit_cgpops_stock ${CGPOPS_DIR})
add_cgpops_solver(solve_orbit_cgpops_global ${CGPOPS_GLOBAL_DIR})
