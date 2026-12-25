add_library(sre_legendre_tables STATIC
  rule/host_rule.cpp
  dense/dense_tables.cpp
  host/host_legendre.cpp
)
target_compile_features(sre_legendre_tables PUBLIC cxx_std_20)
target_include_directories(sre_legendre_tables
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
target_link_libraries(sre_legendre_tables PRIVATE Threads::Threads)
if(NOT "gpu" IN_LIST SRE_BACKENDS)
  return()
endif()

add_library(sre_legendre STATIC
  rule/gauss_legendre_rule.cpp
  rule/device_rule.cu
  dense/dense_transform.cu
  fast/window.cpp
  fast/cosine_grid.cu
  fast/node_sampler.cu
  fast/node_spreader.cu
  fast/connection_tables.cpp
  fast/connection_levels.cu
  fast/connection_leaves.cu
  fast/connection.cpp
  fast/view_projector.cu
  fast/fast_transform.cu
  legendre_transform.cpp
)
target_include_directories(sre_legendre
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../../include
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(sre_legendre PUBLIC sre_headers PRIVATE sre_legendre_tables CUDA::cufft Threads::Threads)
