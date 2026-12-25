add_library(sre_cpu_solver STATIC cpu/cpu_solver.cpp)
target_include_directories(sre_cpu_solver PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(sre_cpu_solver PUBLIC sre_legendre_tables PRIVATE ${CMAKE_DL_LIBS})
if(NOT "gpu" IN_LIST SRE_BACKENDS)
  return()
endif()

add_library(sre_solver STATIC
  compiler/kernel_compiler.cpp
  compiler/kernel_cache.cpp
  compiler/kernel_library.cpp
  problem_kernels.cpp
  launch_replay.cu
  runtime_solver.cu
)
target_include_directories(sre_solver PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(sre_solver PUBLIC sre_legendre PRIVATE CUDA::nvrtc Threads::Threads)
