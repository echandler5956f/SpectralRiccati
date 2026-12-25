set(SRE_CPU_ARCHITECTURE native CACHE STRING "The -march of the CPU solver, x86-64-v3 or newer")

add_library(sre_cpu INTERFACE)
target_include_directories(sre_cpu INTERFACE ${PROJECT_SOURCE_DIR}/include)
target_compile_features(sre_cpu INTERFACE cxx_std_20)
# Prevent GCC from lowering fixed small row copies into rep movsb or library calls.
target_compile_options(sre_cpu INTERFACE
  -march=${SRE_CPU_ARCHITECTURE} -fno-math-errno -frounding-math -Wno-psabi -Wno-unknown-pragmas
  $<$<CXX_COMPILER_ID:GNU>:-fno-tree-loop-distribute-patterns>)
target_link_libraries(sre_cpu INTERFACE sre_legendre_tables Threads::Threads)
