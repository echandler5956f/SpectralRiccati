find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module OPTIONAL_COMPONENTS Development.SABIModule)
execute_process(COMMAND ${Python_EXECUTABLE} -m nanobind --cmake_dir OUTPUT_VARIABLE nanobind_ROOT
                OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(_core STABLE_ABI NB_STATIC src/core_module.cpp)
target_link_libraries(_core PRIVATE sre_cpu_solver)
install(TARGETS _core LIBRARY DESTINATION spectral_riccati)

if("gpu" IN_LIST SRE_BACKENDS)
  nanobind_add_module(_gpu STABLE_ABI NB_STATIC src/gpu_module.cpp)
  target_link_libraries(_gpu PRIVATE sre_solver)
  install(TARGETS _gpu LIBRARY DESTINATION spectral_riccati)
endif()

# Bundle the C++20 solver headers inside the wheel so NVRTC and the system C++ compiler can specialize each problem at
# runtime.
install(DIRECTORY ${PROJECT_SOURCE_DIR}/include/sre DESTINATION spectral_riccati/include)
