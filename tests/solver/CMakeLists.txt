sre_add_test(test_runtime_solver test_runtime_solver.cu)
target_link_libraries(test_runtime_solver PRIVATE sre_solver)
target_compile_definitions(test_runtime_solver PRIVATE
  MODEL_FILE="${CMAKE_CURRENT_SOURCE_DIR}/pendulum_model.cuh"
  INCLUDE_DIRECTORY="${PROJECT_SOURCE_DIR}/include")
