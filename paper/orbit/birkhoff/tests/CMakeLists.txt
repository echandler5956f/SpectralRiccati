add_library(birkhoff_oracle STATIC dense_birkhoff.cpp)

function(birkhoff_add_test name)
  sre_add_test(${name} ${ARGN})
  target_link_libraries(${name} PRIVATE birkhoff birkhoff_oracle)
endfunction()

birkhoff_add_test(test_birkhoff_operator test_birkhoff_operator.cpp)
birkhoff_add_test(test_birkhoff_transfer test_birkhoff_transfer.cpp)
birkhoff_add_test(test_birkhoff_solver test_birkhoff_solver.cu)
