# Native builds optimize CPU baselines for the host microarchitecture, while wheel builds target a portable baseline.
set(SRE_PAPER_CPU native CACHE STRING "The -march of the CPU baselines")
option(SRE_PAPER_INSTALL "Install the paper's programs, scripts and data as the benchmark package" OFF)

# Each external benchmark harness carries distinct third-party dependencies and builds only when listed in SRE_PAPER_PARTS.
function(paper_add_part part directory)
  if(part IN_LIST SRE_PAPER_PARTS)
    add_subdirectory(${directory})
  endif()
endfunction()

paper_add_part(birkhoff orbit/birkhoff)
paper_add_part(cgpops orbit/cgpops)
paper_add_part(shooting orbit/reference)
if(SRE_BUILD_TESTS_AND_BENCHES)
  add_subdirectory(orbit/tests)
endif()
if("sre" IN_LIST SRE_PAPER_PARTS OR "acados" IN_LIST SRE_PAPER_PARTS OR "crocoddyl" IN_LIST SRE_PAPER_PARTS)
  add_subdirectory(quadrotor)
endif()
if(SRE_PAPER_INSTALL)
  include(package/install.cmake)
endif()
