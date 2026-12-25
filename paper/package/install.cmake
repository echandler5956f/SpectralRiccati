# Mirror the repository's paper/ and build/ layout inside the wheel so reproduction and figure scripts run unchanged.
set(package spectral_riccati_benchmarks)
set(programs ${package}/build)
install(TARGETS solve_orbit RUNTIME_DEPENDENCY_SET dependencies DESTINATION ${programs}/applications)
install(TARGETS solve_orbit_transfer RUNTIME_DEPENDENCY_SET dependencies DESTINATION ${programs}/paper/orbit/birkhoff)
install(TARGETS shoot_orbit RUNTIME_DEPENDENCY_SET dependencies DESTINATION ${programs}/paper/orbit/reference)
foreach(solver sre acados crocoddyl)
  install(TARGETS fly_${solver} RUNTIME_DEPENDENCY_SET dependencies DESTINATION ${programs}/paper/quadrotor/${solver})
endforeach()
install(TARGETS flight acados_controller crocoddyl_controller RUNTIME_DEPENDENCY_SET dependencies
  LIBRARY DESTINATION ${programs}/lib)

# Bundle IPOPT headers and shared libraries so CGPOPS can compile locally on machines holding a CGPOPS license.
set(IPOPT_PREFIX ${CMAKE_CURRENT_SOURCE_DIR}/orbit/cgpops/third-party/install CACHE PATH "IPOPT, from build_ipopt.sh")
install(DIRECTORY ${IPOPT_PREFIX}/include ${IPOPT_PREFIX}/lib DESTINATION ${programs}/ipopt USE_SOURCE_PERMISSIONS
  PATTERN "*.la" EXCLUDE PATTERN "pkgconfig" EXCLUDE)
add_library(packaged_ipopt SHARED IMPORTED)
set_target_properties(packaged_ipopt PROPERTIES IMPORTED_LOCATION ${IPOPT_PREFIX}/lib/libipopt.so)
install(IMPORTED_RUNTIME_ARTIFACTS packaged_ipopt RUNTIME_DEPENDENCY_SET dependencies
  LIBRARY DESTINATION ${programs}/ipopt/lib)

# Exclude CUDA, oneMKL, and glibc shared objects supplied by NVIDIA/Intel Python wheels and the host Linux system.
install(RUNTIME_DEPENDENCY_SET dependencies
  PRE_EXCLUDE_REGEXES "libcu.*" "libmkl.*" "libc\\.so.*" "libm\\.so.*" "libdl\\.so.*" "librt\\.so.*"
                      "libpthread\\.so.*" "ld-linux.*" "libflight.*" "lib(acados|crocoddyl)_controller.*"
  DIRECTORIES ${ACADOS_ROOT}/lib /usr/local/lib
  DESTINATION ${programs}/lib)

# Ship third-party license notices for every bundled library, pulling system-packaged notices from /usr/share/doc.
install(DIRECTORY package/licenses DESTINATION ${package})
install(FILES ${PROJECT_SOURCE_DIR}/LICENSE DESTINATION ${package}/licenses RENAME spectral_riccati.txt)
install(FILES /usr/share/doc/libmetis5/copyright DESTINATION ${package}/licenses RENAME metis.txt)
install(FILES /usr/share/doc/libgfortran5/copyright DESTINATION ${package}/licenses RENAME gcc.txt)

install(DIRECTORY data figures DESTINATION ${package}/paper PATTERN "__pycache__" EXCLUDE)
install(FILES orbit/reproduce_table1.py DESTINATION ${package}/paper/orbit)
install(FILES quadrotor/reproduce_table2.py DESTINATION ${package}/paper/quadrotor)
install(DIRECTORY orbit/cgpops DESTINATION ${package}/paper/orbit USE_SOURCE_PERMISSIONS
  PATTERN "third-party" EXCLUDE PATTERN "__pycache__" EXCLUDE)
