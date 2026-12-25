find_package(Boost REQUIRED CONFIG)
add_executable(shoot_orbit shoot_orbit.cpp)
target_link_libraries(shoot_orbit PRIVATE Boost::headers quadmath)
