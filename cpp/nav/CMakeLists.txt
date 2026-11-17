# C++ navigation filters (Phase 7d, GNC-SW-01): no dependencies beyond C++17.
cmake_minimum_required(VERSION 3.16)
project(cloudsat_nav CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
# No fast-math and no FMA contraction, so the operations round as numpy's do.
add_compile_options(-Wall -Wextra -ffp-contract=off)
add_library(nav STATIC filters.cpp)
add_executable(nav_replay main.cpp)
target_link_libraries(nav_replay nav)
