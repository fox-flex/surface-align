cmake_minimum_required(VERSION 3.20)
project(surface_align CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Eigen3 REQUIRED NO_MODULE)
find_package(nanoflann REQUIRED)
find_package(nlohmann_json REQUIRED)
find_package(PNG REQUIRED)
find_package(TBB REQUIRED)
find_package(GTest REQUIRED)

add_library(surface_align src/io.cpp src/cloud.cpp src/icp.cpp src/monitor.cpp src/coarse.cpp)
target_include_directories(surface_align PUBLIC src)
target_compile_options(surface_align PRIVATE -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(surface_align PUBLIC Eigen3::Eigen nanoflann::nanoflann nlohmann_json::nlohmann_json
                      PNG::PNG TBB::tbb)

add_executable(align apps/align.cpp)
target_link_libraries(align surface_align)

add_executable(tless_eval apps/tless_eval.cpp)
target_link_libraries(tless_eval surface_align)

enable_testing()
add_executable(tests tests/tests.cpp)
target_link_libraries(tests surface_align GTest::gtest_main)
add_test(NAME tests COMMAND tests)
