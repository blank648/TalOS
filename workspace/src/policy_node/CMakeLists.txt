cmake_minimum_required(VERSION 3.8)
project(policy_node VERSION 0.1.0 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(ackermann_msgs REQUIRED)
find_package(talos_msgs REQUIRED)

# The upstream aarch64 archive installs the library under lib, while its
# generated CMake targets point at lib64. Find the installed files directly.
find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h PATH_SUFFIXES onnxruntime)
find_library(ONNXRUNTIME_LIBRARY NAMES onnxruntime)
if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIBRARY)
  message(FATAL_ERROR "ONNX Runtime C++ headers and library are required. Build docker/Dockerfile.")
endif()

add_executable(policy_node src/policy_node.cpp)
ament_target_dependencies(policy_node rclcpp ackermann_msgs talos_msgs)
target_include_directories(policy_node SYSTEM PRIVATE "${ONNXRUNTIME_INCLUDE_DIR}")
target_link_libraries(policy_node "${ONNXRUNTIME_LIBRARY}")
install(TARGETS policy_node DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_policy_node test/test_policy_node.py TIMEOUT 60)
endif()

ament_package()
