cmake_minimum_required(VERSION 3.8)
project(dummy_ping)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)

add_executable(dummy_ping_node src/dummy_ping_node.cpp)
target_include_directories(dummy_ping_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
ament_target_dependencies(
  dummy_ping_node
  rclcpp
  std_msgs
)

install(TARGETS dummy_ping_node
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
