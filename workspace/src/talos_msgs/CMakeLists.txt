cmake_minimum_required(VERSION 3.8)
project(talos_msgs VERSION 0.1.0)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(builtin_interfaces REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/Observation.msg"
  "msg/V2VState.msg"
  "msg/V2VStateArray.msg"
  "msg/Lease.msg"
  "msg/ExitAck.msg"
  "msg/ShieldStatus.msg"
  "srv/LeaseRequest.srv"
  "srv/TryCross.srv"
  DEPENDENCIES std_msgs builtin_interfaces
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
