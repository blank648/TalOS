cmake_minimum_required(VERSION 3.8)
project(talos_bringup VERSION 0.1.0)

find_package(ament_cmake REQUIRED)

install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})
install(PROGRAMS test/smoke.sh test/smoke_check.py DESTINATION share/${PROJECT_NAME}/test)
ament_package()
