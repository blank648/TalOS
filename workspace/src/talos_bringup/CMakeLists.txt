cmake_minimum_required(VERSION 3.8)
project(talos_bringup VERSION 0.1.0)

find_package(ament_cmake REQUIRED)

install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})
install(PROGRAMS test/smoke.sh test/smoke_check.py DESTINATION share/${PROJECT_NAME}/test)
if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_obs_parity test/test_obs_parity.py TIMEOUT 180)
endif()

ament_package()
