cmake_minimum_required(VERSION 3.8)
project(talos_bringup VERSION 0.1.0)

find_package(ament_cmake REQUIRED)

install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})
# Package the policy fixture so the default launch can run from the install space alone.
install(FILES ../policy_node/test/fixtures/d2_uniform_0_u3603.onnx
  DESTINATION share/${PROJECT_NAME}/fixtures)
install(PROGRAMS test/smoke.sh test/smoke_check.py DESTINATION share/${PROJECT_NAME}/test)
if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_obs_parity test/test_obs_parity.py TIMEOUT 180)
  ament_add_pytest_test(test_e2e_aegis_onnx test/test_e2e_aegis_onnx.py TIMEOUT 120)
endif()

ament_package()
