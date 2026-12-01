cmake_minimum_required(VERSION 3.20)
project(aegis_adapter_smoke LANGUAGES CXX)
find_package(Threads REQUIRED)

add_library(aegis_core STATIC "${AEGIS_CORE_DIR}/reservation_manager.cpp")
target_compile_features(aegis_core PUBLIC cxx_std_20)
target_include_directories(aegis_core PUBLIC "${AEGIS_CORE_DIR}")
target_link_libraries(aegis_core PUBLIC Threads::Threads)

add_executable(adapter_smoke adapter_smoke.cpp)
target_link_libraries(adapter_smoke PRIVATE aegis_core)
