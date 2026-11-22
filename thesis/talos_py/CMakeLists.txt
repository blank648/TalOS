cmake_minimum_required(VERSION 3.20)
project(talos_py LANGUAGES CXX)

find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
                OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE
                COMMAND_ERROR_IS_FATAL ANY)
find_package(pybind11 CONFIG REQUIRED)

if(NOT TARGET talos_core)
    add_subdirectory(../../workspace/src/talos_core core)
endif()
pybind11_add_module(talos_py bindings.cpp)
target_link_libraries(talos_py PRIVATE talos_core)
if(SKBUILD)
    install(TARGETS talos_py LIBRARY DESTINATION .)
else()
    set_target_properties(talos_py PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${Python_SITEARCH}")
endif()
