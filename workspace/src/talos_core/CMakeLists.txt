cmake_minimum_required(VERSION 3.20)
project(talos_core VERSION 0.1.0 LANGUAGES CXX)

add_library(talos_core STATIC src/geometry.cpp)
target_compile_features(talos_core PUBLIC cxx_std_20)
set_target_properties(talos_core PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_EXTENSIONS OFF)
target_include_directories(talos_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)

include(GNUInstallDirs)
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    install(TARGETS talos_core EXPORT talos_core_targets ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
    install(DIRECTORY include/ DESTINATION include)
    install(EXPORT talos_core_targets FILE talos_coreConfig.cmake NAMESPACE talos_core::
            DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/talos_core)
    install(FILES package.xml DESTINATION share/talos_core)

    include(CTest)
    if(BUILD_TESTING)
        add_executable(test_geometry test/test_geometry.cpp)
        target_link_libraries(test_geometry PRIVATE talos_core)
        add_test(NAME geometry COMMAND test_geometry)
        add_executable(geometry_reference test/geometry_reference.cpp)
        target_link_libraries(geometry_reference PRIVATE talos_core)
    endif()

    # The thesis build also supplies the extension to the uv interpreter.
    # Standalone C++ and colcon builds require only a C++20 toolchain.
    get_filename_component(thesis_dir "${PROJECT_SOURCE_DIR}/../../../thesis" ABSOLUTE)
    if(CMAKE_BINARY_DIR STREQUAL "${thesis_dir}/build/talos_core")
        set(Python_EXECUTABLE "${thesis_dir}/.venv/bin/python")
        add_subdirectory("${thesis_dir}/talos_py" python)
    endif()
endif()
