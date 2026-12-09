# Locates the unchanged AEGIS sources (R-DEP-3).
# AEGIS_CORE_DIR: cache override, environment, Docker mount, then native checkout.
if(NOT AEGIS_CORE_DIR)
  if(NOT "$ENV{AEGIS_CORE_DIR}" STREQUAL "")
    set(AEGIS_CORE_DIR "$ENV{AEGIS_CORE_DIR}")
  elseif(IS_DIRECTORY "/aegis_core")
    set(AEGIS_CORE_DIR "/aegis_core")
  else()
    get_filename_component(AEGIS_CORE_DIR
      "${CMAKE_CURRENT_LIST_DIR}/../../../../iclp/cpp_shield" ABSOLUTE)
  endif()
endif()
set(AEGIS_CORE_DIR "${AEGIS_CORE_DIR}" CACHE PATH "Root of the AEGIS core sources")

unset(AEGIS_CORE_INCLUDE_DIR CACHE)
unset(AEGIS_CORE_SOURCE CACHE)
set(_aegis_paths "${AEGIS_CORE_DIR}" "${AEGIS_CORE_DIR}/aegis"
                 "${AEGIS_CORE_DIR}/include/aegis")
find_path(AEGIS_CORE_INCLUDE_DIR NAMES reservation_manager.hpp PATHS ${_aegis_paths} NO_DEFAULT_PATH)
find_file(AEGIS_CORE_SOURCE NAMES reservation_manager.cpp PATHS ${_aegis_paths} NO_DEFAULT_PATH)
unset(_aegis_paths)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(AegisCore REQUIRED_VARS AEGIS_CORE_INCLUDE_DIR AEGIS_CORE_SOURCE)
mark_as_advanced(AEGIS_CORE_INCLUDE_DIR AEGIS_CORE_SOURCE)
