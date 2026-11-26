# Locates aegis/reservation_manager.hpp under AEGIS_CORE_DIR (R-DEP-3).
#   AEGIS_CORE_DIR: cache variable, else $ENV{AEGIS_CORE_DIR}, else /aegis_core
# Sets AegisCore_FOUND and AEGIS_CORE_INCLUDE_DIR (only when the header exists).
if(NOT AEGIS_CORE_DIR)
  if(DEFINED ENV{AEGIS_CORE_DIR})
    set(AEGIS_CORE_DIR "$ENV{AEGIS_CORE_DIR}")
  else()
    set(AEGIS_CORE_DIR "/aegis_core")
  endif()
endif()
set(AEGIS_CORE_DIR "${AEGIS_CORE_DIR}" CACHE PATH "Root of the aegis core headers")

unset(AEGIS_CORE_INCLUDE_DIR CACHE)
find_path(AEGIS_CORE_INCLUDE_DIR NAMES aegis/reservation_manager.hpp
          HINTS "${AEGIS_CORE_DIR}" "${AEGIS_CORE_DIR}/include"
          NO_DEFAULT_PATH)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(AegisCore REQUIRED_VARS AEGIS_CORE_INCLUDE_DIR)
mark_as_advanced(AEGIS_CORE_INCLUDE_DIR)
