# ======================================
# == PyMMG project base configuration ==
# ======================================
# cmake-lint: disable=C0301

# ---- CMake related definitions ----
cmake_minimum_required(VERSION 3.23...3.31)

project(PyMMG VERSION ${SKBUILD_PROJECT_VERSION} LANGUAGES CXX CUDA)

# ---- Extract version from the project version ----
find_package(Python REQUIRED COMPONENTS Interpreter)
# read src/pymmg/_version.py using python to extract version from version_tuple
execute_process(
  COMMAND ${Python_EXECUTABLE} -c "from _version import version_tuple as v; print(f'{v[0]}.{v[1]}.{v[2]}')"
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/src/pymmg
  OUTPUT_VARIABLE PYMMG_VERSION
  OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY)


# ================
# MODIFY HERE ONLY
# ================

# PYMMG_DEPENDENCIES
# ------------------
# Define here the list of MMG libraries that must be embedded into PyMMG
set(PYMMG_DEPENDENCIES CuPyGraphBuilder GPU CuPyEdgeLayerConnector)

# MMG_TAG_PREFIX
# --------------
#
# * Leave empty if MMG version has tag "X.Y.Z".
# * Set to "v" if MMG version has tag "vX.Y.Z"
set(MMG_TAG_PREFIX "")

# MMG_TARGZ_SHA256SUM
# -------------------
# Checksum of the .tar.gz file associated to the current MMG version
#
# To obtain it (replace 1.0.14 by actual MMG version):
#
# * wget
#   "https://gitlab.cern.ch/gnn4itkteam/ModuleMapGraph/-/archive/1.0.14/ModuleMapGraph-1.0.14.tar.gz"
# * sha256sum ModuleMapGraph-1.0.14.tar.gz
# * rm ModuleMapGraph-1.0.14.tar.gz
set(MMG_TARGZ_SHA256SUM
    "8a0e06eb3786bc10353044c7d9416226e0d9ef7548473a2f7e5ce7444a40d1be")

# PYMMG_INSTALL_RPATH
# -------------------
# Set the RPATH for the PyMMG libraries.
set(PYMMG_INSTALL_RPATH "\$ORIGIN" CACHE STRING "RPATH to define into PyMMG embedded libraries")


# PYMMG_PUBLIC_LINKS
# -------------------
# Define here the list of libraries that must be linked to PyMMG dependencies
# as PUBLIC.
set(PYMMG_PUBLIC_LINKS "" CACHE STRING "Public links for PyMMG dependencies")

# =====================================
# DO NOT TOUCH ANYTHING BELOW THIS LINE (unless you know what you are doing)
# =====================================

# ---- Import CPM to include external dependencies ----
# CMake Package Manager is a wrapper built around the CMake FetchContent
# mechanism

set(CPM_DOWNLOAD_VERSION 0.42.0)
set(CPM_HASH_SUM
    "2020b4fc42dba44817983e06342e682ecfc3d2f484a581f11cc5731fbe4dce8a")

if(CPM_SOURCE_CACHE)
  set(CPM_DOWNLOAD_LOCATION
      "${CPM_SOURCE_CACHE}/cpm/CPM_${CPM_DOWNLOAD_VERSION}.cmake")
elseif(DEFINED ENV{CPM_SOURCE_CACHE})
  set(CPM_DOWNLOAD_LOCATION
      "$ENV{CPM_SOURCE_CACHE}/cpm/CPM_${CPM_DOWNLOAD_VERSION}.cmake")
else()
  set(CPM_DOWNLOAD_LOCATION
      "${CMAKE_BINARY_DIR}/cmake/CPM_${CPM_DOWNLOAD_VERSION}.cmake")
endif()

# Expand relative path. This is important if the provided path contains a tilde
# (~)
get_filename_component(CPM_DOWNLOAD_LOCATION ${CPM_DOWNLOAD_LOCATION} ABSOLUTE)

file(DOWNLOAD "https://github.com/cpm-cmake/CPM.cmake/releases/download/\
v${CPM_DOWNLOAD_VERSION}/CPM.cmake" ${CPM_DOWNLOAD_LOCATION}
     EXPECTED_HASH SHA256=${CPM_HASH_SUM})

include(${CPM_DOWNLOAD_LOCATION})

# ---- Import MMG as a CMake external target ----

CPMAddPackage(
  NAME ModuleMapGraph
  URL "https://gitlab.cern.ch/gnn4itkteam/ModuleMapGraph/-/archive/\
${PYMMG_MMG_TAG_PREFIX}${PYMMG_VERSION}/\
ModuleMapGraph-${PYMMG_MMG_TAG_PREFIX}${PYMMG_VERSION}.tar.gz"
  URL_HASH SHA256=${MMG_TARGZ_SHA256SUM}
  OVERRIDE_FIND_PACKAGE
  EXCLUDE_FROM_ALL ON
  PATCHES "patches/MMG/01_profiler.patch"
  OPTIONS "USE_CUDA ON" "CMAKE_CUDA_ARCHITECTURE all"
          "CMAKE_CXX_FLAGS -w -std=c++17 -O3"
          "CMAKE_CUDA_FLAGS -w -std=c++17 -lstdc++fs -O3"
          "CMAKE_POSITION_INDEPENDENT_CODE OFF")

foreach(lib ${PYMMG_PUBLIC_LINKS})
  foreach(PYMMG_TARGET ${PYMMG_DEPENDENCIES})
    target_link_libraries(${PYMMG_TARGET} ${lib})
  endforeach()
endforeach()
set_property(TARGET ${PYMMG_DEPENDENCIES} APPEND PROPERTY INSTALL_RPATH
                                                          "${PYMMG_INSTALL_RPATH}")
add_custom_target(pymmg_libs ALL DEPENDS ${PYMMG_DEPENDENCIES}
                  COMMENT "Compile PyMMG dependencies in ALL.")

if(SKBUILD_STATE STREQUAL "editable")
  set(LIBS_OUTPUT_DIRECTORY "${PyMMG_SOURCE_DIR}/src/pymmg/libs")
else()
  set(LIBS_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/pymmg/libs")
endif()
message(STATUS "Libraries will be installed to: ${LIBS_OUTPUT_DIRECTORY}")

install(TARGETS ${PYMMG_DEPENDENCIES} DESTINATION ${LIBS_OUTPUT_DIRECTORY})

# ---- Compile local targets ----
add_subdirectory(src/pywrap)
