# ======================================
# == PyMMG project base configuration ==
# ======================================

# ---- CMake related definitions ----
cmake_minimum_required(VERSION 3.23...3.31)

project(PyMMG VERSION ${SKBUILD_PROJECT_VERSION} LANGUAGES CUDA)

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
  GIT_REPOSITORY https://gitlab.cern.ch/gnn4itkteam/ModuleMapGraph
  GIT_TAG 3843b4ca612f1bb5d87e3167318f0e127526d45c # 1.0.14
  OVERRIDE_FIND_PACKAGE
  EXCLUDE_FROM_ALL ON
  PATCHES "patches/MMG/01_profiler.patch"
  OPTIONS "USE_CUDA ON" "CMAKE_CUDA_ARCHITECTURE all"
          "CMAKE_CXX_FLAGS -w -std=c++17 -O3"
          "CMAKE_CUDA_FLAGS -w -std=c++17 -lstdc++fs -O3"
          "CMAKE_POSITION_INDEPENDENT_CODE OFF")

# Add here list of MMG targets that must be embedded in pymmg libs
set(PYMMG_DEPENDENCIES CuPyGraphBuilder GPU)

add_custom_target(pymmg_libs ALL DEPENDS ${PYMMG_DEPENDENCIES}
                  COMMENT "Compile PyMMG dependencies in ALL.")
install(TARGETS ${PYMMG_DEPENDENCIES} DESTINATION pymmg/libs)
