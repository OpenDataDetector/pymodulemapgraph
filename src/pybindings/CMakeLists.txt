# Set C++ standard
set(CMAKE_CXX_STANDARD 20 CACHE STRING "C++ standard used for compiling")
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE OFF)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --extended-lambda")

find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

CPMAddPackage(
  NAME pybind11
  URL "https://github.com/pybind/pybind11/archive/refs/tags/v3.0.1.tar.gz"
  URL_HASH SHA256=741633da746b7c738bb71f1854f957b9da660bcd2dce68d71949037f0969d0ca
  OVERRIDE_FIND_PACKAGE
  EXCLUDE_FROM_ALL ON
  OPTIONS "PYBIND11_INSTALL OFF")

add_library(pybindmmg SHARED pybindmmg.cu)


target_link_libraries(pybindmmg PUBLIC Python3::Python pybind11::headers pybind11::module)
target_include_directories(
    pybindmmg
    PRIVATE
    $<TARGET_PROPERTY:ModuleMapGraph::GPU,INCLUDE_DIRECTORIES>)
target_link_libraries(
    pybindmmg
    PUBLIC
    $<TARGET_PROPERTY:ModuleMapGraph::GPU,INTERFACE_LINK_LIBRARIES> $<TARGET_PROPERTY:ModuleMapGraph::GPU,LINK_LIBRARIES>)

    target_compile_features (pybindmmg INTERFACE cxx_std_20)
set_target_properties(pybindmmg PROPERTIES
  VERSION ${PyMMG_VERSION}
  SOVERSION ${PyMMG_VERSION_MAJOR}
  BUILD_WITH_INSTALL_RPATH ON
  INSTALL_RPATH_USE_LINK_PATH ON
  OUTPUT_NAME "pybindmmg"
  PREFIX ""
  CUDA_STANDARD 20)
set_property(TARGET pybindmmg APPEND PROPERTY INSTALL_RPATH "${PYMMG_INSTALL_RPATH}")
install(TARGETS pybindmmg DESTINATION ${LIBS_OUTPUT_DIRECTORY})

target_compile_definitions(pybindmmg PRIVATE $<TARGET_PROPERTY:ModuleMapGraph::GPU,INTERFACE_COMPILE_DEFINITIONS>)

# The wrapper instantiates MMG templates directly, including their math settings.
target_compile_options(pybindmmg PRIVATE $<TARGET_PROPERTY:ModuleMapGraph::GPU,INTERFACE_COMPILE_OPTIONS>)
