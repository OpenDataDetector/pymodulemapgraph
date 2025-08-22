# Set C++ standard
set(CMAKE_CXX_STANDARD 20 CACHE STRING "C++ standard used for compiling")
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE OFF)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --extended-lambda")

add_library(
    ManyGraphBuilder SHARED
    ManyGraphBuilder.cu
)

target_link_libraries(ManyGraphBuilder GPU)
target_compile_features (ManyGraphBuilder INTERFACE cxx_std_20)
set_target_properties(ManyGraphBuilder PROPERTIES VERSION ${PyMMG_VERSION} SOVERSION ${PyMMG_VERSION_MAJOR} BUILD_WITH_INSTALL_RPATH ON INSTALL_RPATH_USE_LINK_PATH ON)
set_property(TARGET ManyGraphBuilder APPEND PROPERTY INSTALL_RPATH
                                                          "${PYMMG_INSTALL_RPATH}")
install(TARGETS ManyGraphBuilder DESTINATION ${LIBS_OUTPUT_DIRECTORY})

add_library(
    ManyEdgeLayerConnector SHARED
    ManyEdgeLayerConnector.cu
)

target_link_libraries(ManyEdgeLayerConnector GPU)
target_compile_features (ManyEdgeLayerConnector INTERFACE cxx_std_20)
set_target_properties(ManyEdgeLayerConnector PROPERTIES VERSION ${PyMMG_VERSION} SOVERSION ${PyMMG_VERSION_MAJOR} BUILD_WITH_INSTALL_RPATH ON INSTALL_RPATH_USE_LINK_PATH ON)
set_property(TARGET ManyEdgeLayerConnector APPEND PROPERTY INSTALL_RPATH
                                                          "${PYMMG_INSTALL_RPATH}")
install(TARGETS ManyEdgeLayerConnector DESTINATION ${LIBS_OUTPUT_DIRECTORY})
