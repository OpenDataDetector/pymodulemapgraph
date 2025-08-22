set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --extended-lambda")
add_library(
    ManyGraphBuilder SHARED
    ManyGraphBuilder.cu
)

target_link_libraries(ManyGraphBuilder GPU)
target_compile_features (CuPyGraphBuilder INTERFACE cxx_std_20)
set_target_properties(ManyGraphBuilder PROPERTIES VERSION ${PyMMG_VERSION} SOVERSION ${PyMMG_VERSION_MAJOR} BUILD_WITH_INSTALL_RPATH ON INSTALL_RPATH_USE_LINK_PATH ON)

install(TARGETS ManyGraphBuilder DESTINATION pymmg/libs)
