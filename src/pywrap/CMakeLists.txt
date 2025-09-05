# Set C++ standard
set(CMAKE_CXX_STANDARD 20 CACHE STRING "C++ standard used for compiling")
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE OFF)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --extended-lambda")

add_library(
    PyMmgWrapper SHARED
    PyMmgWrapper.cu
)

target_link_libraries(PyMmgWrapper GPU)
target_compile_features (PyMmgWrapper INTERFACE cxx_std_20)
set_target_properties(PyMmgWrapper PROPERTIES VERSION ${PyMMG_VERSION} SOVERSION ${PyMMG_VERSION_MAJOR} BUILD_WITH_INSTALL_RPATH ON INSTALL_RPATH_USE_LINK_PATH ON)
set_property(TARGET PyMmgWrapper APPEND PROPERTY INSTALL_RPATH
                                                          "${PYMMG_INSTALL_RPATH}")
install(TARGETS PyMmgWrapper DESTINATION ${LIBS_OUTPUT_DIRECTORY})


add_executable(PyMmgWrapperTest test.cu)
target_link_libraries(PyMmgWrapperTest PRIVATE GPU)

target_compile_features (PyMmgWrapperTest PRIVATE cxx_std_20)
set_target_properties(PyMmgWrapperTest PROPERTIES BUILD_WITH_INSTALL_RPATH ON INSTALL_RPATH_USE_LINK_PATH ON)
set_property(TARGET PyMmgWrapperTest APPEND PROPERTY INSTALL_RPATH
                                                          "${PYMMG_INSTALL_RPATH}")
install(TARGETS PyMmgWrapperTest DESTINATION ${LIBS_OUTPUT_DIRECTORY})
