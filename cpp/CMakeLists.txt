cmake_minimum_required(VERSION 3.20)
project(riven_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(MSVC)
  add_compile_options(/W4 /EHsc /utf-8 $<$<CONFIG:Release>:/O2>)
else()
  add_compile_options(-Wall -Wextra $<$<CONFIG:Release>:-O3>)
endif()
if(MINGW)
  # Python does not look for the MinGW runtime DLLs on PATH, so link them in.
  add_link_options(-static)
endif()

include(FetchContent)

# Eigen is header-only; pin a released tag for reproducibility.
FetchContent_Declare(
  eigen
  GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
  GIT_TAG 3.4.0
  GIT_SHALLOW TRUE
)
set(EIGEN_BUILD_DOC OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(EIGEN_BUILD_TESTING OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(eigen)

# pybind11 comes from the already-installed pip package, which avoids a
# second network fetch and keeps the Python ABI in sync with whatever
# interpreter built it.
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
execute_process(
  COMMAND "${Python3_EXECUTABLE}" -c "import pybind11; print(pybind11.get_cmake_dir())"
  OUTPUT_VARIABLE pybind11_DIR
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE pybind11_rc
)
if(NOT pybind11_rc EQUAL 0)
  message(FATAL_ERROR "Failed to locate pybind11 CMake directory via ${Python3_EXECUTABLE}")
endif()
find_package(pybind11 CONFIG REQUIRED)

add_library(riven_cpp_core STATIC
  src/gates.cpp
  src/statevector.cpp
  src/density_matrix.cpp
  src/noise.cpp
)
set_target_properties(riven_cpp_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(riven_cpp_core PUBLIC include)
target_link_libraries(riven_cpp_core PUBLIC Eigen3::Eigen)

pybind11_add_module(riven_cpp bindings/bindings.cpp)
target_link_libraries(riven_cpp PRIVATE riven_cpp_core)

# Smoke-test executable (plain asserts, no external test framework) so the
# core can be sanity-checked without going through Python bindings.
add_executable(riven_cpp_smoke_test tests/test_core.cpp)
target_link_libraries(riven_cpp_smoke_test PRIVATE riven_cpp_core)

enable_testing()
add_test(NAME riven_cpp_smoke_test COMMAND riven_cpp_smoke_test)

# Install the extension module next to the Python package so `import
# riven_cpp` works without a separate install step during development.
install(TARGETS riven_cpp LIBRARY DESTINATION "${CMAKE_SOURCE_DIR}/../python/riven")
