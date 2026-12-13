cmake_minimum_required(VERSION 3.18)
project(neuralsearch_hnsw LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(NS_BUILD_PROFILE "Build the standalone HNSW profiling binary" OFF)

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_hnsw_cpp bindings.cpp hnsw_core.cpp)

# AVX2 when the toolchain supports it; the scalar path stays as the fallback.
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag("/arch:AVX2" HAS_MSVC_AVX2)
check_cxx_compiler_flag("-mavx2 -mfma" HAS_GCC_AVX2)
if(MSVC AND HAS_MSVC_AVX2)
  target_compile_options(_hnsw_cpp PRIVATE /arch:AVX2 /O2)
elseif(HAS_GCC_AVX2)
  target_compile_options(_hnsw_cpp PRIVATE -mavx2 -mfma -O3)
endif()

# Profiling binary: same core, no Python, timings and distance counts from
# inside C++. Off by default so normal builds stay unchanged.
if(NS_BUILD_PROFILE)
  add_executable(hnsw_profile profile_main.cpp hnsw_core.cpp)
  target_include_directories(hnsw_profile PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  if(MSVC AND HAS_MSVC_AVX2)
    target_compile_options(hnsw_profile PRIVATE /arch:AVX2 /O2)
  elseif(HAS_GCC_AVX2)
    target_compile_options(hnsw_profile PRIVATE -mavx2 -mfma -O3)
  endif()
  set_target_properties(hnsw_profile PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/profile"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_BINARY_DIR}/profile"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${CMAKE_CURRENT_BINARY_DIR}/profile"
  )
endif()

# Output lands next to the Python package. Multi-config generators (Visual
# Studio, Xcode) append the configuration name, so each config gets the same
# directory explicitly.
set(_ns_out "${CMAKE_CURRENT_SOURCE_DIR}/../../src/neuralsearch")
set_target_properties(_hnsw_cpp PROPERTIES
  PREFIX ""
  LIBRARY_OUTPUT_DIRECTORY "${_ns_out}"
  RUNTIME_OUTPUT_DIRECTORY "${_ns_out}"
  LIBRARY_OUTPUT_DIRECTORY_RELEASE "${_ns_out}"
  RUNTIME_OUTPUT_DIRECTORY_RELEASE "${_ns_out}"
  LIBRARY_OUTPUT_DIRECTORY_DEBUG "${_ns_out}"
  RUNTIME_OUTPUT_DIRECTORY_DEBUG "${_ns_out}"
  LIBRARY_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_ns_out}"
  RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_ns_out}"
)
