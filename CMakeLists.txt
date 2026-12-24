cmake_minimum_required(VERSION 3.20)
project(openlbm VERSION 0.1.0 LANGUAGES CXX)

option(OPENLBM_NATIVE_ARCH "Enable -march=native or -mcpu=native for local non-portable builds" OFF)

find_package(OpenMP)

add_library(openlbm SHARED
    cpp/src/grid.cpp
    cpp/src/spectral.cpp
    cpp/src/operator.cpp
    cpp/src/solver.cpp
    cpp/src/c_api.cpp
)

target_compile_features(openlbm PUBLIC cxx_std_20)
set_target_properties(openlbm PROPERTIES
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(openlbm PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/cpp/include"
)

target_compile_definitions(openlbm PRIVATE OPENLBM_EXPORTS)

if(OpenMP_CXX_FOUND)
    target_link_libraries(openlbm PUBLIC OpenMP::OpenMP_CXX)
endif()

if(MSVC)
    target_compile_options(openlbm PRIVATE
        /O2
        /W3
        /fp:fast
    )
else()
    target_compile_options(openlbm PRIVATE
        -O3
        -Wall
        -Wextra
        -ffp-contract=fast
        -fno-math-errno
        -fno-trapping-math
        -fcx-limited-range
    )
    if(OPENLBM_NATIVE_ARCH)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
            target_compile_options(openlbm PRIVATE -mcpu=native)
        else()
            target_compile_options(openlbm PRIVATE -march=native)
        endif()
    endif()
endif()
