cmake_minimum_required(VERSION 3.18...3.30)

if(NOT DEFINED OPENLBM_VERSION OR OPENLBM_VERSION STREQUAL "")
    if(DEFINED SKBUILD_PROJECT_VERSION AND NOT SKBUILD_PROJECT_VERSION STREQUAL "")
        set(OPENLBM_VERSION "${SKBUILD_PROJECT_VERSION}")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/pyproject.toml")
        file(READ "${CMAKE_CURRENT_SOURCE_DIR}/pyproject.toml" _openlbm_pyproject)
        if(_openlbm_pyproject MATCHES "\\[project\\][^\\[]*version[ \t]*=[ \t]*\"([^\"]+)\"")
            set(OPENLBM_VERSION "${CMAKE_MATCH_1}")
        endif()
    endif()
endif()
if(NOT DEFINED OPENLBM_VERSION OR OPENLBM_VERSION STREQUAL "")
    message(FATAL_ERROR "Could not determine OPENLBM_VERSION from SKBUILD_PROJECT_VERSION or pyproject.toml")
endif()

if(OPENLBM_VERSION MATCHES "^([0-9]+\\.[0-9]+\\.[0-9]+)")
    project(openlbm VERSION "${CMAKE_MATCH_1}" LANGUAGES CXX)
else()
    project(openlbm LANGUAGES CXX)
endif()

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type (Debug, Release, RelWithDebInfo, MinSizeRel)" FORCE)
endif()

option(
    OPENLBM_NATIVE_ARCH
    "Enable native host CPU tuning (-march=native or -mcpu=native on GCC/Clang). Leave OFF for portable wheels."
    OFF
)

find_package(OpenMP REQUIRED)

add_library(openlbm SHARED
    cpp/src/grid.cpp
    cpp/src/spectral.cpp
    cpp/src/operator.cpp
    cpp/src/solver.cpp
    cpp/src/c_api.cpp
)

target_compile_features(openlbm PUBLIC cxx_std_20)
set_target_properties(openlbm PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(openlbm
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/cpp/include>
)

target_compile_definitions(openlbm
    PRIVATE
        OPENLBM_EXPORTS
        OPENLBM_VERSION_TOKEN=${OPENLBM_VERSION}
        $<$<CXX_COMPILER_ID:MSVC>:__restrict__=__restrict>
        $<$<CXX_COMPILER_ID:MSVC>:NOMINMAX>
)

target_link_libraries(openlbm
    PRIVATE
        OpenMP::OpenMP_CXX
)

if(MSVC)
    target_compile_options(openlbm PRIVATE
        /W4
        /fp:contract
    )
    if(OPENLBM_NATIVE_ARCH)
        message(STATUS "OPENLBM_NATIVE_ARCH is ignored for MSVC; pass explicit /arch:* flags via CMAKE_CXX_FLAGS if desired.")
    endif()
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(openlbm PRIVATE
        -Wall
        -Wextra
        -ffp-contract=fast
        -fno-math-errno
        -fno-trapping-math
        $<$<CXX_COMPILER_ID:GNU>:-fcx-limited-range>
    )
    if(OPENLBM_NATIVE_ARCH)
        string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _openlbm_processor)
        if(_openlbm_processor MATCHES "^(aarch64|arm64)")
            target_compile_options(openlbm PRIVATE -mcpu=native)
        else()
            target_compile_options(openlbm PRIVATE -march=native)
        endif()
    endif()
endif()

if(SKBUILD)
    install(TARGETS openlbm
        LIBRARY DESTINATION openlbm
        RUNTIME DESTINATION openlbm
        ARCHIVE DESTINATION openlbm EXCLUDE_FROM_ALL
    )
else()
    include(GNUInstallDirs)
    install(TARGETS openlbm
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    )
endif()
