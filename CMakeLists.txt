cmake_minimum_required(VERSION 3.18...3.30)

set(_openlbm_pyproject "${CMAKE_CURRENT_SOURCE_DIR}/pyproject.toml")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_openlbm_pyproject}")

if(DEFINED SKBUILD_PROJECT_VERSION AND NOT "${SKBUILD_PROJECT_VERSION}" STREQUAL "")
    set(OPENLBM_VERSION "${SKBUILD_PROJECT_VERSION}")
else()
    file(STRINGS "${_openlbm_pyproject}" _pyproject_lines ENCODING UTF-8)
    set(_in_project_section FALSE)
    set(OPENLBM_VERSION "")
    foreach(_line IN LISTS _pyproject_lines)
        if(_line MATCHES "^[ \t]*\\[project\\][ \t]*$")
            set(_in_project_section TRUE)
        elseif(_line MATCHES "^[ \t]*\\[")
            set(_in_project_section FALSE)
        elseif(_in_project_section AND _line MATCHES "^[ \t]*version[ \t]*=[ \t]*\"([^\"]+)\"")
            set(OPENLBM_VERSION "${CMAKE_MATCH_1}")
            break()
        endif()
    endforeach()
endif()

if("${OPENLBM_VERSION}" STREQUAL "")
    message(FATAL_ERROR "Could not determine [project].version from ${_openlbm_pyproject}")
endif()

if(OPENLBM_VERSION MATCHES "^([0-9]+\\.[0-9]+\\.[0-9]+(\\.[0-9]+)?)")
    set(_openlbm_cmake_version "${CMAKE_MATCH_1}")
else()
    message(FATAL_ERROR "OPENLBM_VERSION '${OPENLBM_VERSION}' does not start with a valid numeric version")
endif()

project(openlbm VERSION ${_openlbm_cmake_version} LANGUAGES CXX)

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

set(_openlbm_version_header "${CMAKE_CURRENT_BINARY_DIR}/generated/openlbm_version.hpp")
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(_openlbm_version_content "#pragma once\n#ifndef OPENLBM_VERSION\n#define OPENLBM_VERSION \"${OPENLBM_VERSION}\"\n#endif\n")
set(_openlbm_existing_version_content "")
if(EXISTS "${_openlbm_version_header}")
    file(READ "${_openlbm_version_header}" _openlbm_existing_version_content)
endif()
if(NOT "${_openlbm_existing_version_content}" STREQUAL "${_openlbm_version_content}")
    file(WRITE "${_openlbm_version_header}" "${_openlbm_version_content}")
endif()

target_include_directories(openlbm
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/cpp/include>
    PRIVATE
        "${CMAKE_CURRENT_BINARY_DIR}/generated"
)

target_compile_definitions(openlbm
    PRIVATE
        OPENLBM_EXPORTS
        OPENLBM_BUILD_DLL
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
        /fp:precise
    )
    if(OPENLBM_NATIVE_ARCH)
        message(STATUS "OPENLBM_NATIVE_ARCH is ignored for MSVC; pass explicit /arch:* flags via CMAKE_CXX_FLAGS if desired.")
    endif()
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(openlbm PRIVATE
        -Wall
        -Wextra
        -Wshadow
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
