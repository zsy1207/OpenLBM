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

# OpenLBM uses standard headers rather than C++20 modules. Disabling CMake's
# automatic C++20 module dependency scanning avoids unnecessary scan steps and
# prevents Ninja + GCC 14+/Clang from passing -fmodules-ts flags that make
# ccache treat compilations as uncacheable.
if(NOT DEFINED CMAKE_CXX_SCAN_FOR_MODULES)
    set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
endif()

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type (Debug, Release, RelWithDebInfo, MinSizeRel)" FORCE)
endif()

option(
    OPENLBM_NATIVE_ARCH
    "Enable native host CPU tuning (-march=native or -mcpu=native on GCC/Clang). Leave OFF for portable wheels."
    OFF
)

include(CheckCXXSourceCompiles)

set(_openlbm_can_probe_avx2 TRUE)
if(APPLE AND DEFINED CMAKE_OSX_ARCHITECTURES AND NOT "${CMAKE_OSX_ARCHITECTURES}" STREQUAL "")
    list(LENGTH CMAKE_OSX_ARCHITECTURES _openlbm_osx_arch_count)
    if(NOT _openlbm_osx_arch_count EQUAL 1 OR NOT CMAKE_OSX_ARCHITECTURES STREQUAL "x86_64")
        set(_openlbm_can_probe_avx2 FALSE)
    endif()
endif()

set(_openlbm_target_is_x86_64 FALSE)
set(_openlbm_compiler_supports_avx2 FALSE)
if(_openlbm_can_probe_avx2)
    check_cxx_source_compiles("
        #if !(defined(__x86_64__) || defined(_M_X64)) || defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__i386__) || defined(_M_IX86)
        #error \"Target is not 64-bit x86-64\"
        #endif
        int main() { return 0; }
    " OPENLBM_TARGET_IS_X86_64)
    if(OPENLBM_TARGET_IS_X86_64)
        set(_openlbm_target_is_x86_64 TRUE)
    endif()
endif()

if(_openlbm_target_is_x86_64 AND NOT OPENLBM_NATIVE_ARCH)
    set(_openlbm_saved_required_flags "${CMAKE_REQUIRED_FLAGS}")
    if(MSVC)
        set(CMAKE_REQUIRED_FLAGS "/arch:AVX2")
        check_cxx_source_compiles("
            #if !defined(__AVX2__)
            #error \"MSVC /arch:AVX2 did not define __AVX2__\"
            #endif
            int main() { return 0; }
        " OPENLBM_COMPILER_SUPPORTS_AVX2_FMA)
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        set(CMAKE_REQUIRED_FLAGS "-mavx2 -mfma")
        check_cxx_source_compiles("
            #if !defined(__AVX2__) || !defined(__FMA__)
            #error \"Compiler did not define __AVX2__ and __FMA__\"
            #endif
            int main() { return 0; }
        " OPENLBM_COMPILER_SUPPORTS_AVX2_FMA)
    else()
        set(OPENLBM_COMPILER_SUPPORTS_AVX2_FMA FALSE)
    endif()
    set(CMAKE_REQUIRED_FLAGS "${_openlbm_saved_required_flags}")
    if(OPENLBM_COMPILER_SUPPORTS_AVX2_FMA)
        set(_openlbm_compiler_supports_avx2 TRUE)
    endif()
endif()

set(_openlbm_default_runtime_dispatch OFF)
if(_openlbm_target_is_x86_64 AND _openlbm_compiler_supports_avx2 AND NOT OPENLBM_NATIVE_ARCH)
    set(_openlbm_default_runtime_dispatch ON)
endif()

option(
    OPENLBM_RUNTIME_DISPATCH
    "Enable split-TU runtime AVX2/FMA dispatch on portable x86-64 builds (defaults ON for portable x86-64, OFF on ARM64/Win32/universal or OPENLBM_NATIVE_ARCH=ON)."
    ${_openlbm_default_runtime_dispatch}
)

set(_openlbm_use_runtime_avx2 OFF)
if(OPENLBM_RUNTIME_DISPATCH AND _openlbm_target_is_x86_64 AND _openlbm_compiler_supports_avx2 AND NOT OPENLBM_NATIVE_ARCH)
    set(_openlbm_use_runtime_avx2 ON)
endif()

option(
    OPENLBM_BUILD_STATIC
    "Build static library target openlbm_static (non-SKBUILD builds only)."
    ON
)

find_package(OpenMP REQUIRED)

set(_openlbm_sources
    cpp/src/grid.cpp
    cpp/src/cpu_dispatch.cpp
    cpp/src/spectral.cpp
    cpp/src/operator.cpp
    cpp/src/solver.cpp
    cpp/src/c_api.cpp
    cpp/src/kernels/spectral_kernels_baseline.cpp
    cpp/src/kernels/operator_kernels_baseline.cpp
    cpp/src/kernels/solver_kernels_baseline.cpp
)

set(_openlbm_avx2_objects "")
if(_openlbm_use_runtime_avx2)
    set(_openlbm_avx2_sources
        cpp/src/kernels/spectral_kernels_avx2.cpp
        cpp/src/kernels/operator_kernels_avx2.cpp
        cpp/src/kernels/solver_kernels_avx2.cpp
    )
    # Compile AVX2/FMA kernels in a dedicated OBJECT library with LTO/IPO
    # explicitly disabled so cross-TU IPO/LTO can never hoist VEX/AVX2/BMI
    # instructions into baseline translation units.
    add_library(openlbm_avx2_kernels OBJECT ${_openlbm_avx2_sources})
    set_target_properties(openlbm_avx2_kernels PROPERTIES
        INTERPROCEDURAL_OPTIMIZATION OFF
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
    )
    set(_openlbm_avx2_objects $<TARGET_OBJECTS:openlbm_avx2_kernels>)
endif()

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

function(_openlbm_configure_library target_name)
    target_compile_features(${target_name} PUBLIC cxx_std_20)
    set_target_properties(${target_name} PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        POSITION_INDEPENDENT_CODE ON
    )

    target_include_directories(${target_name}
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/cpp/include>
        PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/cpp/src"
            "${CMAKE_CURRENT_BINARY_DIR}/generated"
    )

    target_compile_definitions(${target_name}
        PRIVATE
            $<$<CXX_COMPILER_ID:MSVC>:__restrict__=__restrict>
            $<$<CXX_COMPILER_ID:MSVC>:NOMINMAX>
    )
    if(_openlbm_use_runtime_avx2)
        target_compile_definitions(${target_name} PRIVATE OPENLBM_ENABLE_RUNTIME_AVX2=1)
    endif()

    if(MSVC)
        target_compile_options(${target_name} PRIVATE
            /W4
            /fp:precise
        )
        if(OPENLBM_NATIVE_ARCH)
            message(STATUS "OPENLBM_NATIVE_ARCH is ignored for MSVC; pass explicit /arch:* flags via CMAKE_CXX_FLAGS if desired.")
        endif()
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        target_compile_options(${target_name} PRIVATE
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
                target_compile_options(${target_name} PRIVATE -mcpu=native)
            else()
                target_compile_options(${target_name} PRIVATE -march=native)
            endif()
        endif()
    endif()
endfunction()

if(TARGET openlbm_avx2_kernels)
    _openlbm_configure_library(openlbm_avx2_kernels)
    target_link_libraries(openlbm_avx2_kernels PRIVATE OpenMP::OpenMP_CXX)
    if(MSVC)
        target_compile_options(openlbm_avx2_kernels PRIVATE /arch:AVX2 /GL-)
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        target_compile_options(openlbm_avx2_kernels PRIVATE -mavx2 -mfma -fno-lto)
    endif()
endif()

add_library(openlbm SHARED ${_openlbm_sources} ${_openlbm_avx2_objects})
add_library(openlbm::openlbm ALIAS openlbm)
_openlbm_configure_library(openlbm)
target_compile_definitions(openlbm
    PRIVATE
        OPENLBM_EXPORTS
        OPENLBM_BUILD_DLL
)
target_link_libraries(openlbm
    PRIVATE
        OpenMP::OpenMP_CXX
)

if(NOT SKBUILD AND OPENLBM_BUILD_STATIC)
    add_library(openlbm_static STATIC ${_openlbm_sources} ${_openlbm_avx2_objects})
    add_library(openlbm::openlbm_static ALIAS openlbm_static)
    _openlbm_configure_library(openlbm_static)
    target_compile_definitions(openlbm_static
        PUBLIC
            OPENLBM_STATIC
    )
    target_link_libraries(openlbm_static
        PUBLIC
            OpenMP::OpenMP_CXX
    )
endif()

if(SKBUILD)
    install(TARGETS openlbm
        LIBRARY DESTINATION openlbm
        RUNTIME DESTINATION openlbm
        ARCHIVE DESTINATION openlbm EXCLUDE_FROM_ALL
    )
else()
    include(GNUInstallDirs)
    include(CMakePackageConfigHelpers)

    set(_openlbm_install_targets openlbm)
    target_include_directories(openlbm
        PUBLIC
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    )
    if(TARGET openlbm_static)
        list(APPEND _openlbm_install_targets openlbm_static)
        target_include_directories(openlbm_static
            PUBLIC
                $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
        )
    endif()

    install(TARGETS ${_openlbm_install_targets}
        EXPORT openlbmTargets
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        INCLUDES DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    )

    install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/cpp/include/openlbm/"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/openlbm"
        FILES_MATCHING PATTERN "*.hpp"
    )

    install(EXPORT openlbmTargets
        FILE openlbmTargets.cmake
        NAMESPACE openlbm::
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/openlbm"
    )

    set(_openlbm_config_cmake "${CMAKE_CURRENT_BINARY_DIR}/generated/openlbmConfig.cmake")
    set(_openlbm_config_content
        "include(CMakeFindDependencyMacro)\nfind_dependency(OpenMP)\ninclude(\"\${CMAKE_CURRENT_LIST_DIR}/openlbmTargets.cmake\")\n"
    )
    set(_openlbm_existing_config_content "")
    if(EXISTS "${_openlbm_config_cmake}")
        file(READ "${_openlbm_config_cmake}" _openlbm_existing_config_content)
    endif()
    if(NOT "${_openlbm_existing_config_content}" STREQUAL "${_openlbm_config_content}")
        file(WRITE "${_openlbm_config_cmake}" "${_openlbm_config_content}")
    endif()

    set(_openlbm_config_version_cmake "${CMAKE_CURRENT_BINARY_DIR}/generated/openlbmConfigVersion.cmake")
    write_basic_package_version_file(
        "${_openlbm_config_version_cmake}"
        VERSION "${_openlbm_cmake_version}"
        COMPATIBILITY SameMajorVersion
    )

    install(FILES
        "${_openlbm_config_cmake}"
        "${_openlbm_config_version_cmake}"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/openlbm"
    )

    include(CTest)
    if(BUILD_TESTING)
        enable_language(C)
        find_package(Threads REQUIRED)

        function(_openlbm_add_cpp_test test_name source_file link_target)
            if(NOT EXISTS "${source_file}")
                return()
            endif()
            add_executable(${test_name} "${source_file}")
            target_link_libraries(${test_name} PRIVATE ${link_target} Threads::Threads)
            target_compile_features(${test_name} PRIVATE cxx_std_20)
            set_target_properties(${test_name} PROPERTIES
                CXX_STANDARD 20
                CXX_STANDARD_REQUIRED ON
                CXX_EXTENSIONS OFF
            )
            if(MSVC)
                target_compile_options(${test_name} PRIVATE /W4)
            elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
                target_compile_options(${test_name} PRIVATE -Wall -Wextra -Werror)
            endif()
            if(WIN32 AND "${link_target}" STREQUAL "openlbm")
                add_custom_command(TARGET ${test_name} POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        $<TARGET_FILE:openlbm>
                        $<TARGET_FILE_DIR:${test_name}>
                    COMMENT "Copying openlbm.dll to $<TARGET_FILE_DIR:${test_name}>"
                )
            endif()
            add_test(NAME ${test_name} COMMAND ${test_name})
        endfunction()

        function(_openlbm_add_c_test test_name link_target)
            set(_sources ${ARGN})
            foreach(_src IN LISTS _sources)
                if(NOT EXISTS "${_src}")
                    return()
                endif()
            endforeach()
            add_executable(${test_name} ${_sources})
            target_link_libraries(${test_name} PRIVATE ${link_target})
            if(NOT WIN32)
                target_link_libraries(${test_name} PRIVATE m)
            endif()
            set_target_properties(${test_name} PROPERTIES
                C_STANDARD 11
                C_STANDARD_REQUIRED ON
                C_EXTENSIONS OFF
            )
            if(MSVC)
                target_compile_options(${test_name} PRIVATE /W4)
            elseif(CMAKE_C_COMPILER_ID STREQUAL "GNU" OR CMAKE_C_COMPILER_ID MATCHES "Clang")
                target_compile_options(${test_name} PRIVATE -Wall -Wextra -Werror)
            endif()
            if(WIN32 AND "${link_target}" STREQUAL "openlbm")
                add_custom_command(TARGET ${test_name} POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        $<TARGET_FILE:openlbm>
                        $<TARGET_FILE_DIR:${test_name}>
                    COMMENT "Copying openlbm.dll to $<TARGET_FILE_DIR:${test_name}>"
                )
            endif()
            add_test(NAME ${test_name} COMMAND ${test_name})
        endfunction()

        _openlbm_add_cpp_test(
            cpp_grid_validation_test
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp_grid_validation_test.cpp"
            openlbm
        )
        _openlbm_add_cpp_test(
            cpp_api_compat_test
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp_api_compat_test.cpp"
            openlbm
        )
        _openlbm_add_cpp_test(
            cpp_solver_old_header_abi_test
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp_solver_old_header_abi_test.cpp"
            openlbm
        )
        _openlbm_add_cpp_test(
            cpp_solver_compat_test
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp_solver_compat_test.cpp"
            openlbm
        )
        _openlbm_add_cpp_test(
            cpp_imex_schur_test
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp_imex_schur_test.cpp"
            openlbm
        )
        if(TARGET cpp_imex_schur_test)
            find_package(Threads REQUIRED)
            target_link_libraries(cpp_imex_schur_test PRIVATE OpenMP::OpenMP_CXX Threads::Threads)
        endif()
        _openlbm_add_cpp_test(
            cpp_c_api_abi_test
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp_c_api_abi_test.cpp"
            openlbm
        )
        _openlbm_add_cpp_test(
            c_api_basic_state_compat_test
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/c_api_basic_state_compat_test.cpp"
            openlbm
        )
        if(TARGET openlbm_static)
            _openlbm_add_cpp_test(
                cpp_api_compat_test_static
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp_api_compat_test.cpp"
                openlbm_static
            )
            _openlbm_add_cpp_test(
                cpp_solver_old_header_abi_test_static
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp_solver_old_header_abi_test.cpp"
                openlbm_static
            )
            _openlbm_add_cpp_test(
                cpp_solver_compat_test_static
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp_solver_compat_test.cpp"
                openlbm_static
            )
            _openlbm_add_cpp_test(
                cpp_c_api_abi_test_static
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp_c_api_abi_test.cpp"
                openlbm_static
            )
            _openlbm_add_cpp_test(
                cpp_runtime_dispatch_test
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp_runtime_dispatch_test.cpp"
                openlbm_static
            )
            if(TARGET cpp_runtime_dispatch_test)
                target_include_directories(cpp_runtime_dispatch_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/cpp/src")
                if(_openlbm_use_runtime_avx2)
                    target_compile_definitions(cpp_runtime_dispatch_test PRIVATE OPENLBM_ENABLE_RUNTIME_AVX2=1)
                endif()
            endif()
        endif()
        _openlbm_add_c_test(
            c_abi_v01_compat_test
            openlbm
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/c_abi_v01_caller.c"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/c_abi_current_header.c"
        )
        _openlbm_add_c_test(
            c_abi_size_neg_test
            openlbm
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/c_abi_size_neg_test.c"
        )

        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp_slab_basis_test.cpp")
            add_executable(cpp_slab_basis_test "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp_slab_basis_test.cpp")
            target_include_directories(cpp_slab_basis_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/cpp/src")
            target_compile_features(cpp_slab_basis_test PRIVATE cxx_std_20)
            set_target_properties(cpp_slab_basis_test PROPERTIES
                CXX_STANDARD 20
                CXX_STANDARD_REQUIRED ON
                CXX_EXTENSIONS OFF
            )
            if(MSVC)
                target_compile_options(cpp_slab_basis_test PRIVATE /W4)
            elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
                target_compile_options(cpp_slab_basis_test PRIVATE -Wall -Wextra -Werror)
            endif()
            add_test(NAME cpp_slab_basis_test COMMAND cpp_slab_basis_test)
        endif()
    endif()
endif()
