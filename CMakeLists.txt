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

option(
    OPENLBM_BUILD_STATIC
    "Build static library target openlbm_static (non-SKBUILD builds only)."
    ON
)

option(
    OPENLBM_WERROR
    "Treat C/C++ compiler warnings as errors (-Werror on GCC/Clang, /WX on MSVC). Intended for strict CI and developer builds; leave OFF for downstream/sdist builds."
    OFF
)

find_package(OpenMP REQUIRED)

set(_openlbm_sources
    cpp/src/grid.cpp
    cpp/src/spectral.cpp
    cpp/src/operator.cpp
    cpp/src/zonal_preconditioner.cpp
    cpp/src/solver.cpp
    cpp/src/c_api.cpp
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

function(_openlbm_configure_library target_name)
    target_compile_features(${target_name} PUBLIC cxx_std_20)
    set_target_properties(${target_name} PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        POSITION_INDEPENDENT_CODE ON
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
    )

    target_include_directories(${target_name}
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/cpp/include>
        PRIVATE
            "${CMAKE_CURRENT_BINARY_DIR}/generated"
    )

    target_compile_definitions(${target_name}
        PRIVATE
            $<$<CXX_COMPILER_ID:MSVC>:NOMINMAX>
    )

    if(MSVC)
        target_compile_options(${target_name} PRIVATE
            /W4
            /fp:precise
        )
        if(OPENLBM_WERROR)
            target_compile_options(${target_name} PRIVATE /WX)
        endif()
        if(OPENLBM_NATIVE_ARCH)
            message(STATUS "OPENLBM_NATIVE_ARCH is ignored for MSVC; pass explicit /arch:* flags via CMAKE_CXX_FLAGS if desired.")
        endif()
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        target_compile_options(${target_name} PRIVATE
            -Wall
            -Wextra
            -Wshadow
            -ffp-contract=fast
            -fno-math-errno
            -fno-trapping-math
            $<$<CXX_COMPILER_ID:GNU>:-fcx-limited-range>
        )
        if(OPENLBM_WERROR)
            target_compile_options(${target_name} PRIVATE -Werror)
        endif()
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

add_library(openlbm SHARED ${_openlbm_sources})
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

# Python wheels ship the C ABI only on MSVC Windows. Static CRT ownership is
# private to this DLL; standalone shared/static C++ targets keep their usual
# /MD ABI. The wheel never returns allocation ownership across the C ABI.
if(SKBUILD AND WIN32 AND MSVC)
    string(TOUPPER "${CMAKE_BUILD_TYPE}" _openlbm_build_type)
    if(NOT CMAKE_CONFIGURATION_TYPES AND _openlbm_build_type STREQUAL "DEBUG")
        message(FATAL_ERROR "Debug MSVC Python wheels are not redistributable")
    endif()
    target_compile_definitions(openlbm PRIVATE OPENLBM_WHEEL_C_ABI_ONLY)
    set_target_properties(openlbm PROPERTIES
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>"
        WINDOWS_EXPORT_ALL_SYMBOLS OFF
    )
endif()

if(NOT SKBUILD AND OPENLBM_BUILD_STATIC)
    add_library(openlbm_static STATIC ${_openlbm_sources})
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
    if(WIN32 AND MSVC)
        install(CODE [[
            string(TOUPPER "${CMAKE_INSTALL_CONFIG_NAME}" _openlbm_install_type)
            if(_openlbm_install_type STREQUAL "DEBUG")
                message(FATAL_ERROR "Debug MSVC Python wheels are not redistributable")
            endif()
        ]])
    endif()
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
    # The shared library links OpenMP privately. The installed static target
    # exports a CXX OpenMP dependency when CXX is enabled by the consumer.
    # A C-only consumer of the shared C ABI must not require a C++ compiler.
    # Static consumers should enable CXX in their downstream CMake project.
    set(_openlbm_config_content "")
    if(TARGET openlbm_static)
        string(APPEND _openlbm_config_content
            "if(CMAKE_CXX_COMPILER_LOADED)\n  include(CMakeFindDependencyMacro)\n  find_dependency(OpenMP COMPONENTS CXX)\nendif()\n"
        )
    endif()
    string(APPEND _openlbm_config_content
        "include(\"\${CMAKE_CURRENT_LIST_DIR}/openlbmTargets.cmake\")\n"
    )
    set(_openlbm_existing_config_content "")
    if(EXISTS "${_openlbm_config_cmake}")
        file(READ "${_openlbm_config_cmake}" _openlbm_existing_config_content)
    endif()
    if(NOT "${_openlbm_existing_config_content}" STREQUAL "${_openlbm_config_content}")
        file(WRITE "${_openlbm_config_cmake}" "${_openlbm_config_content}")
    endif()

    set(_openlbm_config_version_cmake "${CMAKE_CURRENT_BINARY_DIR}/generated/openlbmConfigVersion.cmake")
    # Public C++ layouts can change across 0.x minor releases. Do not advertise
    # cross-minor compatibility before the stable major-version contract starts.
    set(_openlbm_version_compatibility SameMajorVersion)
    if(PROJECT_VERSION_MAJOR EQUAL 0)
        set(_openlbm_version_compatibility SameMinorVersion)
    endif()
    write_basic_package_version_file(
        "${_openlbm_config_version_cmake}"
        VERSION "${_openlbm_cmake_version}"
        COMPATIBILITY ${_openlbm_version_compatibility}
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
                if(OPENLBM_WERROR)
                    target_compile_options(${test_name} PRIVATE /WX)
                endif()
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
                if(OPENLBM_WERROR)
                    target_compile_options(${test_name} PRIVATE /WX)
                endif()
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
            cpp_lazy_resting_btd_test
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp_lazy_resting_btd_test.cpp"
            openlbm
        )
        if(TARGET cpp_lazy_resting_btd_test)
            find_package(Threads REQUIRED)
            target_link_libraries(cpp_lazy_resting_btd_test PRIVATE OpenMP::OpenMP_CXX Threads::Threads)
        endif()
        _openlbm_add_cpp_test(
            cpp_precond_m0_fp_test
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp_precond_m0_fp_test.cpp"
            openlbm
        )
        if(TARGET cpp_precond_m0_fp_test)
            target_link_libraries(cpp_precond_m0_fp_test PRIVATE OpenMP::OpenMP_CXX)
        endif()
        _openlbm_add_cpp_test(
            cpp_spectral_batch_test
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp_spectral_batch_test.cpp"
            openlbm
        )
        if(TARGET cpp_spectral_batch_test)
            target_link_libraries(cpp_spectral_batch_test PRIVATE OpenMP::OpenMP_CXX)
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
            target_include_directories(cpp_slab_basis_test PRIVATE
                "${CMAKE_CURRENT_SOURCE_DIR}/cpp/include"
                "${CMAKE_CURRENT_SOURCE_DIR}/cpp/src"
            )
            target_compile_features(cpp_slab_basis_test PRIVATE cxx_std_20)
            set_target_properties(cpp_slab_basis_test PROPERTIES
                CXX_STANDARD 20
                CXX_STANDARD_REQUIRED ON
                CXX_EXTENSIONS OFF
            )
            if(MSVC)
                target_compile_options(cpp_slab_basis_test PRIVATE /W4)
                if(OPENLBM_WERROR)
                    target_compile_options(cpp_slab_basis_test PRIVATE /WX)
                endif()
            elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
                target_compile_options(cpp_slab_basis_test PRIVATE -Wall -Wextra -Werror)
            endif()
            add_test(NAME cpp_slab_basis_test COMMAND cpp_slab_basis_test)
        endif()

        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp_harmonic_ritz_test.cpp")
            add_executable(cpp_harmonic_ritz_test "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp_harmonic_ritz_test.cpp")
            target_include_directories(cpp_harmonic_ritz_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/cpp/src")
            target_compile_features(cpp_harmonic_ritz_test PRIVATE cxx_std_20)
            set_target_properties(cpp_harmonic_ritz_test PROPERTIES
                CXX_STANDARD 20
                CXX_STANDARD_REQUIRED ON
                CXX_EXTENSIONS OFF
            )
            if(MSVC)
                target_compile_options(cpp_harmonic_ritz_test PRIVATE /W4)
            elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
                target_compile_options(cpp_harmonic_ritz_test PRIVATE -Wall -Wextra -Werror)
            endif()
            add_test(NAME cpp_harmonic_ritz_test COMMAND cpp_harmonic_ritz_test)
        endif()

        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp_split_dense_test.cpp")
            add_executable(cpp_split_dense_test "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp_split_dense_test.cpp")
            target_include_directories(cpp_split_dense_test PRIVATE
                "${CMAKE_CURRENT_SOURCE_DIR}/cpp/include"
                "${CMAKE_CURRENT_SOURCE_DIR}/cpp/src"
            )
            target_compile_features(cpp_split_dense_test PRIVATE cxx_std_20)
            set_target_properties(cpp_split_dense_test PROPERTIES
                CXX_STANDARD 20
                CXX_STANDARD_REQUIRED ON
                CXX_EXTENSIONS OFF
            )
            if(MSVC)
                target_compile_options(cpp_split_dense_test PRIVATE /W4)
                if(OPENLBM_WERROR)
                    target_compile_options(cpp_split_dense_test PRIVATE /WX)
                endif()
            elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
                target_compile_options(cpp_split_dense_test PRIVATE -Wall -Wextra -Werror)
            endif()
            add_test(NAME cpp_split_dense_test COMMAND cpp_split_dense_test)
        endif()
    endif()
endif()
