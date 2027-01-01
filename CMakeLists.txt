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

option(
    OPENLBM_REQUIRE_AVX2_SECTION
    "Require linker support for the dedicated .text.openlbm.avx2 ELF section on standalone portable Linux x86-64 builds (always required for SKBUILD wheel builds)."
    OFF
)

find_package(OpenMP REQUIRED)

set(_openlbm_baseline_sources
    cpp/src/cpu_dispatch.cpp
    cpp/src/grid.cpp
    cpp/src/spectral.cpp
    cpp/src/spectral_kernels.cpp
    cpp/src/operator.cpp
    cpp/src/operator_kernels.cpp
    cpp/src/rest_integrator.cpp
    cpp/src/ordered_kernels.cpp
    cpp/src/zonal_preconditioner.cpp
    cpp/src/zonal_preconditioner_kernels.cpp
    cpp/src/solver.cpp
    cpp/src/solver_kernels.cpp
    cpp/src/c_api.cpp
)
set(_openlbm_sources ${_openlbm_baseline_sources})

include(CheckCXXSourceCompiles)
check_cxx_source_compiles(
    "
    #if (defined(__x86_64__) || defined(_M_X64)) && !defined(_M_ARM64EC) && !defined(__aarch64__) && !defined(_M_ARM64)
    int main() { return 0; }
    #else
    #error Target architecture is not native x86-64
    #endif
    "
    _openlbm_target_is_x86_64
)
check_cxx_source_compiles(
    "
    #if defined(__aarch64__) || defined(_M_ARM64) || defined(__arm64__)
    int main() { return 0; }
    #else
    #error Target architecture is not ARM64
    #endif
    "
    _openlbm_target_is_arm64
)

set(_openlbm_is_x86_64 FALSE)
if(_openlbm_target_is_x86_64 AND CMAKE_SIZEOF_VOID_P EQUAL 8)
    set(_openlbm_is_x86_64 TRUE)
endif()
if(APPLE AND CMAKE_OSX_ARCHITECTURES AND NOT CMAKE_OSX_ARCHITECTURES STREQUAL "x86_64")
    set(_openlbm_is_x86_64 FALSE)
endif()

set(_openlbm_enable_avx2_dispatch FALSE)
if(_openlbm_is_x86_64 AND NOT OPENLBM_NATIVE_ARCH)
    if(MSVC OR CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        set(_openlbm_enable_avx2_dispatch TRUE)
    endif()
endif()

if(_openlbm_enable_avx2_dispatch)
    set(_openlbm_avx2_sources
        cpp/src/spectral_kernels_avx2.cpp
        cpp/src/spectral_panels_avx2.cpp
        cpp/src/spectral_packed_avx2.cpp
        cpp/src/zonal_preconditioner_kernels_avx2.cpp
        cpp/src/operator_kernels_avx2.cpp
        cpp/src/ordered_kernels_avx2.cpp
        cpp/src/solver_kernels_avx2.cpp
    )
    list(APPEND _openlbm_sources ${_openlbm_avx2_sources})
    set_property(SOURCE ${_openlbm_baseline_sources} APPEND PROPERTY
        COMPILE_DEFINITIONS "OPENLBM_PORTABLE_BASELINE_TU=1"
    )
    if(MSVC)
        # Portable x86-64 MSVC/clang-cl builds must not inherit elevated /arch:*
        # flags (e.g., from environment CXXFLAGS="/arch:AVX2") into baseline TUs.
        # MSVC x64 has no /arch:SSE2 override, so strip inherited /arch:* flags
        # from CMAKE_CXX_FLAGS* while keeping OPENLBM_NATIVE_ARCH=ON unaffected.
        set(_openlbm_flag_vars
            CMAKE_CXX_FLAGS
            CMAKE_CXX_FLAGS_RELEASE
            CMAKE_CXX_FLAGS_RELWITHDEBINFO
            CMAKE_CXX_FLAGS_MINSIZEREL
            CMAKE_CXX_FLAGS_DEBUG
        )
        if(CMAKE_BUILD_TYPE)
            string(TOUPPER "${CMAKE_BUILD_TYPE}" _openlbm_cfg_upper)
            list(APPEND _openlbm_flag_vars "CMAKE_CXX_FLAGS_${_openlbm_cfg_upper}")
            list(REMOVE_DUPLICATES _openlbm_flag_vars)
        endif()
        foreach(_openlbm_flag_var IN LISTS _openlbm_flag_vars)
            if(DEFINED ${_openlbm_flag_var} AND NOT "${${_openlbm_flag_var}}" STREQUAL "")
                string(REGEX REPLACE "(^|[ \t]+)[/-][Aa][Rr][Cc][Hh]:[^ \t;\"]+" "\\1"
                    _openlbm_sanitized_flags "${${_openlbm_flag_var}}"
                )
                set(${_openlbm_flag_var} "${_openlbm_sanitized_flags}")
            endif()
        endforeach()
    endif()
    if(MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        set_source_files_properties(${_openlbm_baseline_sources} PROPERTIES
            COMPILE_OPTIONS "/clang:-mno-sse3;/clang:-mno-avx;/clang:-mno-avx2;/clang:-mno-fma"
        )
        set_property(SOURCE ${_openlbm_baseline_sources} APPEND PROPERTY
            COMPILE_OPTIONS "/clang:-fno-lto"
        )
        set_source_files_properties(${_openlbm_avx2_sources} PROPERTIES
            COMPILE_OPTIONS "/arch:AVX2;/clang:-fno-lto"
        )
    elseif(MSVC)
        set_source_files_properties(${_openlbm_baseline_sources} PROPERTIES
            COMPILE_OPTIONS "/GL-"
        )
        set_source_files_properties(${_openlbm_avx2_sources} PROPERTIES
            COMPILE_OPTIONS "/arch:AVX2;/GL-"
        )
    else()
        # Explicitly prevent baseline TUs from inheriting elevated SIMD flags
        # (e.g., via environment CXXFLAGS) while restricting AVX2+FMA strictly
        # to the runtime-dispatched *_avx2.cpp translation units.
        set_source_files_properties(${_openlbm_baseline_sources} PROPERTIES
            COMPILE_OPTIONS "-mno-sse3;-mno-avx;-mno-avx2;-mno-fma"
        )
        set_source_files_properties(${_openlbm_avx2_sources} PROPERTIES
            COMPILE_OPTIONS "-mavx2;-mfma;-fno-lto"
        )
        set_property(SOURCE cpp/src/solver_kernels_avx2.cpp APPEND PROPERTY
            COMPILE_OPTIONS "$<$<CXX_COMPILER_ID:GNU>:-fno-loop-unroll-and-jam>"
        )
    endif()
    # Match the separate products and sums of the portable BTD and
    # time-stepping code. Other dispatched kernels keep contraction enabled.
    if(NOT MSVC)
        set_property(SOURCE cpp/src/ordered_kernels_avx2.cpp APPEND PROPERTY
            COMPILE_OPTIONS "-ffp-contract=off")
    endif()
endif()
if(_openlbm_is_x86_64 AND OPENLBM_NATIVE_ARCH)
    set_property(SOURCE cpp/src/solver_kernels.cpp APPEND PROPERTY
        COMPILE_OPTIONS "$<$<CXX_COMPILER_ID:GNU>:-fno-loop-unroll-and-jam>"
    )
endif()

# The old scalar reduction is contraction-sensitive. Only the canonical portable
# GCC 14 Linux Release build has been validated bitwise for the packed path.
# Keep nondefault flags/configurations and embedding projects on the old kernel.
# Project/toolchain hooks can append otherwise invisible source-specific flags.
# Keep those builds on the original path; the definition is private to the AVX2 TU.
if(_openlbm_enable_avx2_dispatch AND CMAKE_SYSTEM_NAME STREQUAL "Linux"
   AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU"
   AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 14
   AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 15
   AND CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR
   AND NOT CMAKE_CROSSCOMPILING AND NOT CMAKE_TOOLCHAIN_FILE
   AND NOT CMAKE_PROJECT_INCLUDE AND NOT CMAKE_PROJECT_INCLUDE_BEFORE
   AND NOT CMAKE_PROJECT_TOP_LEVEL_INCLUDES
   AND NOT CMAKE_PROJECT_openlbm_INCLUDE AND NOT CMAKE_PROJECT_openlbm_INCLUDE_BEFORE
   AND NOT CMAKE_USER_MAKE_RULES_OVERRIDE AND NOT CMAKE_USER_MAKE_RULES_OVERRIDE_CXX
   AND NOT CMAKE_CXX_COMPILER_ARG1 AND NOT CMAKE_CXX_FLAGS
   AND NOT CMAKE_INTERPROCEDURAL_OPTIMIZATION AND NOT CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE)
    separate_arguments(_openlbm_release_flags NATIVE_COMMAND "${CMAKE_CXX_FLAGS_RELEASE}")
    if(_openlbm_release_flags STREQUAL "-O3;-DNDEBUG")
        # Evaluate target (including inherited/transitive) compile options for
        # each configuration. Do not infer the optimization level from its name.
        set(_openlbm_canonical_option "^(-Wall|-Wextra|-Wshadow|-Werror|-ffp-contract=fast|-fno-math-errno|-fno-trapping-math|-fcx-limited-range|-march=x86-64|-mtune=generic|-fopenmp|SHELL:-fopenmp)$")
        set(_openlbm_extra_options "$<FILTER:$<TARGET_PROPERTY:COMPILE_OPTIONS>,EXCLUDE,${_openlbm_canonical_option}>")
        set(_openlbm_no_option_override "$<NOT:$<BOOL:${_openlbm_extra_options}>>")
        set(_openlbm_no_target_flags "$<NOT:$<BOOL:$<TARGET_PROPERTY:COMPILE_FLAGS>>>")
        # Stock ccache/sccache only; an unknown launcher can inject unreported flags.
        set(_openlbm_extra_launcher "$<FILTER:$<TARGET_PROPERTY:CXX_COMPILER_LAUNCHER>,EXCLUDE,^(.*/)?(ccache|sccache)$>")
        set(_openlbm_no_launcher_override "$<NOT:$<BOOL:${_openlbm_extra_launcher}>>")
        set_property(SOURCE cpp/src/spectral_kernels_avx2.cpp APPEND PROPERTY COMPILE_DEFINITIONS
            "$<$<AND:$<CONFIG:Release>,${_openlbm_no_option_override},${_openlbm_no_target_flags},${_openlbm_no_launcher_override}>:OPENLBM_GCC14_CANONICAL_SCALAR=1>")
    endif()
endif()

function(_openlbm_write_file_if_changed file_path content)
    set(_existing_content "")
    if(EXISTS "${file_path}")
        file(READ "${file_path}" _existing_content)
    endif()
    if(NOT "${_existing_content}" STREQUAL "${content}")
        file(WRITE "${file_path}" "${content}")
    endif()
endfunction()

set(_openlbm_version_header "${CMAKE_CURRENT_BINARY_DIR}/generated/openlbm_version.hpp")
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(_openlbm_version_content "#pragma once\n#ifndef OPENLBM_VERSION\n#define OPENLBM_VERSION \"${OPENLBM_VERSION}\"\n#endif\n")
_openlbm_write_file_if_changed("${_openlbm_version_header}" "${_openlbm_version_content}")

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

    if(WIN32)
        target_compile_definitions(${target_name} PRIVATE NOMINMAX)
    endif()
    if(_openlbm_enable_avx2_dispatch)
        target_compile_definitions(${target_name} PRIVATE OPENLBM_ENABLE_AVX2_DISPATCH=1)
    endif()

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
            if(_openlbm_target_is_arm64)
                target_compile_options(${target_name} PRIVATE -mcpu=native)
            else()
                target_compile_options(${target_name} PRIVATE -march=native)
            endif()
        elseif(_openlbm_is_x86_64)
            # Explicitly anchor portable x86-64 builds to baseline x86-64 (SSE2)
            # so toolchains defaulting to x86-64-v3 (e.g., Ubuntu amd64v3) or
            # inherited -march flags never emit elevated SIMD outside *_avx2.cpp.
            target_compile_options(${target_name} PRIVATE -march=x86-64 -mtune=generic)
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
if(_openlbm_enable_avx2_dispatch AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Place AVX2+FMA translation unit code in a dedicated executable ELF section
    # (.text.openlbm.avx2) so stripped Linux wheels retain exact ISA isolation
    # boundaries across all executable bytes without relying on .symtab.
    set(_openlbm_avx2_ldscript "${CMAKE_CURRENT_BINARY_DIR}/generated/openlbm_avx2_section.ld")
    set(_openlbm_avx2_ldscript_content
        "SECTIONS {\n  .text.openlbm.avx2 : {\n    *_avx2*.o(.text .text.*)\n  }\n}\nINSERT AFTER .text;\n"
    )
    _openlbm_write_file_if_changed("${_openlbm_avx2_ldscript}" "${_openlbm_avx2_ldscript_content}")

    function(_openlbm_probe_avx2_ldscript_for_config _out_supported _out_log _cfg_name)
        set(_cfg_upper "")
        set(_cfg_cxx_flags "")
        set(_cfg_shared_flags "")
        set(_cache_suffix "")
        if(_cfg_name)
            string(TOUPPER "${_cfg_name}" _cfg_upper)
            set(_cfg_cxx_flags "${CMAKE_CXX_FLAGS_${_cfg_upper}}")
            set(_cfg_shared_flags "${CMAKE_SHARED_LINKER_FLAGS_${_cfg_upper}}")
            string(REGEX REPLACE "[^A-Za-z0-9_]" "_" _cache_suffix "_${_cfg_upper}")
        endif()

        set(_result_var "_OPENLBM_HAS_AVX2_LDSCRIPT${_cache_suffix}")
        set(_key_var "_OPENLBM_AVX2_LDSCRIPT_PROBE_KEY${_cache_suffix}")
        set(_probe_log "${CMAKE_CURRENT_BINARY_DIR}/generated/avx2_ldscript_probe${_cache_suffix}.log")

        set(_probe_raw_key
            "gen=${CMAKE_GENERATOR}|multi=${_openlbm_is_multi_config}|cfg=${_cfg_name}|compiler=${CMAKE_CXX_COMPILER}|arg1=${CMAKE_CXX_COMPILER_ARG1}|cxx=${CMAKE_CXX_FLAGS}|cxx_cfg=${_cfg_cxx_flags}|shared=${CMAKE_SHARED_LINKER_FLAGS}|shared_cfg=${_cfg_shared_flags}|linker_type=${CMAKE_LINKER_TYPE}|ldflags=$ENV{LDFLAGS}|script=${_openlbm_avx2_ldscript_content}"
        )
        string(SHA256 _probe_key "${_probe_raw_key}")

        if(NOT DEFINED ${_result_var} OR NOT "${${_key_var}}" STREQUAL "${_probe_key}")
            unset(${_result_var} CACHE)
            set(_probe_src "${CMAKE_CURRENT_BINARY_DIR}/generated/avx2_ldscript_probe")
            set(_probe_bin "${CMAKE_CURRENT_BINARY_DIR}/generated/avx2_ldscript_probe_build${_cache_suffix}")
            file(REMOVE_RECURSE "${_probe_bin}")
            file(MAKE_DIRECTORY "${_probe_src}")
            file(WRITE "${_probe_src}/CMakeLists.txt"
                "cmake_minimum_required(VERSION 3.18)\n"
                "project(openlbm_avx2_ldscript_probe LANGUAGES CXX)\n"
                "add_library(probe SHARED probe_avx2.cpp)\n"
                "target_link_options(probe PRIVATE \"LINKER:-T,\${OPENLBM_AVX2_LDSCRIPT}\")\n"
            )
            file(WRITE "${_probe_src}/probe_avx2.cpp"
                "extern \"C\" int openlbm_avx2_ldscript_probe() { return 0; }\n"
            )

            set(_probe_cmake_flags
                "-DCMAKE_CXX_COMPILER:FILEPATH=${CMAKE_CXX_COMPILER}"
                "-DCMAKE_CXX_FLAGS:STRING=${CMAKE_CXX_FLAGS}"
                "-DCMAKE_SHARED_LINKER_FLAGS:STRING=${CMAKE_SHARED_LINKER_FLAGS}"
                "-DCMAKE_CXX_SCAN_FOR_MODULES:BOOL=OFF"
                "-DOPENLBM_AVX2_LDSCRIPT:FILEPATH=${_openlbm_avx2_ldscript}"
            )
            if(CMAKE_CXX_COMPILER_ARG1)
                list(APPEND _probe_cmake_flags
                    "-DCMAKE_CXX_COMPILER_ARG1:STRING=${CMAKE_CXX_COMPILER_ARG1}"
                )
            endif()
            if(_openlbm_is_multi_config)
                list(APPEND _probe_cmake_flags
                    "-DCMAKE_CONFIGURATION_TYPES:STRING=${_cfg_name}"
                )
            elseif(_cfg_name)
                list(APPEND _probe_cmake_flags
                    "-DCMAKE_BUILD_TYPE:STRING=${_cfg_name}"
                )
            endif()
            if(_cfg_upper)
                if(DEFINED CMAKE_CXX_FLAGS_${_cfg_upper})
                    list(APPEND _probe_cmake_flags
                        "-DCMAKE_CXX_FLAGS_${_cfg_upper}:STRING=${_cfg_cxx_flags}"
                    )
                endif()
                if(DEFINED CMAKE_SHARED_LINKER_FLAGS_${_cfg_upper})
                    list(APPEND _probe_cmake_flags
                        "-DCMAKE_SHARED_LINKER_FLAGS_${_cfg_upper}:STRING=${_cfg_shared_flags}"
                    )
                endif()
            endif()
            if(DEFINED CMAKE_LINKER_TYPE AND NOT "${CMAKE_LINKER_TYPE}" STREQUAL "")
                list(APPEND _probe_cmake_flags
                    "-DCMAKE_LINKER_TYPE:STRING=${CMAKE_LINKER_TYPE}"
                )
            endif()
            if(DEFINED CMAKE_TOOLCHAIN_FILE AND NOT "${CMAKE_TOOLCHAIN_FILE}" STREQUAL "")
                list(APPEND _probe_cmake_flags
                    "-DCMAKE_TOOLCHAIN_FILE:FILEPATH=${CMAKE_TOOLCHAIN_FILE}"
                )
            endif()
            if(DEFINED CMAKE_SYSROOT AND NOT "${CMAKE_SYSROOT}" STREQUAL "")
                list(APPEND _probe_cmake_flags
                    "-DCMAKE_SYSROOT:PATH=${CMAKE_SYSROOT}"
                )
            endif()

            if(_openlbm_is_multi_config AND _cfg_name)
                set(CMAKE_TRY_COMPILE_CONFIGURATION "${_cfg_name}")
            endif()

            try_compile(
                ${_result_var}
                "${_probe_bin}"
                "${_probe_src}"
                openlbm_avx2_ldscript_probe
                probe
                CMAKE_FLAGS ${_probe_cmake_flags}
                OUTPUT_VARIABLE _probe_output
            )
            file(WRITE "${_probe_log}" "${_probe_output}")
            set(${_key_var}
                "${_probe_key}"
                CACHE INTERNAL
                "SHA-256 fingerprint of linker configuration for AVX2 linker script probe"
            )
        endif()

        set(${_out_supported} "${${_result_var}}" PARENT_SCOPE)
        set(${_out_log} "${_probe_log}" PARENT_SCOPE)
    endfunction()

    get_property(_openlbm_is_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)

    set(_openlbm_require_avx2_section OFF)
    if(SKBUILD OR OPENLBM_REQUIRE_AVX2_SECTION)
        set(_openlbm_require_avx2_section ON)
    endif()

    if(_openlbm_is_multi_config)
        set(_openlbm_probe_configs "${CMAKE_CONFIGURATION_TYPES}")
        list(REMOVE_DUPLICATES _openlbm_probe_configs)
        if(NOT _openlbm_probe_configs)
            set(_openlbm_probe_configs "Release")
        endif()

        set(_openlbm_avx2_supported_configs "")
        set(_openlbm_avx2_unsupported_configs "")
        set(_openlbm_avx2_failed_probe_details "")

        foreach(_openlbm_cfg IN LISTS _openlbm_probe_configs)
            _openlbm_probe_avx2_ldscript_for_config(
                _openlbm_cfg_has_ldscript
                _openlbm_cfg_probe_log
                "${_openlbm_cfg}"
            )
            if(_openlbm_cfg_has_ldscript)
                list(APPEND _openlbm_avx2_supported_configs "${_openlbm_cfg}")
            else()
                list(APPEND _openlbm_avx2_unsupported_configs "${_openlbm_cfg}")
                if(EXISTS "${_openlbm_cfg_probe_log}")
                    file(READ "${_openlbm_cfg_probe_log}" _openlbm_cfg_log_text)
                    string(APPEND _openlbm_avx2_failed_probe_details
                        "--- Configuration: ${_openlbm_cfg} ---\n${_openlbm_cfg_log_text}\n"
                    )
                endif()
            endif()
        endforeach()

        if(_openlbm_avx2_unsupported_configs AND _openlbm_require_avx2_section)
            string(JOIN ", " _openlbm_failed_cfg_list ${_openlbm_avx2_unsupported_configs})
            if(SKBUILD)
                set(_openlbm_avx2_require_reason "SKBUILD wheel builds require")
            else()
                set(_openlbm_avx2_require_reason "OPENLBM_REQUIRE_AVX2_SECTION=ON requires")
            endif()
            message(FATAL_ERROR
                "${_openlbm_avx2_require_reason} linker support for openlbm_avx2_section.ld "
                "(GNU 'INSERT AFTER .text' syntax) to emit the dedicated .text.openlbm.avx2 ELF "
                "section on portable Linux x86-64 builds, but probe failed for configuration(s): "
                "${_openlbm_failed_cfg_list}. Use GNU ld (ld.bfd) or LLD (ld.lld) "
                "(for standalone builds without wheel ISA section auditing, configure with "
                "-DSKBUILD=OFF -DOPENLBM_REQUIRE_AVX2_SECTION=OFF).\n"
                "Probe output:\n${_openlbm_avx2_failed_probe_details}"
            )
        endif()

        if(_openlbm_avx2_supported_configs)
            if(NOT _openlbm_avx2_unsupported_configs)
                target_link_options(openlbm PRIVATE "LINKER:-T,${_openlbm_avx2_ldscript}")
            else()
                foreach(_openlbm_cfg IN LISTS _openlbm_avx2_supported_configs)
                    target_link_options(openlbm PRIVATE
                        "$<$<CONFIG:${_openlbm_cfg}>:LINKER:-T,${_openlbm_avx2_ldscript}>"
                    )
                endforeach()
            endif()
            set_property(TARGET openlbm APPEND PROPERTY LINK_DEPENDS "${_openlbm_avx2_ldscript}")
        endif()

        if(_openlbm_avx2_unsupported_configs)
            string(JOIN ", " _openlbm_failed_cfg_list ${_openlbm_avx2_unsupported_configs})
            message(STATUS
                "Configured linker does not support openlbm_avx2_section.ld ('INSERT AFTER .text') "
                "for configuration(s): ${_openlbm_failed_cfg_list}; "
                "continuing standalone build without dedicated .text.openlbm.avx2 ELF section "
                "for those configuration(s). Use GNU ld or LLD if wheel ISA section auditing is required."
            )
        endif()
    else()
        _openlbm_probe_avx2_ldscript_for_config(
            _openlbm_has_avx2_ldscript
            _openlbm_avx2_probe_log
            "${CMAKE_BUILD_TYPE}"
        )

        if(_openlbm_has_avx2_ldscript)
            target_link_options(openlbm PRIVATE "LINKER:-T,${_openlbm_avx2_ldscript}")
            set_property(TARGET openlbm APPEND PROPERTY LINK_DEPENDS "${_openlbm_avx2_ldscript}")
        elseif(_openlbm_require_avx2_section)
            set(_openlbm_avx2_probe_details "")
            if(EXISTS "${_openlbm_avx2_probe_log}")
                file(READ "${_openlbm_avx2_probe_log}" _openlbm_avx2_probe_details)
            endif()
            if(SKBUILD)
                set(_openlbm_avx2_require_reason "SKBUILD wheel builds require")
            else()
                set(_openlbm_avx2_require_reason "OPENLBM_REQUIRE_AVX2_SECTION=ON requires")
            endif()
            message(FATAL_ERROR
                "${_openlbm_avx2_require_reason} linker support for openlbm_avx2_section.ld "
                "(GNU 'INSERT AFTER .text' syntax) to emit the dedicated .text.openlbm.avx2 ELF "
                "section on portable Linux x86-64 builds. Use GNU ld (ld.bfd) or LLD (ld.lld) "
                "(for standalone builds without wheel ISA section auditing, configure with "
                "-DSKBUILD=OFF -DOPENLBM_REQUIRE_AVX2_SECTION=OFF).\n"
                "Probe output:\n${_openlbm_avx2_probe_details}"
            )
        else()
            message(STATUS
                "Configured linker does not support openlbm_avx2_section.ld ('INSERT AFTER .text'); "
                "continuing standalone build without dedicated .text.openlbm.avx2 ELF section. "
                "Use GNU ld or LLD if wheel ISA section auditing is required."
            )
        endif()
    endif()
endif()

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
        FILES_MATCHING
        PATTERN "*.h"
        PATTERN "*.hpp"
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
    _openlbm_write_file_if_changed("${_openlbm_config_cmake}" "${_openlbm_config_content}")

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

        function(_openlbm_apply_test_warnings target_name lang)
            if(MSVC)
                target_compile_options(${target_name} PRIVATE /W4)
                if(OPENLBM_WERROR)
                    target_compile_options(${target_name} PRIVATE /WX)
                endif()
            elseif(CMAKE_${lang}_COMPILER_ID STREQUAL "GNU" OR CMAKE_${lang}_COMPILER_ID MATCHES "Clang")
                target_compile_options(${target_name} PRIVATE -Wall -Wextra)
                if(OPENLBM_WERROR)
                    target_compile_options(${target_name} PRIVATE -Werror)
                endif()
            endif()
        endfunction()

        function(_openlbm_add_cpp_test test_name source_file)
            if(NOT EXISTS "${source_file}")
                return()
            endif()
            cmake_parse_arguments(PARSE_ARGV 2 _arg "" "LINK_TARGET" "INCLUDE_DIRS")
            set(_link_target "${_arg_LINK_TARGET}")
            if("${_link_target}" STREQUAL "" AND _arg_UNPARSED_ARGUMENTS)
                list(GET _arg_UNPARSED_ARGUMENTS 0 _link_target)
            endif()
            add_executable(${test_name} "${source_file}")
            # Standalone tests also use std::thread. On older glibc, pthread_create
            # lives in libpthread even when the test links no OpenLBM library.
            target_link_libraries(${test_name} PRIVATE ${_link_target} Threads::Threads)
            if(_arg_INCLUDE_DIRS)
                target_include_directories(${test_name} PRIVATE ${_arg_INCLUDE_DIRS})
            endif()
            target_compile_features(${test_name} PRIVATE cxx_std_20)
            set_target_properties(${test_name} PROPERTIES
                CXX_STANDARD 20
                CXX_STANDARD_REQUIRED ON
                CXX_EXTENSIONS OFF
            )
            _openlbm_apply_test_warnings(${test_name} CXX)
            if(WIN32 AND "${_link_target}" STREQUAL "openlbm")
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
            _openlbm_apply_test_warnings(${test_name} C)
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
            target_link_libraries(cpp_imex_schur_test PRIVATE OpenMP::OpenMP_CXX)
        endif()
        _openlbm_add_cpp_test(
            cpp_lazy_resting_btd_test
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp_lazy_resting_btd_test.cpp"
            openlbm
        )
        if(TARGET cpp_lazy_resting_btd_test)
            target_link_libraries(cpp_lazy_resting_btd_test PRIVATE OpenMP::OpenMP_CXX)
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
            if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.22")
                set_tests_properties(cpp_spectral_batch_test PROPERTIES ENVIRONMENT_MODIFICATION "OPENLBM_SIMD=unset:")
            else()
                set_tests_properties(cpp_spectral_batch_test PROPERTIES ENVIRONMENT "OPENLBM_SIMD=")
            endif()
            add_test(NAME cpp_spectral_batch_test_avx2_fma_panels COMMAND cpp_spectral_batch_test)
            set_tests_properties(cpp_spectral_batch_test_avx2_fma_panels PROPERTIES ENVIRONMENT "OPENLBM_SIMD=avx2-fma-panels")
            add_test(NAME cpp_spectral_batch_test_avx2_fma_packed COMMAND cpp_spectral_batch_test)
            set_tests_properties(cpp_spectral_batch_test_avx2_fma_packed PROPERTIES ENVIRONMENT "OPENLBM_SIMD=avx2-fma-packed")
            add_test(NAME cpp_spectral_batch_test_avx2_fma_legacy COMMAND cpp_spectral_batch_test)
            set_tests_properties(cpp_spectral_batch_test_avx2_fma_legacy PROPERTIES ENVIRONMENT "OPENLBM_SIMD=avx2-fma-legacy")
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
        _openlbm_add_cpp_test(
            cpp_simd_dispatch_test
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp_simd_dispatch_test.cpp"
            openlbm
        )
        if(TARGET cpp_simd_dispatch_test)
            if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.22")
                set_tests_properties(cpp_simd_dispatch_test PROPERTIES ENVIRONMENT_MODIFICATION "OPENLBM_SIMD=unset:")
            else()
                set_tests_properties(cpp_simd_dispatch_test PROPERTIES ENVIRONMENT "OPENLBM_SIMD=")
            endif()
            add_test(NAME cpp_simd_dispatch_test_sse2 COMMAND cpp_simd_dispatch_test)
            set_tests_properties(cpp_simd_dispatch_test_sse2 PROPERTIES ENVIRONMENT "OPENLBM_SIMD=sse2")
            add_test(NAME cpp_simd_dispatch_test_avx2_fma_panels COMMAND cpp_simd_dispatch_test)
            set_tests_properties(cpp_simd_dispatch_test_avx2_fma_panels PROPERTIES ENVIRONMENT "OPENLBM_SIMD=avx2-fma-panels")
            add_test(NAME cpp_simd_dispatch_test_avx2_fma_packed COMMAND cpp_simd_dispatch_test)
            set_tests_properties(cpp_simd_dispatch_test_avx2_fma_packed PROPERTIES ENVIRONMENT "OPENLBM_SIMD=avx2-fma-packed")
            add_test(NAME cpp_simd_dispatch_test_avx2_fma_legacy COMMAND cpp_simd_dispatch_test)
            set_tests_properties(cpp_simd_dispatch_test_avx2_fma_legacy PROPERTIES ENVIRONMENT "OPENLBM_SIMD=avx2-fma-legacy")
        endif()
        _openlbm_add_cpp_test(
            cpp_packed_basic_state_test
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp_packed_basic_state_test.cpp"
            openlbm
        )
        if(TARGET cpp_packed_basic_state_test)
            if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.22")
                set_tests_properties(cpp_packed_basic_state_test PROPERTIES ENVIRONMENT_MODIFICATION "OPENLBM_SIMD=unset:")
            else()
                set_tests_properties(cpp_packed_basic_state_test PROPERTIES ENVIRONMENT "OPENLBM_SIMD=")
            endif()
            add_test(NAME cpp_packed_basic_state_test_sse2 COMMAND cpp_packed_basic_state_test)
            set_tests_properties(cpp_packed_basic_state_test_sse2 PROPERTIES ENVIRONMENT "OPENLBM_SIMD=sse2")
        endif()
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
                cpp_simd_dispatch_test_static
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp_simd_dispatch_test.cpp"
                openlbm_static
            )
            if(TARGET cpp_simd_dispatch_test_static)
                target_include_directories(cpp_simd_dispatch_test_static PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/cpp/src")
                # This test includes private inline dispatch wrappers. Compile
                # them with the same definitions as the linked static library.
                if(_openlbm_enable_avx2_dispatch)
                    target_compile_definitions(cpp_simd_dispatch_test_static PRIVATE OPENLBM_ENABLE_AVX2_DISPATCH=1)
                    # Use the same ISA boundary for the dense reference comparison.
                    get_source_file_property(_openlbm_schur_options
                        cpp/src/zonal_preconditioner_kernels_avx2.cpp COMPILE_OPTIONS)
                    target_sources(cpp_simd_dispatch_test_static PRIVATE tests/cpp_split_dense_avx2.cpp)
                    set_source_files_properties(tests/cpp_split_dense_avx2.cpp PROPERTIES
                        COMPILE_OPTIONS "${_openlbm_schur_options}")
                endif()
                if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.22")
                    set_tests_properties(cpp_simd_dispatch_test_static PROPERTIES ENVIRONMENT_MODIFICATION "OPENLBM_SIMD=unset:")
                else()
                    set_tests_properties(cpp_simd_dispatch_test_static PROPERTIES ENVIRONMENT "OPENLBM_SIMD=")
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
            c_apply_overlap_test
            openlbm
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/c_apply_overlap_test.c"
        )
        _openlbm_add_c_test(
            c_abi_size_neg_test
            openlbm
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/c_abi_size_neg_test.c"
        )
        _openlbm_add_c_test(
            c_api_ergonomics_test
            openlbm
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/c_api_ergonomics_test.c"
        )

        _openlbm_add_cpp_test(
            cpp_slab_basis_test
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp_slab_basis_test.cpp"
            INCLUDE_DIRS
                "${CMAKE_CURRENT_SOURCE_DIR}/cpp/include"
                "${CMAKE_CURRENT_SOURCE_DIR}/cpp/src"
        )
        _openlbm_add_cpp_test(
            cpp_harmonic_ritz_test
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp_harmonic_ritz_test.cpp"
            INCLUDE_DIRS
                "${CMAKE_CURRENT_SOURCE_DIR}/cpp/src"
        )
        _openlbm_add_cpp_test(
            cpp_split_dense_test
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp_split_dense_test.cpp"
            INCLUDE_DIRS
                "${CMAKE_CURRENT_SOURCE_DIR}/cpp/include"
                "${CMAKE_CURRENT_SOURCE_DIR}/cpp/src"
        )
        _openlbm_add_cpp_test(
            cpp_dense_scratch_pool_test
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp_dense_scratch_pool_test.cpp"
            INCLUDE_DIRS
                "${CMAKE_CURRENT_SOURCE_DIR}/cpp/include"
                "${CMAKE_CURRENT_SOURCE_DIR}/cpp/src"
        )
    endif()
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC" AND DEFINED ENV{GITHUB_ACTIONS} AND PROJECT_IS_TOP_LEVEL AND NOT SKBUILD)
    set(_coff_report "${CMAKE_CURRENT_BINARY_DIR}/report_coff.py")
    file(WRITE "${_coff_report}" [=[
from pathlib import Path
from struct import unpack_from

for p in Path("CMakeFiles/openlbm.dir").rglob("*_avx2.cpp.obj"):
    data = p.read_bytes()
    machine, nsec, _, off, count, opt, _ = unpack_from("<HHIIIHH", data)
    if machine != 0x8664:
        continue
    extra = {}
    for k in range(nsec):
        name, _, _, size, ptr, _, _, _, _, flags = unpack_from("<8sIIIIIIHHI", data, 20 + opt + 40*k)
        if size and flags & 0x20000000 and not name.startswith(b".lbmavx2"):
            extra[k+1] = [name.rstrip(b"\0").decode(), size, data[ptr:ptr+min(size,84)].hex()]
    i = 0
    while i < count:
        raw, value, section, typ, cls, aux = unpack_from("<8sIhHBB", data, off+18*i)
        if section in extra and (typ or cls == 2):
            if raw.startswith(b"\0\0\0\0"):
                start = off + 18*count + unpack_from("<I", raw, 4)[0]
                raw = data[start:data.index(b"\0", start)]
            extra[section].append(raw.rstrip(b"\0").decode("utf8", "replace")[:450])
        i += 1 + aux
    print(f"::warning::{p.name} extra sections {str(extra)[:1700]}")
]=])
    add_custom_command(TARGET openlbm POST_BUILD
        COMMAND python "${_coff_report}" VERBATIM)
endif()
