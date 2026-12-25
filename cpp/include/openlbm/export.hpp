#ifndef OPENLBM_EXPORT_HPP
#define OPENLBM_EXPORT_HPP

/*
 * Symbol visibility and Windows DLL import/export macro for OpenLBM.
 *
 * - Define OPENLBM_STATIC when building or linking against the static library
 *   (openlbm_static).
 * - OPENLBM_EXPORTS / OPENLBM_BUILD_DLL are defined automatically when building
 *   the shared library (openlbm).
 * - On Windows, C++ consumers linking against openlbm.dll must match the MSVC
 *   toolset and /MD runtime because public C++ APIs pass/return std::vector
 *   across the DLL boundary. Use openlbm_static or the C ABI (c_api.hpp) when
 *   ABI stability across runtimes is required.
 * - MSVC Python-wheel builds are private C-ABI-only DLLs with a static CRT.
 *   The standalone C++ shared/static libraries retain their full public API.
 */
#if defined(OPENLBM_WHEEL_C_ABI_ONLY)
#if !defined(_WIN32) || !defined(OPENLBM_EXPORTS) || defined(OPENLBM_STATIC)
#error OPENLBM_WHEEL_C_ABI_ONLY is private to the Windows wheel DLL build
#endif
#define OPENLBM_API
#define OPENLBM_C_API __declspec(dllexport)
#else
#ifndef OPENLBM_API
#if defined(OPENLBM_STATIC)
#define OPENLBM_API
#elif defined(_WIN32) || defined(__CYGWIN__)
#if defined(OPENLBM_EXPORTS) || defined(OPENLBM_BUILD_DLL)
#define OPENLBM_API __declspec(dllexport)
#else
#define OPENLBM_API __declspec(dllimport)
#endif
#elif defined(__GNUC__) || defined(__clang__)
#define OPENLBM_API __attribute__((visibility("default")))
#else
#define OPENLBM_API
#endif
#endif

#define OPENLBM_C_API OPENLBM_API
#endif /* OPENLBM_WHEEL_C_ABI_ONLY */

#endif /* OPENLBM_EXPORT_HPP */
