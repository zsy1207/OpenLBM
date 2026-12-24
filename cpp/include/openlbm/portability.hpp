#ifndef OPENLBM_PORTABILITY_HPP
#define OPENLBM_PORTABILITY_HPP

#ifndef OPENLBM_RESTRICT
#if defined(_MSC_VER)
#define OPENLBM_RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
#define OPENLBM_RESTRICT __restrict__
#else
#define OPENLBM_RESTRICT
#endif
#endif

#endif  // OPENLBM_PORTABILITY_HPP
