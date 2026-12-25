#pragma once

#include <algorithm>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace openlbm::detail {

constexpr int kMaxOmpThreadsCap = 256;

inline int omp_thread_cap() noexcept {
#ifdef _OPENMP
    const int hw_procs = std::max(1, omp_get_num_procs());
    return std::min(kMaxOmpThreadsCap, hw_procs * 2);
#else
    return 1;
#endif
}

inline int omp_capped_team_size(int requested_threads = 0) noexcept {
#ifdef _OPENMP
    const int base = (requested_threads > 0) ? requested_threads : omp_get_max_threads();
    return std::clamp(base, 1, omp_thread_cap());
#else
    (void)requested_threads;
    return 1;
#endif
}

} // namespace openlbm::detail
