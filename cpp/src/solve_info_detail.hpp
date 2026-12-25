#pragma once

#include "openlbm/c_api.hpp"

namespace openlbm::detail {

inline void copy_solve_info_v1(const OpenLBMSolveInfoEx& src, OpenLBMSolveInfo* dst) noexcept {
    if (!dst) return;
    dst->converged = src.converged;
    dst->iterations = src.iterations;
    dst->matvecs = src.matvecs;
    dst->rel_residual = src.rel_residual;
    dst->abs_residual = src.abs_residual;
    dst->elapsed_sec = src.elapsed_sec;
}

} // namespace openlbm::detail
