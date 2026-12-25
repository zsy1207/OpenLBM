#ifndef OPENLBM_DAMPING_FLOOR_HPP
#define OPENLBM_DAMPING_FLOOR_HPP

namespace openlbm::detail {

// Diagonal of a linear damping term, floored at 1e-7 s^-1 so that gauge modes and the
// preconditioner stay non-singular when a damping rate is zero.
inline double safe_neg_diag(double rate) noexcept {
    return (rate > 1e-12) ? -rate : -1e-7;
}

}  // namespace openlbm::detail

#endif  // OPENLBM_DAMPING_FLOOR_HPP
