#ifndef OPENLBM_TIME_STEP_HPP
#define OPENLBM_TIME_STEP_HPP

namespace openlbm {
class LinearOperator;

namespace detail {
// Complete one RK4 stage for a scalar component. The packed and general
// integrators use the same update and the same left-to-right weighted sum.
template <int Stage>
static inline double rk4_update(double x, double tendency, double dt, double& sum) noexcept {
    static_assert(Stage >= 0 && Stage < 4);
    if constexpr (Stage == 3) {
        return x + (dt / 6.0) * (sum + tendency);
    } else {
        sum = Stage == 0 ? tendency : sum + 2.0 * tendency;
        return x + (Stage == 2 ? dt : 0.5 * dt) * tendency;
    }
}

struct RestIntegrator {
    // Return false without modifying x when general integration is required.
    // x is private to integrate_time_ex. initial_gw supplies one state of
    // scratch when starting from a nonzero initial condition.
    static bool run(const LinearOperator& op, double* x, const double* forcing, double* initial_gw,
                    double dt, int nsteps, bool rk4);
};
} // namespace detail
} // namespace openlbm

#endif // OPENLBM_TIME_STEP_HPP
