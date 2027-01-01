#ifndef OPENLBM_LATITUDE_BATCH_HPP
#define OPENLBM_LATITUDE_BATCH_HPP

#include "openlbm/grid.hpp"
#include <cstddef>

namespace openlbm::detail {
// Keep complete latitude batches in FFT order across both transforms and
// the intervening column physics. North latitudes run in the reverse order.
inline constexpr int kLatitudeBatch = 4;

// Public transforms always use latitude-major rows. Use the internal layout
// only when both hemispheres consist entirely of full FFT batches.
inline bool interleave_grid(const Grid& grid) noexcept {
    return grid.nlat % (2 * kLatitudeBatch) == 0;
}

// Convert [batch][longitude][lane] to a public [latitude][longitude] index.
inline std::size_t grid_index(const Grid& grid, std::size_t i) noexcept {
    const auto N = static_cast<std::size_t>(grid.nlon);
    const auto base = i / (kLatitudeBatch * N) * kLatitudeBatch;
    const auto lane = i % kLatitudeBatch;
    const auto row =
        base + (base < static_cast<std::size_t>(grid.nlat / 2) ? lane : kLatitudeBatch - 1 - lane);
    return row * N + (i / kLatitudeBatch) % N;
}

} // namespace openlbm::detail

#endif // OPENLBM_LATITUDE_BATCH_HPP
