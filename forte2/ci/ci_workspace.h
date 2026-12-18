#pragma once

#include <algorithm>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "ci/ci_strings.h"
#include "helpers/parallel.h"

namespace forte2 {

/// @brief Two equally sized buffers for CI contractions with real or complex coefficients.
/// @details Each column holds the orbital rows for one intermediate string or string pair.
/// Sigma builds use the buffers for D and E, and RDM builds for the bra and ket. The memory
/// limit applies to the pair. The workspace owns the storage until it is resized or released.
template <typename Scalar> class CIWorkspace {
  public:
    size_t memory_size() const { return memory_size_; }

    void set_memory(int mb) {
        if (mb < 0)
            throw std::invalid_argument("CI builder memory must be non-negative.");
        memory_size_ = static_cast<size_t>(mb) * 1024 * 1024;
        release();
    }

    /// Return views of the two buffers and the maximum number of columns per contraction.
    auto buffers(size_t nrows, size_t ncols) {
        if (nrows == 0 || ncols == 0)
            throw std::invalid_argument("Contraction matrix dimensions must be nonzero.");
        const size_t capacity = memory_size_ / (2 * sizeof(Scalar));
        if (capacity < nrows)
            throw std::runtime_error("The CI builder memory limit (" +
                                     std::to_string(memory_size_) +
                                     " bytes) is too small for one contraction column of " +
                                     std::to_string(nrows) + " elements per buffer.");

        // BLAS uses signed 32-bit dimensions.
        const size_t max_columns = std::min(
            {capacity / nrows, ncols, static_cast<size_t>(std::numeric_limits<int>::max())});
        const size_t size = nrows * max_columns;
        if (first_.size() < size || second_.size() < size) {
            // Release both buffers before growing either, including after a failed allocation.
            release();
            first_ = std::vector<Scalar>(size);
            second_ = std::vector<Scalar>(size);
        }
        return std::tuple{std::span(first_).first(size), std::span(second_).first(size),
                          max_columns};
    }

    /// Transfer the buffers to a mixed-spin RDM call. Its larger matrices should not stay
    /// allocated for subsequent sigma builds.
    auto take_buffers(size_t nrows, size_t ncols) {
        const auto max_columns = std::get<2>(buffers(nrows, ncols));
        return std::tuple{std::move(first_), std::move(second_), max_columns};
    }

  private:
    void release() {
        std::vector<Scalar>{}.swap(first_);
        std::vector<Scalar>{}.swap(second_);
    }

    size_t memory_size_ = 1024 * 1024 * 1024;
    std::vector<Scalar> first_, second_;
};

/// Keep small CI blocks serial to avoid starting threads for short loops.
inline constexpr size_t ci_parallel_threshold = 16384;

template <typename F> void parallel_for_ci(size_t count, size_t work_size, F&& function) {
    if (work_size < ci_parallel_threshold)
        function(0, count);
    else
        parallel_for_chunked(count, std::forward<F>(function));
}

/// Reuse the caller's GAS addresses for a serial loop or the first range of a parallel
/// loop. Each additional worker needs its own addresses when applying substitutions.
template <typename F>
void parallel_for_ci(size_t count, size_t work_size, std::span<LocalStringAddress> scratch,
                     F&& function) {
    parallel_for_ci(count, work_size, [&](size_t begin, size_t end) {
        if (begin == 0) {
            function(begin, end, scratch);
        } else {
            std::vector<LocalStringAddress> local_addresses(scratch.size());
            function(begin, end, std::span(local_addresses));
        }
    });
}

/// View a determinant block with the spectator index contiguous. Only the beta spin needs
/// a transpose. Each thread writes a disjoint set of beta rows.
template <typename Scalar>
std::span<Scalar> gather_block(std::span<Scalar> source, std::span<Scalar> scratch, Spin spin,
                               const DeterminantBlock& block) {
    const auto coefficients = source.subspan(block.offset, block.size());
    if (is_alpha(spin))
        return coefficients;
    parallel_for_ci(block.beta_size, block.size(), [&](size_t begin, size_t end) {
        for (size_t b = begin; b < end; ++b)
            for (size_t a = 0; a < block.alpha_size; ++a)
                scratch[b * block.alpha_size + a] = coefficients[a * block.beta_size + b];
    });
    return scratch.first(block.size());
}

/// Transpose the beta contribution back into the CI vector, one output alpha row at a time.
template <typename Scalar>
void scatter_beta_block(std::span<Scalar> source, std::span<Scalar> sigma,
                        const DeterminantBlock& block) {
    parallel_for_ci(block.alpha_size, block.size(), [&](size_t begin, size_t end) {
        for (size_t a = begin; a < end; ++a)
            for (size_t b = 0; b < block.beta_size; ++b)
                sigma[block.index(a, b)] += source[b * block.alpha_size + a];
    });
}

} // namespace forte2
