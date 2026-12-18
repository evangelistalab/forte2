#include "ci_sigma_builder.h"
#include "helpers/blas.h"
#include "helpers/indexing.hpp"

namespace forte2 {
namespace {

/// Visit the spectator slices connected to D([pq], Ka * beta_size + Kb).
/// Partition both the gather and scatter by spectator string. Each worker owns disjoint
/// coefficients of D and sigma, even when several excitations reach the same active string.
template <typename Visit>
void for_each_excitation_slice(const ExcitationConnection& connection, size_t beta_size,
                               size_t start, size_t ncols, std::span<LocalStringAddress> scratch,
                               Visit&& visit) {
    const auto& [det_block, spin, substitutions] = connection;
    const size_t first_alpha = start / beta_size;
    const size_t end_alpha = (start + ncols - 1) / beta_size + 1;
    if (is_alpha(spin)) {
        // Beta spectators are contiguous in both the intermediate and the CI vector.
        parallel_for_ci(
            beta_size, ncols, scratch,
            [&](size_t begin, size_t end, std::span<LocalStringAddress> local_addresses) {
                for (size_t ka = first_alpha; ka < end_alpha; ++ka) {
                    const auto offset = ka * beta_size;
                    const auto first = std::max(start, offset + begin);
                    const auto last = std::min(start + ncols, offset + end);
                    if (first >= last)
                        continue;
                    substitutions.for_each_excitation(
                        ka, local_addresses, [&](auto p, auto q, int sign, size_t rank) {
                            visit(pair_index_geq(p, q), sign * (p == q ? 2 : 1), first - start,
                                  det_block.index(rank, first - offset), last - first, 1, 1);
                        });
                }
            });
    } else {
        // Alpha spectators have different strides in the intermediate and the CI vector.
        parallel_for_ci(
            end_alpha - first_alpha, ncols, scratch,
            [&](size_t begin, size_t end, std::span<LocalStringAddress> local_addresses) {
                const auto first = std::max(start, (first_alpha + begin) * beta_size);
                const auto last = std::min(start + ncols, (first_alpha + end) * beta_size);
                for (size_t col = first; col < std::min(first + beta_size, last); ++col) {
                    const auto length = 1 + (last - col - 1) / beta_size;
                    substitutions.for_each_excitation(
                        col % beta_size, local_addresses,
                        [&](auto p, auto q, int sign, size_t rank) {
                            visit(pair_index_geq(p, q), sign * (p == q ? 2 : 1), col - start,
                                  det_block.index(col / beta_size, rank), length,
                                  length == 1 ? 1 : beta_size,
                                  length == 1 ? 1 : det_block.beta_size);
                        });
                }
            });
    }
}

} // namespace

void CISigmaBuilder::H1_kh(std::span<double> basis, std::span<double> sigma, Spin spin) const {
    const auto norb = lists_.norb();
    const auto& strings = lists_.strings(spin);
    std::vector<LocalStringAddress> local_addresses(lists_.ngas_spaces());
    // sigma(J,L) += sum_pq <J|a†_p a_q|I> h(p,q) C(I,L).
    for (const auto& [ket, destinations] : connections_.one_electron(spin).blocks()) {
        const auto nspectators = ket.spectator_size(spin);
        const auto right = gather_block(basis, std::span(ket_transpose_), spin, ket);
        for (const auto& [bra, substitutions] : destinations) {
            auto left = sigma.subspan(bra.offset, bra.size());
            if (is_beta(spin)) {
                left = std::span(bra_transpose_).first(bra.size());
                std::ranges::fill(left, 0.0);
            }
            for (size_t i = 0; i < strings.size(ket.string_class(spin)); ++i) {
                substitutions.for_each_excitation(
                    i, local_addresses, [&](auto p, auto q, int sign, size_t j) {
                        add(nspectators, sign * h_kh[p * norb + q], right.data() + i * nspectators,
                            1, left.data() + j * nspectators, 1);
                    });
            }
            if (is_beta(spin))
                scatter_beta_block(left, sigma, bra);
        }
    }
}

void CISigmaBuilder::H2_kh(std::span<double> basis, std::span<double> sigma) const {
    const auto& alpha = lists_.excited_strings(Spin::Alpha);
    const auto& beta = lists_.excited_strings(Spin::Beta);
    std::vector<LocalStringAddress> scratch(lists_.ngas_spaces());
    std::vector<double> packed;
    for (auto& [classes, intermediate] : connections_.excitations()) {
        const auto [ka, kb] = classes;
        const auto& rows = intermediate.orbital_rows(
            *excitation_pairs_, ka, kb, [](const auto& connection, auto& indices) {
                connection.substitutions.for_each_orbital_pair(
                    [&](auto p, auto q) { indices.push_back(pair_index_geq(p, q)); });
            });
        const auto* matrix = rows.matrix<double>(v_ijkl_kh, packed);
        const auto nrows = rows.size();
        const auto beta_size = beta.size(kb);
        const auto columns = checked_ci_product(alpha.size(ka), beta_size);
        const auto [D, E, max_columns] = workspace_.buffers(nrows, columns);
        for (size_t start = 0; start < columns;) {
            const size_t ncols = std::min(max_columns, columns - start);
            // D([pq],K) = sum_I <K|E_pq|I> C(I), with the two orders of p and q combined.
            std::fill_n(D.begin(), nrows * ncols, 0.0);
            for (const auto& connection : intermediate.connections) {
                for_each_excitation_slice(
                    connection, beta_size, start, ncols, scratch,
                    [&](size_t pair, int sign, size_t column, size_t coefficient, size_t length,
                        size_t column_stride, size_t coefficient_stride) {
                        const auto row = rows.row(pair);
                        add(length, sign, basis.data() + coefficient, coefficient_stride,
                            D.data() + row * ncols + column, column_stride);
                    });
            }

            // E([pq],K) = 1/2 sum_rs V([pq],[rs]) D([rs],K).
            matrix_product('N', 'N', nrows, ncols, nrows, 0.5, matrix, nrows, D.data(), ncols, 0.0,
                           E.data(), ncols);

            // Apply the adjoint substitutions to scatter E into sigma.
            for (const auto& connection : intermediate.connections) {
                for_each_excitation_slice(
                    connection, beta_size, start, ncols, scratch,
                    [&](size_t pair, int sign, size_t column, size_t coefficient, size_t length,
                        size_t column_stride, size_t coefficient_stride) {
                        const auto row = rows.row(pair);
                        add(length, sign, E.data() + row * ncols + column, column_stride,
                            sigma.data() + coefficient, coefficient_stride);
                    });
            }
            start += ncols;
        }
    }
}

} // namespace forte2
