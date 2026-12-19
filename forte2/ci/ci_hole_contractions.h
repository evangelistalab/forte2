#pragma once

#include <algorithm>
#include <limits>
#include <vector>

#include "ci/ci_connections.h"
#include "ci/ci_workspace.h"
#include "helpers/blas.h"
#include "helpers/indexing.hpp"

namespace forte2 {

template <size_t NHoles> size_t hole_orbital_index(const std::array<uint8_t, NHoles>& orbitals) {
    if constexpr (NHoles == 1)
        return orbitals[0];
    else if constexpr (NHoles == 2)
        return pair_index_gt(orbitals[0], orbitals[1]);
    else {
        static_assert(NHoles == 3);
        return triplet_index_gt(orbitals[0], orbitals[1], orbitals[2]);
    }
}

template <typename Scalar>
void add_spectator_slice(size_t size, int sign, const Scalar* source, Scalar* target) {
    if (size == 1)
        *target += static_cast<double>(sign) * *source;
    else
        add(size, Scalar(sign), source, 1, target, 1);
}

/// Visit a tile of the product of two hole classes. Expand each alpha or beta list at most
/// once in the tile, then combine the substitutions within that determinant block.
template <size_t NAlphaHoles, size_t NBetaHoles, typename Visit>
void for_each_mixed_hole_substitution(const HoleSubstitutions<NAlphaHoles>& alpha,
                                      const HoleSubstitutions<NBetaHoles>& beta, size_t beta_size,
                                      size_t start, size_t size,
                                      std::span<LocalStringAddress> local_addresses, Visit&& visit,
                                      size_t alpha_begin = 0,
                                      size_t alpha_end = std::numeric_limits<size_t>::max()) {
    /// @brief The orbitals, sign, and target rank of a beta substitution in this chunk.
    struct BetaEntry {
        typename HoleSubstitutions<NBetaHoles>::Orbitals orbitals;
        int sign;
        size_t rank;
    };
    std::vector<BetaEntry> entries;
    const size_t period = std::min(size, beta_size);
    std::vector<size_t> offsets;
    offsets.reserve(period + 1);
    offsets.push_back(0);
    size_t beta_rank = start % beta_size;
    for (size_t b = 0; b < period; ++b) {
        beta.for_each_hole_substitution(beta_rank, local_addresses,
                                        [&](auto orbitals, int sign, size_t rank) {
                                            entries.push_back({orbitals, sign, rank});
                                        });
        offsets.push_back(entries.size());
        if (++beta_rank == beta_size)
            beta_rank = 0;
    }

    for (size_t col = 0; col < size;) {
        const size_t a_rank = (start + col) / beta_size;
        const size_t row_size = std::min(beta_size - (start + col) % beta_size, size - col);
        alpha.for_each_hole_substitution(
            a_rank, local_addresses, [&](auto orbitals, int sign, size_t rank) {
                // On scatter each worker owns a range of filled alpha strings.
                if (rank < alpha_begin || rank >= alpha_end)
                    return;
                for (size_t c = col; c < col + row_size; ++c) {
                    const size_t b = c % beta_size;
                    for (size_t j = offsets[b]; j < offsets[b + 1]; ++j) {
                        const auto& entry = entries[j];
                        visit(c, orbitals, entry.orbitals, sign * entry.sign, rank, entry.rank);
                    }
                }
            });
        col += row_size;
    }
}

/// Visit the part of each spectator row contained in the current column range.
/// A column is k * nspectators + l. Either end of the range may cut through a row.
template <size_t NHoles, typename Visit>
void for_each_hole_slice(const HoleSubstitutions<NHoles>& substitutions, size_t nspectators,
                         size_t start, size_t ncols, std::span<LocalStringAddress> local_addresses,
                         Visit&& visit) {
    const auto end = start + ncols;
    for (size_t first = start; first < end;) {
        const auto l = first % nspectators;
        const auto length = std::min(nspectators - l, end - first);
        substitutions.for_each_hole_substitution(
            first / nspectators, local_addresses, [&](const auto& tuple, int sign, size_t i) {
                visit(hole_orbital_index(tuple), sign, i, l, first - start, length);
            });
        first += length;
    }
}

/// Apply an HZ one- or two-hole contraction for either real orbitals or complex spinors.
/// K labels a hole string, L the spectator string, and p and q are orbitals or ordered pairs.
template <size_t NHoles, typename Scalar>
void contract_same_spin_sigma(const CIStrings& lists, CIConnections& connections, Spin spin,
                              std::span<Scalar> basis, std::span<Scalar> sigma,
                              std::span<Scalar> ket_transpose, std::span<Scalar> bra_transpose,
                              const CIOrbitalIrrepBlocks& orbitals,
                              std::span<const Scalar> integrals, CIWorkspace<Scalar>& workspace) {
    const auto& holes = lists.strings(spin, NHoles);
    std::vector<LocalStringAddress> scratch(lists.ngas_spaces());
    std::vector<Scalar> packed;
    for (auto& [classes, intermediate] : connections.same_spin<NHoles>(spin)) {
        const auto [hole_class, spectator] = classes;
        const auto& rows = intermediate.orbital_rows(
            orbitals, hole_class, spectator, [](const auto& connection, auto& indices) {
                for (const auto& tuple : connection.substitutions.orbitals())
                    indices.push_back(hole_orbital_index(tuple));
            });
        const auto* matrix = rows.template matrix<Scalar>(integrals, packed);
        const auto nrows = rows.size();
        const auto nspectators = intermediate.connections.front().det_block.spectator_size(spin);
        const auto columns = checked_ci_product(holes.size(hole_class), nspectators);
        const auto [D, E, max_columns] = workspace.buffers(nrows, columns);

        for (size_t start = 0; start < columns;) {
            const size_t ncols = std::min(max_columns, columns - start);
            // D(q,[K L]) = sum_I <K|a_q|I> C(I,L). Workers own disjoint columns of D.
            std::fill_n(D.begin(), nrows * ncols, Scalar{});
            for (const auto& [det_block, substitutions] : intermediate.connections) {
                const auto coefficients = gather_block(basis, ket_transpose, spin, det_block);
                parallel_for_ci(
                    ncols, ncols, scratch,
                    [&](size_t begin, size_t end, std::span<LocalStringAddress> local_addresses) {
                        for_each_hole_slice(
                            substitutions, nspectators, start + begin, end - begin, local_addresses,
                            [&](size_t q, int sign, size_t i, size_t l, size_t col, size_t length) {
                                add_spectator_slice(length, sign,
                                                    coefficients.data() + i * nspectators + l,
                                                    D.data() + rows.row(q) * ncols + begin + col);
                            });
                    });
            }

            // E(p,[K L]) = sum_q H(p,q) D(q,[K L]).
            matrix_product('N', 'N', nrows, ncols, nrows, Scalar(1), matrix, nrows, D.data(), ncols,
                           Scalar(0), E.data(), ncols);

            // sigma(I,L) += sum_pK <I|a†_p|K> E(p,[K L]). Different K can update the same I,
            // so partition by the filled string I on scatter.
            for (const auto& [det_block, substitutions] : intermediate.connections) {
                auto coefficients = sigma.subspan(det_block.offset, det_block.size());
                if (is_beta(spin)) {
                    coefficients = bra_transpose.first(det_block.size());
                    std::ranges::fill(coefficients, Scalar{});
                }
                const auto nstrings = lists.strings(spin).size(det_block.string_class(spin));
                parallel_for_ci(
                    nstrings, std::min(ncols, nstrings), scratch,
                    [&](size_t begin, size_t end, std::span<LocalStringAddress> local_addresses) {
                        for_each_hole_slice(
                            substitutions, nspectators, start, ncols, local_addresses,
                            [&](size_t p, int sign, size_t i, size_t l, size_t col, size_t length) {
                                if (i >= begin && i < end)
                                    add_spectator_slice(length, sign,
                                                        E.data() + rows.row(p) * ncols + col,
                                                        coefficients.data() + i * nspectators + l);
                            });
                    });
                if (is_beta(spin))
                    scatter_beta_block(coefficients, sigma, det_block);
            }
            start += ncols;
        }
    }
}

/// Accumulate the same-spin real density over holes and the unchanged opposite spin.
template <size_t NHoles>
void accumulate_same_spin_rdm(const CIStrings& lists, CIConnections& connections, Spin spin,
                              std::span<double> left, std::span<double> right,
                              std::span<double> left_scratch, std::span<double> right_scratch,
                              double* rdm, size_t dimension) {
    /// @brief The orbitals, sign, and ket string rank for a substitution from this hole string.
    struct Substitution {
        typename HoleSubstitutions<NHoles>::Orbitals orbitals;
        int sign;
        size_t rank;
    };
    std::vector<LocalStringAddress> bra_addresses(lists.ngas_spaces()),
        ket_addresses(lists.ngas_spaces());
    std::vector<Substitution> ket_substitutions;
    const auto& holes = lists.strings(spin, NHoles);
    for (const auto& [classes, intermediate] : connections.same_spin<NHoles>(spin)) {
        const size_t nhole_strings = holes.size(classes.first);
        for (const auto& bra : intermediate.connections) {
            const auto nspectators = bra.det_block.spectator_size(spin);
            const auto cl = gather_block(left, left_scratch, spin, bra.det_block);
            for (const auto& ket : intermediate.connections) {
                const auto cr = gather_block(right, right_scratch, spin, ket.det_block);
                for (size_t k = 0; k < nhole_strings; ++k) {
                    ket_substitutions.clear();
                    ket.substitutions.for_each_hole_substitution(
                        k, ket_addresses, [&](const auto& tuple, int sign, size_t j) {
                            ket_substitutions.push_back({tuple, sign, j});
                        });
                    bra.substitutions.for_each_hole_substitution(
                        k, bra_addresses, [&](const auto& tuple, int sign, size_t i) {
                            const auto row = hole_orbital_index(tuple) * dimension;
                            for (const auto& [indices, ket_sign, j] : ket_substitutions) {
                                const auto col = hole_orbital_index(indices);
                                rdm[row + col] += sign * ket_sign *
                                                  dot(nspectators, cl.data() + i * nspectators, 1,
                                                      cr.data() + j * nspectators, 1);
                            }
                        });
                }
            }
        }
    }
}

} // namespace forte2
