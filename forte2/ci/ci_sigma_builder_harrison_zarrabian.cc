#include "ci_sigma_builder.h"
#include "ci_hole_contractions.h"

namespace forte2 {

void CISigmaBuilder::H1_hz(std::span<double> basis, std::span<double> sigma, Spin spin,
                           std::span<double> h) const {
    contract_same_spin_sigma<1, double>(lists_, connections_, spin, basis, sigma, ket_transpose_,
                                        bra_transpose_, *orbital_rows_, h, workspace_);
}

void CISigmaBuilder::H2_hz_same_spin(std::span<double> basis, std::span<double> sigma,
                                     Spin spin) const {
    contract_same_spin_sigma<2, double>(lists_, connections_, spin, basis, sigma, ket_transpose_,
                                        bra_transpose_, *same_spin_pairs_, v_pr_qs_a, workspace_);
}

void CISigmaBuilder::H2_hz_opposite_spin(std::span<double> basis, std::span<double> sigma) const {
    const auto norb = lists_.norb();
    const auto& alpha = lists_.strings(Spin::Alpha, 1);
    const auto& beta = lists_.strings(Spin::Beta, 1);
    std::vector<LocalStringAddress> scratch(lists_.ngas_spaces());
    std::vector<size_t> row_offsets(norb * norb);
    std::vector<double> packed;
    for (auto& [classes, intermediate] : connections_.mixed_spin<1, 1>()) {
        const auto [ka, kb] = classes;
        const auto& rows = intermediate.orbital_rows(
            opposite_spin_pairs_, ka, kb, [norb](const auto& connection, auto& indices) {
                for (const auto& [p] : connection.alpha.orbitals())
                    for (const auto& [q] : connection.beta.orbitals())
                        indices.push_back(p * norb + q);
            });
        const auto* matrix = rows.matrix<double>(v_pr_qs, packed);
        const auto nrows = rows.size();
        const auto beta_size = beta.size(kb);
        const auto columns = checked_ci_product(alpha.size(ka), beta_size);
        const auto [D, E, max_columns] = workspace_.buffers(nrows, columns);
        for (size_t start = 0; start < columns;) {
            const size_t ncols = std::min(max_columns, columns - start);
            // Each orbital pair occurs in many string pairs. Map it directly to the
            // start of its row in D and E, including for a shorter final block.
            for (size_t row = 0; row < nrows; ++row)
                row_offsets[rows.canonical_index(row)] = row * ncols;

            // Each worker gathers a disjoint range of (Ka,Kb) columns of D.
            std::fill_n(D.begin(), nrows * ncols, 0.0);
            parallel_for_ci(
                ncols, ncols, scratch,
                [&](size_t begin, size_t end, std::span<LocalStringAddress> local_addresses) {
                    for (const auto& [det_block, a, b] : intermediate.connections) {
                        for_each_mixed_hole_substitution(
                            a, b, beta_size, start + begin, end - begin, local_addresses,
                            [&](size_t col, auto p, auto q, int sign, size_t i, size_t j) {
                                const auto offset = row_offsets[p[0] * norb + q[0]];
                                D[offset + begin + col] = sign * basis[det_block.index(i, j)];
                            });
                    }
                });

            // E([pr],[Ka Kb]) = sum_qs V([pr],[qs]) D([qs],[Ka Kb]).
            matrix_product('N', 'N', nrows, ncols, nrows, 1.0, matrix, nrows, D.data(), ncols, 0.0,
                           E.data(), ncols);

            // Different hole pairs can contribute to the same determinant. Assign each
            // output alpha string and all its beta strings to just one worker.
            for (const auto& [det_block, a, b] : intermediate.connections) {
                parallel_for_ci(
                    det_block.alpha_size, ncols, scratch,
                    [&](size_t begin, size_t end, std::span<LocalStringAddress> local_addresses) {
                        for_each_mixed_hole_substitution(
                            a, b, beta_size, start, ncols, local_addresses,
                            [&](size_t col, auto p, auto q, int sign, size_t i, size_t j) {
                                const auto offset = row_offsets[p[0] * norb + q[0]];
                                sigma[det_block.index(i, j)] += sign * E[offset + col];
                            },
                            begin, end);
                    });
            }
            start += ncols;
        }
    }
}

} // namespace forte2
