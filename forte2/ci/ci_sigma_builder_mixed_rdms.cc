#include "ci_sigma_builder.h"
#include "ci_hole_contractions.h"
#include "helpers/np_vector_functions.h"

namespace forte2 {

template <size_t NAlphaHoles, size_t NBetaHoles>
void CISigmaBuilder::contract_mixed_spin_rdm(np_vector C_left, np_vector C_right, double* rdm_data,
                                             const CIOrbitalIrrepBlocks& orbitals) const {
    const auto& groups = connections_.mixed_spin<NAlphaHoles, NBetaHoles>();
    if (groups.empty())
        return;

    const auto norb = lists_.norb();
    const auto& alpha = lists_.strings(Spin::Alpha, NAlphaHoles);
    const auto& beta = lists_.strings(Spin::Beta, NBetaHoles);
    const auto orbital_index = [norb](auto a, auto b) {
        if constexpr (NBetaHoles == 2)
            return a[0] * (norb * (norb - 1) / 2) + hole_orbital_index(b);
        else
            return hole_orbital_index(a) * norb + b[0];
    };

    size_t max_rows = 0, max_pairs = 0;
    for (const auto& [classes, intermediate] : groups) {
        const auto [ka, kb] = classes;
        max_rows = std::max(max_rows, orbitals.for_intermediate(ka, kb).size());
        max_pairs = std::max(max_pairs, checked_ci_product(alpha.size(ka), beta.size(kb)));
    }
    auto [L, R, max_columns] = workspace_.take_buffers(max_rows, max_pairs);
    const auto left = vector::as_span<double>(C_left);
    const auto right = vector::as_span<double>(C_right);
    CIIrrepRDM rdm_blocks(orbitals, rdm_data);
    std::vector<LocalStringAddress> local_addresses(lists_.ngas_spaces());

    for (const auto& [classes, intermediate] : groups) {
        const auto [ka, kb] = classes;
        const auto& irrep_block = orbitals.for_intermediate(ka, kb);
        const auto nrows = irrep_block.size();
        const auto beta_size = beta.size(kb);
        const auto columns = alpha.size(ka) * beta_size;
        for (size_t start = 0; start < columns;) {
            const size_t ncols = std::min(max_columns, columns - start);
            std::fill_n(L.begin(), nrows * ncols, 0.0);
            std::fill_n(R.begin(), nrows * ncols, 0.0);
            for (const auto& [det_block, a, b] : intermediate.connections) {
                for_each_mixed_hole_substitution(
                    a, b, beta_size, start, ncols, local_addresses,
                    [&](size_t col, auto p, auto q, int sign, size_t i, size_t j) {
                        const auto row = orbitals.local_row(orbital_index(p, q));
                        const auto index = det_block.index(i, j);
                        L[row * ncols + col] = sign * left[index];
                        R[row * ncols + col] = sign * right[index];
                    });
            }
            matrix_product('N', 'T', nrows, nrows, ncols, 1.0, L.data(), ncols, R.data(), ncols,
                           1.0, rdm_blocks.data(irrep_block), nrows);
            start += ncols;
        }
    }
    rdm_blocks.unpack();
}

np_tensor4 CISigmaBuilder::compute_ab_2rdm(np_vector C_left, np_vector C_right) const {
    const size_t norb = lists_.norb();
    auto rdm = make_zeros<nb::numpy, double, 4>({norb, norb, norb, norb});
    contract_mixed_spin_rdm<1, 1>(C_left, C_right, rdm.data(), opposite_spin_pairs_);
    return rdm;
}

np_tensor4 CISigmaBuilder::compute_aab_3rdm(np_vector C_left, np_vector C_right) const {
    const size_t norb = lists_.norb();
    if (norb < 2)
        return make_zeros<nb::numpy, double, 4>({0, 0, 0, 0});

    const size_t npair = norb * (norb - 1) / 2;
    auto rdm = make_zeros<nb::numpy, double, 4>({npair, norb, npair, norb});
    if (lists_.na() >= 2 && lists_.nb() > 0) {
        const auto triplets = CIOrbitalIrrepBlocks::aab_triplets(lists_);
        contract_mixed_spin_rdm<2, 1>(C_left, C_right, rdm.data(), triplets);
    }
    return rdm;
}

np_tensor4 CISigmaBuilder::compute_abb_3rdm(np_vector C_left, np_vector C_right) const {
    const size_t norb = lists_.norb();
    if (norb < 2)
        return make_zeros<nb::numpy, double, 4>({0, 0, 0, 0});

    const size_t npair = norb * (norb - 1) / 2;
    auto rdm = make_zeros<nb::numpy, double, 4>({norb, npair, norb, npair});
    if (lists_.na() > 0 && lists_.nb() >= 2) {
        const auto triplets = CIOrbitalIrrepBlocks::abb_triplets(lists_);
        contract_mixed_spin_rdm<1, 2>(C_left, C_right, rdm.data(), triplets);
    }
    return rdm;
}

} // namespace forte2
