#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

#include "helpers/blas.h"
#include "helpers/indexing.hpp"
#include "helpers/np_vector_functions.h"
#include "helpers/timer.hpp"

#include "ci_sigma_builder.h"

namespace forte2 {

namespace {

size_t max_composite_hole_dimension(const StringAddress& alpha_address,
                                    const StringAddress& beta_address, std::string_view rdm_name) {
    size_t max_alpha = 0;
    for (int class_Ka = 0; class_Ka < alpha_address.nclasses(); ++class_Ka) {
        max_alpha = std::max(max_alpha, alpha_address.strpcls(class_Ka));
    }

    size_t max_beta = 0;
    for (int class_Kb = 0; class_Kb < beta_address.nclasses(); ++class_Kb) {
        max_beta = std::max(max_beta, beta_address.strpcls(class_Kb));
    }

    if ((max_alpha == 0) or (max_beta == 0))
        return 0;
    if (max_alpha > std::numeric_limits<size_t>::max() / max_beta) {
        throw std::overflow_error("The composite " + std::string(rdm_name) +
                                  " hole dimension is too large.");
    }
    return max_alpha * max_beta;
}

/// One-hole substitutions of one spin between a string class and a hole-string class.
/// The lists are fetched once per class pair and indexed by hole string.
struct OneHole {
    static const StringAddress& address(const CIStrings& lists, Spin spin) {
        return is_alpha(spin) ? *lists.alpha_address_1h() : *lists.beta_address_1h();
    }
    /// Number of distinct orbital indices.
    static size_t dim(size_t norb) { return norb; }
    static size_t index(const H1StringSubstitution& sub) { return sub.p; }

    OneHole(const CIStrings& lists, Spin spin, int class_K, int class_I)
        : per_hole(is_alpha(spin) ? lists.get_alpha_1h_list2(class_K, class_I)
                                  : lists.get_beta_1h_list2(class_K, class_I)) {}
    bool empty() const { return per_hole.empty(); }
    const auto& operator[](size_t K) const { return per_hole[K]; }

    const std::vector<std::vector<H1StringSubstitution>>& per_hole;
};

/// Two-hole substitutions of one spin between a string class and a hole-string class.
/// The lists are fetched per hole string.
struct TwoHole {
    static const StringAddress& address(const CIStrings& lists, Spin spin) {
        return is_alpha(spin) ? *lists.alpha_address_2h() : *lists.beta_address_2h();
    }
    /// Number of distinct orbital pairs p > q.
    static size_t dim(size_t norb) { return norb * (norb - 1) / 2; }
    static size_t index(const H2StringSubstitution& sub) {
        return pair_index_gt<size_t>(sub.p, sub.q);
    }

    TwoHole(const CIStrings& lists, Spin spin, int class_K, int class_I)
        : lists(lists), spin(spin), class_K(class_K), class_I(class_I) {}
    bool empty() const { return false; }
    const auto& operator[](size_t K) const {
        return is_alpha(spin) ? lists.get_alpha_2h_list(class_K, K, class_I)
                              : lists.get_beta_2h_list(class_K, K, class_I);
    }

    const CIStrings& lists;
    const Spin spin;
    const int class_K;
    const int class_I;
};

} // namespace

template <typename AlphaHoles, typename BetaHoles>
void CISigmaBuilder::contract_mixed_spin_rdm(np_vector C_left, np_vector C_right, double* rdm_data,
                                             const CIOrbitalIrrepBlocks& rows,
                                             std::string_view rdm_name) const {
    const auto& alpha_holes = AlphaHoles::address(lists_, Spin::Alpha);
    const auto& beta_holes = BetaHoles::address(lists_, Spin::Beta);
    const size_t max_composite_K = max_composite_hole_dimension(alpha_holes, beta_holes, rdm_name);
    if (max_composite_K == 0)
        return;

    std::vector<double> Kblock_left;
    std::vector<double> Kblock_right;
    const size_t Kblock_size =
        acquire_local_Kblock_buffers(Kblock_left, Kblock_right, rows.max_rows(), max_composite_K);
    const auto Cl = vector::as_span<double>(C_left);
    const auto Cr = vector::as_span<double>(C_right);
    const size_t beta_dim = BetaHoles::dim(lists_.norb());
    CIIrrepRDM rdm_blocks(rows, rdm_data);

    for (int class_Ka = 0; class_Ka < alpha_holes.nclasses(); ++class_Ka) {
        const size_t maxKa = alpha_holes.strpcls(class_Ka);
        if (maxKa == 0)
            continue;
        for (int class_Kb = 0; class_Kb < beta_holes.nclasses(); ++class_Kb) {
            const size_t maxKb = beta_holes.strpcls(class_Kb);
            const auto& block = rows.for_intermediate(class_Ka, class_Kb);
            const size_t nrows = block.size();
            if (maxKb == 0 || nrows == 0)
                continue;

            // Both K-blocks use the same flattened hole index K = Ka * maxKb + Kb.
            const size_t maxK = maxKa * maxKb;
            for (size_t Kblock_start = 0; Kblock_start < maxK;) {
                const size_t Kdim = std::min(Kblock_size, maxK - Kblock_start);
                std::fill_n(Kblock_left.begin(), nrows * Kdim, 0.0);
                std::fill_n(Kblock_right.begin(), nrows * Kdim, 0.0);

                for (const auto& [nI, class_Ia, class_Ib] : lists_.determinant_classes()) {
                    if (lists_.block_size(nI) == 0)
                        continue;
                    const AlphaHoles alpha(lists_, Spin::Alpha, class_Ka, class_Ia);
                    const BetaHoles beta(lists_, Spin::Beta, class_Kb, class_Ib);
                    if (alpha.empty() || beta.empty())
                        continue;

                    const size_t maxIb = lists_.beta_address()->strpcls(class_Ib);
                    const size_t offset = lists_.block_offset(nI);
                    for (size_t Kidx = 0; Kidx < Kdim; ++Kidx) {
                        const size_t K = Kblock_start + Kidx;
                        for (const auto& a : alpha[K / maxKb]) {
                            const size_t alpha_row = AlphaHoles::index(a) * beta_dim;
                            const size_t Ia_offset = offset + a.J * maxIb;
                            for (const auto& b : beta[K % maxKb]) {
                                const size_t row =
                                    rows.local_row(alpha_row + BetaHoles::index(b)) * Kdim + Kidx;
                                const double sign = a.sign * b.sign;
                                Kblock_left[row] = sign * Cl[Ia_offset + b.J];
                                Kblock_right[row] = sign * Cr[Ia_offset + b.J];
                            }
                        }
                    }
                }

                matrix_product('N', 'T', nrows, nrows, Kdim, 1.0, Kblock_left.data(), Kdim,
                               Kblock_right.data(), Kdim, 1.0, rdm_blocks.data(block), nrows);
                Kblock_start += Kdim;
            }
        }
    }
    rdm_blocks.unpack();
}

np_tensor4 CISigmaBuilder::compute_ab_2rdm(np_vector C_left, np_vector C_right) const {
    local_timer timer;
    const size_t norb = lists_.norb();
    auto rdm = make_zeros<nb::numpy, double, 4>({norb, norb, norb, norb});
    if (norb == 0 || lists_.na() == 0 || lists_.nb() == 0)
        return rdm;

    contract_mixed_spin_rdm<OneHole, OneHole>(C_left, C_right, rdm.data(), opposite_spin_pairs_,
                                              "2-RDM");
    rdm2_ab_timer_ += timer.elapsed_seconds();
    return rdm;
}

np_tensor4 CISigmaBuilder::compute_aab_3rdm(np_vector C_left, np_vector C_right) const {
    const size_t norb = lists_.norb();
    if (norb < 2)
        return make_zeros<nb::numpy, double, 4>({0, 0, 0, 0});

    const size_t npair = norb * (norb - 1) / 2;
    auto rdm = make_zeros<nb::numpy, double, 4>({npair, norb, npair, norb});
    if (lists_.na() < 2 || lists_.nb() == 0)
        return rdm;

    contract_mixed_spin_rdm<TwoHole, OneHole>(
        C_left, C_right, rdm.data(), CIOrbitalIrrepBlocks::aab_triplets(lists_), "AAB 3-RDM");
    return rdm;
}

np_tensor4 CISigmaBuilder::compute_abb_3rdm(np_vector C_left, np_vector C_right) const {
    const size_t norb = lists_.norb();
    if (norb < 2)
        return make_zeros<nb::numpy, double, 4>({0, 0, 0, 0});

    const size_t npair = norb * (norb - 1) / 2;
    auto rdm = make_zeros<nb::numpy, double, 4>({norb, npair, norb, npair});
    if (lists_.na() == 0 || lists_.nb() < 2)
        return rdm;

    contract_mixed_spin_rdm<OneHole, TwoHole>(
        C_left, C_right, rdm.data(), CIOrbitalIrrepBlocks::abb_triplets(lists_), "ABB 3-RDM");
    return rdm;
}

} // namespace forte2
