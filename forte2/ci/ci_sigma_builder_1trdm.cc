#include "helpers/np_matrix_functions.h"
#include "helpers/np_vector_functions.h"

#include "ci_sigma_builder.h"
#include "ci_one_rdm.h"
#include "helpers/blas.h"

namespace forte2 {

namespace {
/// For different GAS partitions the same spectator can have different class and
/// rank labels. Match by bit string and group the resulting ranks by bra class.
void accumulate_repartitioned_1rdm(const CIStrings& bra_space, const CIStrings& ket_space,
                                   Spin spin, std::span<double> left, std::span<double> right,
                                   std::span<double> bra_scratch, std::span<double> ket_scratch,
                                   np_matrix& rdm) {
    auto density = rdm.view();
    const auto spectator_spin = is_alpha(spin) ? Spin::Beta : Spin::Alpha;
    const auto& ket_strings = ket_space.strings(spin);
    const auto& bra_strings = bra_space.strings(spin);
    const auto& ket_spectators = ket_space.strings(spectator_spin);
    const auto& bra_spectators = bra_space.strings(spectator_spin);
    std::vector<LocalStringAddress> ket_addresses(ket_space.ngas_spaces());
    std::vector<LocalStringAddress> bra_addresses(bra_space.ngas_spaces());
    occupation_t bra_occupation(bra_space.ngas_spaces());

    for (const auto& ket : ket_space.blocks()) {
        const auto cr = gather_block(right, ket_scratch, spin, ket);
        const auto ket_spectator_size = ket.spectator_size(spin);
        const int ket_class = ket.string_class(spin);
        const int ket_spectator = ket.spectator_class(spin);
        std::map<int, std::vector<std::pair<size_t, size_t>>> spectator_map;
        for (size_t i = 0; i < ket_spectator_size; ++i) {
            const auto string = ket_spectators.string_at(ket_spectator, i, ket_addresses);
            const auto j = bra_spectators.find(string, bra_addresses, bra_occupation);
            if (j)
                spectator_map[j->string_class].emplace_back(i, j->rank);
        }
        for (const auto& bra : bra_space.blocks()) {
            const auto it = spectator_map.find(bra.spectator_class(spin));
            if (it == spectator_map.end())
                continue;
            const int bra_class = bra.string_class(spin);
            const auto bra_spectator_size = bra.spectator_size(spin);
            const auto cl = gather_block(left, bra_scratch, spin, bra);
            for (size_t i = 0; i < ket_strings.size(ket_class); ++i) {
                const auto string = ket_strings.string_at(ket_class, i, ket_addresses);
                string.for_each_set_bit([&](size_t q) {
                    auto hole = string;
                    const auto annihilation = hole.destroy_unchecked(q);
                    for (size_t p = 0; p < bra_space.norb(); ++p) {
                        if (hole.get_bit(p))
                            continue;
                        auto result = hole;
                        const auto sign = annihilation * result.create_unchecked(p);
                        const auto j = bra_strings.find(result, bra_addresses, bra_occupation);
                        if (!j || j->string_class != bra_class)
                            continue;
                        for (const auto& [ket_rank, bra_rank] : it->second)
                            density(p, q) += sign * cl[j->rank * bra_spectator_size + bra_rank] *
                                             cr[i * ket_spectator_size + ket_rank];
                    }
                });
            }
        }
    }
}
} // namespace

np_matrix CISigmaBuilder::compute_s_1trdm(const CISigmaBuilder& sigmabuilder_right,
                                          np_vector C_left, np_vector C_right, Spin spin) const {
    const auto& bra = lists_;
    const auto& ket = sigmabuilder_right.lists_;
    if (bra.norb() != ket.norb())
        throw std::runtime_error("FCI transition RDMs: The number of MOs must be the same in "
                                 "the two wave functions.");
    if (bra.na() != ket.na() || bra.nb() != ket.nb())
        throw std::runtime_error("FCI transition RDMs: The number of alpha and beta electrons "
                                 "must be the same in the two wave functions.");
    if (&bra == &ket)
        return compute_s_1rdm(C_left, C_right, spin);

    auto rdm = make_zeros<nb::numpy, double, 2>({bra.norb(), bra.norb()});
    if ((is_alpha(spin) ? bra.na() : bra.nb()) == 0)
        return rdm;

    const auto left = vector::as_span<double>(C_left);
    const auto right = vector::as_span<double>(C_right);
    const bool same_gas_layout = bra.orbital_irreps() == ket.orbital_irreps() &&
                                 bra.nirrep() == ket.nirrep() && bra.gas_size() == ket.gas_size();
    if (same_gas_layout) {
        const OneElectronConnections connections(bra, ket, spin);
        accumulate_one_rdm<double>(ket, connections, spin, left, right, bra_transpose_,
                                   sigmabuilder_right.ket_transpose_, rdm.view());
    } else {
        accumulate_repartitioned_1rdm(bra, ket, spin, left, right, bra_transpose_,
                                      sigmabuilder_right.ket_transpose_, rdm);
    }
    return rdm;
}

np_matrix CISigmaBuilder::compute_a_1trdm(const CISigmaBuilder& sigmabuilder_right,
                                          np_vector C_left, np_vector C_right) const {
    return compute_s_1trdm(sigmabuilder_right, C_left, C_right, Spin::Alpha);
}

np_matrix CISigmaBuilder::compute_b_1trdm(const CISigmaBuilder& sigmabuilder_right,
                                          np_vector C_left, np_vector C_right) const {
    return compute_s_1trdm(sigmabuilder_right, C_left, C_right, Spin::Beta);
}

np_matrix CISigmaBuilder::compute_sf_1trdm(const CISigmaBuilder& sigmabuilder_right,
                                           np_vector C_left, np_vector C_right) const {
    auto sf_1trdm = make_zeros<nb::numpy, double, 2>({lists_.norb(), lists_.norb()});
    if (lists_.norb() > 0) {
        auto a_1trdm = compute_a_1trdm(sigmabuilder_right, C_left, C_right);
        auto b_1trdm = compute_b_1trdm(sigmabuilder_right, C_left, C_right);
        matrix::daxpy<double>(1.0, a_1trdm, sf_1trdm);
        matrix::daxpy<double>(1.0, b_1trdm, sf_1trdm);
    }
    return sf_1trdm;
}

} // namespace forte2
