#pragma once

#include "ci/ci_connections.h"
#include "ci/ci_workspace.h"
#include "helpers/blas.h"

namespace forte2 {

/// Accumulate <bra|a†_p a_q|ket> for two vectors with matching orbital and GAS layouts.
/// Only the active string changes. Sum over the contiguous spectator coefficients.
template <typename Scalar, typename RDMView>
void accumulate_one_rdm(const CIStrings& ket_space, const OneElectronConnections& connections,
                        Spin spin, std::span<Scalar> left, std::span<Scalar> right,
                        std::span<Scalar> left_scratch, std::span<Scalar> right_scratch,
                        RDMView rdm) {
    const auto& strings = ket_space.strings(spin);
    std::vector<LocalStringAddress> local_addresses(ket_space.ngas_spaces());
    for (const auto& [ket, destinations] : connections.blocks()) {
        const auto nspectators = ket.spectator_size(spin);
        const auto cr = gather_block(right, right_scratch, spin, ket);
        for (const auto& [bra, substitutions] : destinations) {
            const auto cl = gather_block(left, left_scratch, spin, bra);
            for (size_t i = 0; i < strings.size(ket.string_class(spin)); ++i) {
                substitutions.for_each_excitation(
                    i, local_addresses, [&](auto p, auto q, int sign, size_t j) {
                        rdm(p, q) += Scalar(sign) * dot(nspectators, cl.data() + j * nspectators, 1,
                                                        cr.data() + i * nspectators, 1);
                    });
            }
        }
    }
}

} // namespace forte2
