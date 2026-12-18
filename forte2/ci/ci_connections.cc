#include "ci_connections.h"

namespace forte2 {

OneElectronConnections::OneElectronConnections(const CIStrings& bra, const CIStrings& ket,
                                               Spin spin) {
    const auto spectator_spin = is_alpha(spin) ? Spin::Beta : Spin::Alpha;
    const auto& ket_strings = ket.strings(spin);
    const auto& bra_strings = bra.strings(spin);
    const auto& spectators = ket.strings(spectator_spin);
    for (const auto& ket_block : ket.blocks()) {
        const int ket_class = ket_block.string_class(spin);
        const int ket_spectator = ket_block.spectator_class(spin);
        const auto bra_spectator =
            bra.strings(spectator_spin)
                .find_class(spectators.occupation(ket_spectator), spectators.irrep(ket_spectator));
        if (!bra_spectator)
            continue;

        auto [it, inserted] = substitutions_.try_emplace(ket_class);
        if (inserted) {
            const int bra_irrep = bra.symmetry() ^ spectators.irrep(ket_spectator);
            const std::span occupation(&ket_strings.occupation(ket_class), 1);
            for (const auto& candidate : generate_1h1p_occupations(occupation, ket.gas_size())) {
                const auto bra_class = bra_strings.find_class(candidate, bra_irrep);
                if (!bra_class || bra_strings.size(*bra_class) == 0)
                    continue;
                ExcitationSubstitutions substitutions(ket_strings, ket_class, bra_strings,
                                                      *bra_class);
                if (!substitutions.empty())
                    it->second.emplace_back(*bra_class, std::move(substitutions));
            }
        }
        Source source{ket_block, {}};
        for (const auto& [bra_class, substitutions] : it->second) {
            const auto* bra_block = is_alpha(spin) ? bra.find_block(bra_class, *bra_spectator)
                                                   : bra.find_block(*bra_spectator, bra_class);
            if (bra_block)
                source.destinations.push_back({*bra_block, substitutions});
        }
        if (!source.destinations.empty())
            blocks_.push_back(std::move(source));
    }
}

const OneElectronConnections& CIConnections::one_electron(Spin spin) {
    auto& table = one_electron_[static_cast<size_t>(spin)];
    if (!table)
        table.emplace(lists_, lists_, spin);
    return *table;
}

IntermediateMap<ExcitationConnection>& CIConnections::excitations() {
    if (kh_)
        return *kh_;

    IntermediateMap<ExcitationConnection> groups;
    for (const auto& det_block : lists_.blocks()) {
        for (const auto spin : {Spin::Alpha, Spin::Beta}) {
            const auto spectator_spin = is_alpha(spin) ? Spin::Beta : Spin::Alpha;
            const auto& spectator = lists_.strings(spectator_spin);
            const auto& active = lists_.strings(spin);
            const auto& excited = lists_.excited_strings(spin);
            const int spectator_class = det_block.spectator_class(spin);
            const int target_class = det_block.string_class(spin);
            const int excited_spectator = lists_.excited_strings(spectator_spin)
                                              .find_class(spectator.occupation(spectator_class),
                                                          spectator.irrep(spectator_class))
                                              .value();

            auto& table = excitations_[static_cast<size_t>(spin)];
            if (!table.contains(target_class)) {
                std::vector<std::pair<int, ExcitationSubstitutions>> entries;
                const std::span occupation(&active.occupation(target_class), 1);
                for (const auto& candidate :
                     generate_1h1p_occupations(occupation, lists_.gas_size())) {
                    const int first_class = excited.find_class(candidate, 0).value();
                    for (int h = 0; h < lists_.nirrep(); ++h) {
                        const int source_class = first_class + h;
                        if (excited.size(source_class) == 0)
                            continue;
                        ExcitationSubstitutions substitutions(excited, source_class, active,
                                                              target_class);
                        if (!substitutions.empty())
                            entries.emplace_back(source_class, std::move(substitutions));
                    }
                }
                table.emplace(target_class, std::move(entries));
            }
            for (const auto& [source_class, substitutions] : table.at(target_class)) {
                const auto classes = is_alpha(spin) ? std::pair{source_class, excited_spectator}
                                                    : std::pair{excited_spectator, source_class};
                groups[classes].connections.push_back({det_block, spin, substitutions});
            }
        }
    }
    return kh_.emplace(std::move(groups));
}

template <size_t NHoles>
const auto& CIConnections::hole_substitutions(Spin spin, int string_class) {
    auto& table = std::get<HoleTable<NHoles>>(holes_[static_cast<size_t>(spin)]).substitutions;
    if (auto it = table.find(string_class); it != table.end())
        return it->second;

    const auto& holes = lists_.strings(spin, NHoles);
    const auto& strings = lists_.strings(spin);
    const int nirrep = lists_.nirrep();
    std::vector<std::pair<int, HoleSubstitutions<NHoles>>> entries;

    // Visit the removed electrons in GAS order to generate each occupation only once.
    auto occupation = strings.occupation(string_class);
    const auto append = [&](this const auto& self, size_t remaining, size_t first) -> void {
        if (remaining == 0) {
            const int first_class = holes.find_class(occupation, 0).value();
            for (int h = 0; h < nirrep; ++h) {
                const int hole_class = first_class + h;
                if (holes.size(hole_class) == 0)
                    continue;
                HoleSubstitutions<NHoles> substitutions(holes, hole_class, strings, string_class);
                if (!substitutions.empty())
                    entries.emplace_back(hole_class, std::move(substitutions));
            }
            return;
        }
        for (size_t g = first; g < occupation.size(); ++g) {
            if (occupation[g] == 0)
                continue;
            --occupation[g];
            self(remaining - 1, g);
            ++occupation[g];
        }
    };
    append(NHoles, 0);
    return table.emplace(string_class, std::move(entries)).first->second;
}

template <size_t NHoles>
IntermediateMap<HoleConnection<NHoles>>& CIConnections::same_spin(Spin spin) {
    auto& table = std::get<HoleTable<NHoles>>(holes_[static_cast<size_t>(spin)]).same_spin;
    if (!table) {
        IntermediateMap<HoleConnection<NHoles>> groups;
        for (const auto& block : lists_.blocks()) {
            for (const auto& [hole_class, substitutions] :
                 hole_substitutions<NHoles>(spin, block.string_class(spin))) {
                groups[{hole_class, block.spectator_class(spin)}].connections.push_back(
                    {block, substitutions});
            }
        }
        table.emplace(std::move(groups));
    }
    return *table;
}

template <size_t NAlphaHoles, size_t NBetaHoles>
IntermediateMap<MixedHoleConnection<NAlphaHoles, NBetaHoles>>& CIConnections::mixed_spin() {
    using Groups = IntermediateMap<MixedHoleConnection<NAlphaHoles, NBetaHoles>>;
    auto& table = std::get<std::optional<Groups>>(mixed_);
    if (!table) {
        Groups groups;
        for (const auto& block : lists_.blocks()) {
            const auto& alpha = hole_substitutions<NAlphaHoles>(Spin::Alpha, block.alpha_class);
            const auto& beta = hole_substitutions<NBetaHoles>(Spin::Beta, block.beta_class);
            for (const auto& [ka, a] : alpha)
                for (const auto& [kb, b] : beta)
                    groups[{ka, kb}].connections.push_back({block, a, b});
        }
        table.emplace(std::move(groups));
    }
    return *table;
}

template IntermediateMap<HoleConnection<1>>& CIConnections::same_spin<1>(Spin);
template IntermediateMap<HoleConnection<2>>& CIConnections::same_spin<2>(Spin);
template IntermediateMap<HoleConnection<3>>& CIConnections::same_spin<3>(Spin);
template IntermediateMap<MixedHoleConnection<1, 1>>& CIConnections::mixed_spin<1, 1>();
template IntermediateMap<MixedHoleConnection<2, 1>>& CIConnections::mixed_spin<2, 1>();
template IntermediateMap<MixedHoleConnection<1, 2>>& CIConnections::mixed_spin<1, 2>();

} // namespace forte2
