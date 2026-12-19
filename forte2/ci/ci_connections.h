#pragma once

#include <array>
#include <map>
#include <optional>
#include <tuple>
#include <vector>

#include "ci/ci_orbital_blocks.h"
#include "ci/ci_string_substitutions.h"

namespace forte2 {

/// @brief A set of connections to the same pair of intermediate string classes.
/// @details Sigma builds also use the subset of orbital rows common to the gather,
/// matrix product, and scatter. RDM builds only need the connections.
template <typename Connection> struct CIIntermediate {
    std::vector<Connection> connections;
    std::optional<CIOrbitalRows> rows;

    const CIOrbitalRows& orbital_rows(const CIOrbitalIrrepBlocks& layout, int ka, int kb,
                                      auto append_rows) {
        if (!rows) {
            std::vector<size_t> indices;
            for (const auto& connection : connections)
                append_rows(connection, indices);
            rows.emplace(layout, layout.for_intermediate(ka, kb), std::move(indices));
        }
        return *rows;
    }
};

template <typename Connection>
using IntermediateMap = std::map<std::pair<int, int>, CIIntermediate<Connection>>;

/// @brief Connect one spin of a determinant block to a hole class.
template <size_t NHoles> struct HoleConnection {
    const DeterminantBlock& det_block;
    const HoleSubstitutions<NHoles>& substitutions;
};

/// @brief Connect both spins to hole classes through a common determinant block.
template <size_t NAlphaHoles, size_t NBetaHoles> struct MixedHoleConnection {
    const DeterminantBlock& det_block;
    const HoleSubstitutions<NAlphaHoles>& alpha;
    const HoleSubstitutions<NBetaHoles>& beta;
};

/// @brief Connect a Knowles-Handy intermediate to one spin of a determinant block.
struct ExcitationConnection {
    const DeterminantBlock& det_block;
    Spin spin;
    const ExcitationSubstitutions& substitutions;
};

/// @brief Substitutions between one variational class and its reachable classes.
/// @details The key is the active string class. All spectator classes share the same
/// substitution vectors. Entries are complete before connections reference them.
template <typename Substitutions>
using ClassSubstitutions = std::map<int, std::vector<std::pair<int, Substitutions>>>;

/// @brief Blocks connected by a one-electron operator for a given spin.
/// @details The bra and ket can have different occupation restrictions or symmetries
/// but must use the same GAS partition and orbital irreps.
class OneElectronConnections {
  public:
    /// @brief The destination block and substitutions for one source block.
    struct Destination {
        const DeterminantBlock& bra;
        const ExcitationSubstitutions& substitutions;
    };
    /// @brief All destinations sharing one ket coefficient block.
    struct Source {
        const DeterminantBlock& ket;
        std::vector<Destination> destinations;
    };

    OneElectronConnections(const CIStrings& bra, const CIStrings& ket, Spin spin);
    const auto& blocks() const { return blocks_; }

  private:
    ClassSubstitutions<ExcitationSubstitutions> substitutions_;
    std::vector<Source> blocks_;
};

/// @brief Substitutions and intermediate classes used by a CI sigma builder.
/// @details Build only the tables requested by the algorithm or density matrix.
/// Connections reference the builder's CIStrings and the substitution vectors owned
/// here. Changing the Hamiltonian or the workspace size leaves both unchanged.
class CIConnections {
  public:
    explicit CIConnections(const CIStrings& lists) : lists_(lists) {}
    CIConnections(const CIConnections&) = delete;
    CIConnections& operator=(const CIConnections&) = delete;

    const OneElectronConnections& one_electron(Spin spin);
    IntermediateMap<ExcitationConnection>& excitations();

    template <size_t NHoles> IntermediateMap<HoleConnection<NHoles>>& same_spin(Spin spin);

    template <size_t NAlphaHoles, size_t NBetaHoles>
    IntermediateMap<MixedHoleConnection<NAlphaHoles, NBetaHoles>>& mixed_spin();

  private:
    const CIStrings& lists_;
    std::array<std::optional<OneElectronConnections>, 2> one_electron_;
    std::array<ClassSubstitutions<ExcitationSubstitutions>, 2> excitations_;
    std::optional<IntermediateMap<ExcitationConnection>> kh_;

    /// @brief Each spin and hole count has one table shared by same- and mixed-spin builds.
    template <size_t NHoles> struct HoleTable {
        ClassSubstitutions<HoleSubstitutions<NHoles>> substitutions;
        std::optional<IntermediateMap<HoleConnection<NHoles>>> same_spin;
    };
    std::array<std::tuple<HoleTable<1>, HoleTable<2>, HoleTable<3>>, 2> holes_;
    std::tuple<std::optional<IntermediateMap<MixedHoleConnection<1, 1>>>,
               std::optional<IntermediateMap<MixedHoleConnection<2, 1>>>,
               std::optional<IntermediateMap<MixedHoleConnection<1, 2>>>>
        mixed_;

    template <size_t NHoles> const auto& hole_substitutions(Spin spin, int string_class);
};

} // namespace forte2
