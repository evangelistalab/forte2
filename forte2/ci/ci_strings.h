#pragma once

#include <array>
#include <map>
#include <memory>
#include <vector>

#include "ci/ci_string_address.h"
#include "helpers/spin.h"

namespace forte2 {

/// @brief A block of CI coefficients for a pair of alpha and beta string classes.
/// @details The block contains alpha_size rows and beta_size columns in row-major order.
/// offset is the position of its first coefficient in the CI vector. The block irrep is
/// the XOR of the alpha and beta class irreps.
struct DeterminantBlock {
    int alpha_class;
    int beta_class;
    size_t alpha_size;
    size_t beta_size;
    size_t offset;

    size_t size() const { return alpha_size * beta_size; }
    /// Global CI-vector index for the two ranks within this block.
    size_t index(size_t alpha, size_t beta) const { return offset + alpha * beta_size + beta; }
    int string_class(Spin spin) const { return is_alpha(spin) ? alpha_class : beta_class; }
    int spectator_class(Spin spin) const { return is_alpha(spin) ? beta_class : alpha_class; }
    size_t spectator_size(Spin spin) const { return is_alpha(spin) ? beta_size : alpha_size; }
};

/// @brief The variational, hole, and singly excited string spaces for one spin.
/// @details holes[n-1] contains strings with n electrons removed. The excited space also
/// includes the variational occupations, since the other spin can be a spectator.
struct SpinStringSpaces {
    StringAddress variational;
    std::array<StringAddress, 3> holes;
    StringAddress excited;

    SpinStringSpaces(const std::shared_ptr<GASStringBasis>& basis,
                     std::vector<occupation_t> occupations);
};

/// @brief Store the determinant space and the spin-string spaces used in CI contractions.
/// @details The variational, hole, and one-hole/one-particle string spaces share a GASStringBasis.
/// The determinant blocks pair alpha and beta string classes that obey the GAS occupation bounds
/// and have the target total irrep. The determinant accessors combine the local strings when a
/// full determinant is needed.
class CIStrings {
  public:
    /// @brief Construct the determinant space for the given electron counts and symmetry.
    /// @param na Number of alpha electrons.
    /// @param nb Number of beta electrons. Use zero for spinors.
    /// @param symmetry Irrep of the target determinant space.
    /// @param orbital_symmetry Orbital irreps in each GAS space, in active orbital order.
    /// @param gas_min Minimum total occupation of each GAS space.
    /// @param gas_max Maximum total occupation of each GAS space.
    CIStrings(size_t na, size_t nb, int symmetry,
              const std::vector<std::vector<int>>& orbital_symmetry,
              const std::vector<int>& gas_min, const std::vector<int>& gas_max);

    size_t na() const { return na_; }
    size_t nb() const { return nb_; }
    size_t nas() const { return strings(Spin::Alpha).total_size(); }
    size_t nbs() const { return strings(Spin::Beta).total_size(); }
    size_t ndet() const { return ndet_; }
    int symmetry() const { return symmetry_; }
    int nirrep() const { return basis_->nirrep(); }
    size_t ngas_spaces() const { return basis_->ngas(); }
    size_t norb() const { return basis_->norb(); }
    const auto& gas_size() const { return basis_->sizes(); }
    const auto& orbital_irreps() const { return basis_->irreps(); }

    const StringAddress& strings(Spin spin, size_t nholes = 0) const {
        const auto& spaces = spin_spaces_[static_cast<size_t>(spin)];
        return nholes == 0 ? spaces.variational : spaces.holes.at(nholes - 1);
    }
    const StringAddress& excited_strings(Spin spin) const {
        return spin_spaces_[static_cast<size_t>(spin)].excited;
    }
    const DeterminantBlock* find_block(int alpha_class, int beta_class) const;
    const auto& blocks() const { return blocks_; }

    const auto& gas_alpha_occupations() const { return strings(Spin::Alpha).occupations(); }
    const auto& gas_beta_occupations() const { return strings(Spin::Beta).occupations(); }
    const auto& gas_occupations() const { return occupation_pairs_; }

    size_t determinant_address(const Determinant& determinant) const;
    Determinant determinant(size_t address) const;
    std::vector<Determinant> make_determinants() const;

  private:
    size_t na_;
    size_t nb_;
    int symmetry_;
    std::shared_ptr<GASStringBasis> basis_;
    std::array<SpinStringSpaces, 2> make_string_spaces(const std::vector<int>& gas_min,
                                                       const std::vector<int>& gas_max);
    void make_determinant_blocks();

    std::vector<std::pair<size_t, size_t>> occupation_pairs_;
    std::array<SpinStringSpaces, 2> spin_spaces_;
    std::vector<DeterminantBlock> blocks_;
    std::map<std::pair<int, int>, size_t> block_indices_;
    size_t ndet_ = 0;
};

} // namespace forte2
