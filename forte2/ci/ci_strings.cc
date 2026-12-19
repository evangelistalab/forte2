#include "ci_strings.h"

#include <algorithm>
#include <stdexcept>

namespace forte2 {

namespace {
std::shared_ptr<GASStringBasis>
make_basis(int symmetry, const std::vector<std::vector<int>>& orbital_symmetry, size_t nbounds) {
    if (nbounds > orbital_symmetry.size())
        throw std::invalid_argument(
            "CIStrings: GAS occupation bounds must refer to existing GAS slots.");
    return std::make_shared<GASStringBasis>(symmetry, orbital_symmetry);
}

std::array<StringAddress, 3> make_hole_spaces(const std::shared_ptr<GASStringBasis>& basis,
                                              const StringAddress& variational) {
    StringAddress one(basis, generate_1h_occupations(variational.occupations()));
    StringAddress two(basis, generate_1h_occupations(one.occupations()));
    StringAddress three(basis, generate_1h_occupations(two.occupations()));
    return {std::move(one), std::move(two), std::move(three)};
}
} // namespace

SpinStringSpaces::SpinStringSpaces(const std::shared_ptr<GASStringBasis>& basis,
                                   std::vector<occupation_t> occupations)
    : variational(basis, std::move(occupations)), holes(make_hole_spaces(basis, variational)),
      excited(basis, generate_1h1p_occupations(variational.occupations(), basis->sizes())) {}

CIStrings::CIStrings(size_t na, size_t nb, int symmetry,
                     const std::vector<std::vector<int>>& orbital_symmetry,
                     const std::vector<int>& gas_min, const std::vector<int>& gas_max)
    : na_(na), nb_(nb), symmetry_(symmetry),
      basis_(make_basis(symmetry, orbital_symmetry, std::max(gas_min.size(), gas_max.size()))),
      spin_spaces_(make_string_spaces(gas_min, gas_max)) {
    basis_->prepare_substitutions();
    make_determinant_blocks();
}

std::array<SpinStringSpaces, 2> CIStrings::make_string_spaces(const std::vector<int>& gas_min,
                                                              const std::vector<int>& gas_max) {
    auto [alpha, beta, pairs] = get_ci_occupation_patterns(na_, nb_, gas_min, gas_max, gas_size());
    occupation_pairs_ = std::move(pairs);
    return {SpinStringSpaces(basis_, std::move(alpha)), SpinStringSpaces(basis_, std::move(beta))};
}

void CIStrings::make_determinant_blocks() {
    const auto& alpha = strings(Spin::Alpha);
    const auto& beta = strings(Spin::Beta);
    for (const auto& [alpha_occ, beta_occ] : occupation_pairs_) {
        for (int alpha_irrep = 0; alpha_irrep < nirrep(); ++alpha_irrep) {
            const int alpha_class = alpha.class_index(alpha_occ, alpha_irrep);
            const int beta_class = beta.class_index(beta_occ, symmetry_ ^ alpha_irrep);
            const auto alpha_size = alpha.size(alpha_class);
            const auto beta_size = beta.size(beta_class);
            if (alpha_size == 0 || beta_size == 0)
                continue;

            const auto next = checked_ci_sum(ndet_, checked_ci_product(alpha_size, beta_size));
            block_indices_.emplace(std::pair{alpha_class, beta_class}, blocks_.size());
            blocks_.push_back({alpha_class, beta_class, alpha_size, beta_size, ndet_});
            ndet_ = next;
        }
    }
}

std::vector<Determinant> CIStrings::make_determinants() const {
    std::vector<Determinant> dets;
    dets.reserve(ndet_);
    std::vector<LocalStringAddress> local_addresses(ngas_spaces());
    for (const auto& block : blocks_) {
        // Compose each beta string once per determinant block.
        std::vector<String> beta;
        beta.reserve(block.beta_size);
        for (size_t b = 0; b < block.beta_size; ++b)
            beta.push_back(strings(Spin::Beta).string_at(block.beta_class, b, local_addresses));
        for (size_t a = 0; a < block.alpha_size; ++a) {
            const auto alpha =
                strings(Spin::Alpha).string_at(block.alpha_class, a, local_addresses);
            for (const auto& b : beta)
                dets.emplace_back(alpha, b);
        }
    }
    return dets;
}

const DeterminantBlock* CIStrings::find_block(int alpha_class, int beta_class) const {
    const auto it = block_indices_.find({alpha_class, beta_class});
    return it == block_indices_.end() ? nullptr : &blocks_[it->second];
}

size_t CIStrings::determinant_address(const Determinant& determinant) const {
    std::vector<LocalStringAddress> local_addresses(ngas_spaces());
    occupation_t occupation(ngas_spaces());
    const auto alpha =
        strings(Spin::Alpha).find(determinant.a_string(), local_addresses, occupation);
    const auto beta = strings(Spin::Beta).find(determinant.b_string(), local_addresses, occupation);
    if (!alpha || !beta)
        throw std::out_of_range("Determinant is outside the CI space.");
    const auto* block = find_block(alpha->string_class, beta->string_class);
    if (!block)
        throw std::out_of_range("Determinant is outside the CI space.");

    return block->index(alpha->rank, beta->rank);
}

Determinant CIStrings::determinant(size_t address) const {
    if (address >= ndet_)
        throw std::out_of_range("Determinant address is outside the CI space.");
    const auto& block =
        *std::prev(std::ranges::upper_bound(blocks_, address, {}, &DeterminantBlock::offset));
    const size_t local = address - block.offset;
    std::vector<LocalStringAddress> local_addresses(ngas_spaces());
    const auto alpha =
        strings(Spin::Alpha).string_at(block.alpha_class, local / block.beta_size, local_addresses);
    const auto beta =
        strings(Spin::Beta).string_at(block.beta_class, local % block.beta_size, local_addresses);
    return Determinant(alpha, beta);
}

} // namespace forte2
