#include "ci_string_address.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <limits>
#include <stdexcept>

namespace forte2 {

size_t checked_ci_product(size_t a, size_t b) {
    if (b != 0 && a > std::numeric_limits<size_t>::max() / b)
        throw std::overflow_error("CI product dimension exceeds the address range.");
    return a * b;
}

size_t checked_ci_sum(size_t a, size_t b) {
    if (a > std::numeric_limits<size_t>::max() - b)
        throw std::overflow_error("CI address exceeds the address range.");
    return a + b;
}

GASStringBasis::GASStringBasis(int symmetry,
                               const std::vector<std::vector<int>>& orbital_symmetry) {
    if (symmetry < 0)
        throw std::invalid_argument("CIStrings: The target irrep must be non-negative.");
    int max_irrep = symmetry;

    const auto add_space = [&](std::span<const int> labels) {
        if (labels.size() > Norb - norb())
            throw std::invalid_argument("CIStrings: Too many active orbitals for a determinant.");
        auto mask = String::zero();
        for (const auto irrep : labels) {
            if (irrep < 0)
                throw std::invalid_argument("CIStrings: Orbital irreps must be non-negative.");
            max_irrep = std::max(max_irrep, irrep);
            orbital_prefix_.push_back(mask);
            mask.set_bit(norb(), true);
            irreps_.push_back(irrep);
            orbital_gas_.push_back(sizes_.size());
        }
        sizes_.push_back(static_cast<int>(labels.size()));
        offsets_.push_back(norb());
        masks_.push_back(mask);
        factors_.emplace_back(labels.size() + 1);
    };
    for (const auto& labels : orbital_symmetry)
        add_space(labels);
    if (orbital_symmetry.empty())
        add_space({});

    // Irrep products are XORs, so no string irrep reaches the next power of two.
    nirrep_ = static_cast<int>(std::bit_ceil(static_cast<unsigned>(max_irrep) + 1));
}

void GASStringBasis::prepare(std::span<const occupation_t> occupations) {
    for (const auto& occupation : occupations) {
        for (size_t g = 0; g < ngas(); ++g) {
            const int electrons = occupation[g];
            auto& entry = factors_[g][electrons];
            if (entry)
                continue;

            auto& local = entry.emplace();
            local.sectors.resize(nirrep_);
            const size_t begin = offsets_[g];
            const size_t end = offsets_[g + 1];
            auto string = String::zero();
            for (size_t p = end - electrons; p < end; ++p)
                string.set_bit(p, true);
            const bool track_order = ngas() > 1 && nirrep_ > 1;
            do {
                const auto h = static_cast<int>(string.symmetry(irreps_));
                auto& sector = local.sectors[h];
                const LocalStringAddress address{sector.strings.size(), h};
                local.addresses.emplace(string, address);
                sector.strings.push_back(string);
                if (track_order) {
                    sector.lexicographic_positions.push_back(local.ordered_addresses.size());
                    local.ordered_addresses.push_back(address);
                }
            } while (std::next_permutation(std::next(string.begin(), begin),
                                           std::next(string.begin(), end)));
        }
    }
}

void GASStringBasis::prepare_substitutions() {
    for (size_t g = 0; g < ngas(); ++g) {
        for (int n = 0; n < sizes_[g]; ++n) {
            auto& lower = factors_[g][n];
            auto& upper = factors_[g][n + 1];
            if (!lower || !upper)
                continue;
            const size_t vacancies = sizes_[g] - n;
            for (auto& sector : upper->sectors)
                sector.annihilations.resize(checked_ci_product(sector.strings.size(), n + 1));
            for (auto& sector : lower->sectors) {
                sector.creations.resize(checked_ci_product(sector.strings.size(), vacancies));
                size_t offset = 0;
                for (size_t rank = 0; rank < sector.strings.size(); ++rank) {
                    const auto& local = sector.strings[rank];
                    for (size_t p = offsets_[g]; p < offsets_[g + 1]; ++p) {
                        if (local.get_bit(p))
                            continue;
                        auto next = local;
                        next.set_bit(p, true);
                        const auto [target, h] = upper->addresses.at(next);
                        sector.creations[offset++] = target;
                        const size_t occupied = local.intersection_count(orbital_prefix_[p]);
                        upper->sectors[h].annihilations[target * (n + 1) + occupied] = rank;
                    }
                }
            }
        }
    }
}

StringAddress::StringAddress(const std::shared_ptr<GASStringBasis>& basis,
                             std::vector<occupation_t> occupations)
    : basis_(basis), occupations_(std::move(occupations)) {
    basis->prepare(occupations_);
    const auto ngas = basis_->ngas();
    const int nirrep = basis_->nirrep();
    const size_t nclasses = checked_ci_product(occupations_.size(), nirrep);
    if (nclasses > std::numeric_limits<int>::max())
        throw std::overflow_error("Too many CI string classes.");
    nclasses_ = static_cast<int>(nclasses);

    products_.reserve(occupations_.size());
    for (const auto& occupation : occupations_) {
        occupation_indices_.emplace(occupation, static_cast<int>(products_.size()));
        auto& product = products_.emplace_back();
        product.factors.reserve(ngas);
        for (size_t g = 0; g < ngas; ++g)
            product.factors.push_back(&basis_->factor(g, occupation[g]));

        auto& counts = product.suffix_counts;
        counts.resize(checked_ci_product(ngas + 1, nirrep));
        counts[ngas * nirrep] = 1;
        for (size_t g = ngas; g-- > 0;) {
            for (int h = 0; h < nirrep; ++h) {
                const auto size = product.factors[g]->sectors[h].strings.size();
                for (int suffix_irrep = 0; suffix_irrep < nirrep; ++suffix_irrep) {
                    auto& count = counts[g * nirrep + (h ^ suffix_irrep)];
                    count = checked_ci_sum(
                        count, checked_ci_product(size, counts[(g + 1) * nirrep + suffix_irrep]));
                }
            }
        }
        for (int h = 0; h < nirrep; ++h)
            total_size_ = checked_ci_sum(total_size_, counts[h]);
    }
}

const occupation_t& StringAddress::occupation(int string_class) const {
    return occupations_[occupation_index(string_class)];
}

size_t StringAddress::size(int string_class) const {
    return product(string_class).suffix_counts[irrep(string_class)];
}

std::optional<int> StringAddress::find_class(const occupation_t& occupation, int h) const {
    const auto it = occupation_indices_.find(occupation);
    if (it == occupation_indices_.end())
        return std::nullopt;
    return class_index(it->second, h);
}

size_t StringAddress::rank_product(int string_class,
                                   std::span<const LocalStringAddress> local_addresses) const {
    const auto& [factors, counts] = product(string_class);
    const int nirrep = basis_->nirrep();
    int remaining_irrep = irrep(string_class);
    size_t address = 0;
    for (size_t g = 0; g < factors.size(); ++g) {
        const auto [index, local_irrep] = local_addresses[g];
        const auto* suffix = counts.data() + (g + 1) * nirrep;
        const auto& factor = *factors[g];
        address += index * suffix[remaining_irrep ^ local_irrep];
        if (nirrep > 1 && g + 1 < factors.size()) {
            const auto position = factor.sectors[local_irrep].lexicographic_positions[index];
            for (int other = 0; other < nirrep; ++other) {
                if (other == local_irrep || suffix[remaining_irrep ^ other] == 0)
                    continue;
                const auto& lexicographic_positions = factor.sectors[other].lexicographic_positions;
                const auto before = std::lower_bound(lexicographic_positions.begin(),
                                                     lexicographic_positions.end(), position);
                address +=
                    (before - lexicographic_positions.begin()) * suffix[remaining_irrep ^ other];
            }
        }
        remaining_irrep ^= local_irrep;
    }
    assert(remaining_irrep == 0);
    return address;
}

void StringAddress::unrank_product(int string_class, size_t address,
                                   std::span<LocalStringAddress> local_addresses) const {
    const auto& [factors, counts] = product(string_class);
    const int nirrep = basis_->nirrep();
    int remaining_irrep = irrep(string_class);
    assert(address < counts[remaining_irrep]);
    for (size_t g = 0; g < factors.size(); ++g) {
        const auto& factor = *factors[g];
        const auto* suffix = counts.data() + (g + 1) * nirrep;
        if (nirrep == 1 || g + 1 == factors.size()) {
            const auto completions = suffix[0];
            local_addresses[g] = {address / completions, remaining_irrep};
            address %= completions;
            continue;
        }

        // Most factors have a single viable irrep. Then the rank is a mixed-radix digit.
        int unique_irrep = -1;
        for (int local = 0; local < nirrep; ++local) {
            if (suffix[remaining_irrep ^ local] == 0 || factor.sectors[local].strings.empty())
                continue;
            if (unique_irrep != -1) {
                unique_irrep = -1;
                break;
            }
            unique_irrep = local;
        }
        if (unique_irrep != -1) {
            const auto completions = suffix[remaining_irrep ^ unique_irrep];
            local_addresses[g] = {address / completions, unique_irrep};
            address %= completions;
            remaining_irrep ^= unique_irrep;
            continue;
        }

        // Count completions for local strings before a position in the original order.
        // Invert this monotone count without constructing the product.
        const auto before = [&](size_t position) {
            size_t count = 0;
            for (int local = 0; local < nirrep; ++local) {
                if (suffix[remaining_irrep ^ local] == 0)
                    continue;
                const auto& lexicographic_positions = factor.sectors[local].lexicographic_positions;
                const auto end = std::lower_bound(lexicographic_positions.begin(),
                                                  lexicographic_positions.end(), position);
                count += (end - lexicographic_positions.begin()) * suffix[remaining_irrep ^ local];
            }
            return count;
        };
        size_t first = 0, last = factor.ordered_addresses.size();
        while (first + 1 < last) {
            const size_t mid = first + (last - first) / 2;
            if (before(mid) <= address)
                first = mid;
            else
                last = mid;
        }
        local_addresses[g] = factor.ordered_addresses[first];
        address -= before(first);
        remaining_irrep ^= local_addresses[g].irrep;
    }
}

String StringAddress::string_at(int string_class, size_t address,
                                std::span<LocalStringAddress> local_addresses) const {
    unrank(string_class, address, local_addresses);
    const auto& factors = product(string_class).factors;
    auto string = String::zero();
    for (size_t g = 0; g < factors.size(); ++g) {
        const auto [index, h] = local_addresses[g];
        string.union_with(factors[g]->sectors[h].strings[index]);
    }
    return string;
}

std::optional<StringAddress::Index>
StringAddress::find(const String& string, std::span<LocalStringAddress> local_addresses,
                    occupation_t& occupation) const {
    size_t electrons = 0;
    for (size_t g = 0; g < basis_->ngas(); ++g) {
        occupation[g] = static_cast<int>(string.intersection_count(basis_->mask(g)));
        electrons += occupation[g];
    }
    if (electrons != string.count())
        return std::nullopt;
    const auto string_class =
        find_class(occupation, static_cast<int>(string.symmetry(basis_->irreps())));
    if (!string_class)
        return std::nullopt;
    const auto& factors = product(*string_class).factors;
    for (size_t g = 0; g < factors.size(); ++g)
        local_addresses[g] = factors[g]->addresses.at(String(string & basis_->mask(g)));
    return Index{rank(*string_class, local_addresses), *string_class};
}

} // namespace forte2
