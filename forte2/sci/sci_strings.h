#pragma once

#include <optional>
#include <type_traits>
#include <vector>

#include "helpers/unordered_dense.h"
#include "determinant/determinant.h"

namespace forte2 {

/// @brief Sorted strings and one-/two-hole substitution lists for a set of determinants.
/// @tparam DetT Determinant: each determinant splits into an alpha (first) and beta (second)
/// string. SpinorDeterminant: each determinant is its own first string, and the second-string
/// maps and lists are not built.
template <typename DetT> class SelectedCIStringsImpl {
  public:
    static constexpr bool is_spinor = std::is_same_v<DetT, SpinorDeterminant>;
    using StringT = std::conditional_t<is_spinor, SpinorDeterminant, String>;

    // == Class Constructors ==
    /// @brief Construct from a list of determinants
    SelectedCIStringsImpl(size_t norb, std::vector<DetT>& sorted_dets);

    /// @brief Default constructor
    SelectedCIStringsImpl() = default;

    /// @return The number of orbitals
    size_t norb() const { return norb_; }

    /// @return The number of determinants
    size_t ndets() const { return ndets_; }

    /// @return The sorted determinants
    const std::vector<DetT>& sorted_dets() const { return sorted_dets_; }

    /// @return The i-th sorted first string
    const StringT& sorted_first_string(size_t i) const { return sorted_first_string_[i]; }

    /// @return The i-th unique second string, in order of first appearance in sorted_dets_
    const StringT& sorted_second_string(size_t i) const { return sorted_second_string_[i]; }

    /// @return The local index of a second string, if present
    std::optional<size_t> find_second_string_index(const StringT& string) const {
        if (const auto it = second_string_index_.find(string); it != second_string_index_.end()) {
            return it->second;
        }
        return std::nullopt;
    }

    /// @return The permutation that sorts the determinants (perm[i] gives the index in the original
    /// det ordering)
    const std::vector<size_t>& det_permutation() const { return det_permutation_; }

    /// @return The range of indices of the determinants that go with the i-th unique first string
    /// as (start, end) indices in sorted_dets_
    const std::pair<size_t, size_t> range(size_t i) const { return first_string_range_[i]; }

    /// @return The index of the second string of the i-th determinant in sorted_dets_
    const size_t sorted_dets_second_string(size_t i) const { return sorted_dets_second_string_[i]; }

    /// @return The number of unique first strings
    size_t first_string_size() const { return sorted_first_string_.size(); }

    /// @return For a given first string, this maps the second string index to the determinant index
    /// in sorted_dets_
    const std::vector<ankerl::unordered_dense::map<size_t, size_t, std::hash<size_t>>>&
    second_string_to_sorted_det_index() const {
        return second_string_to_sorted_det_index_;
    }

    /// @return For a given first string, this maps the second string index to the determinant index
    /// in the original ordering
    const std::vector<ankerl::unordered_dense::map<size_t, size_t, std::hash<size_t>>>&
    second_string_to_det_index() const {
        return second_string_to_det_index_;
    }

    /// @return The one-hole strings
    const std::vector<StringT>& one_hole_first_strings() const { return one_hole_first_strings_; }

    /// @return The substitution list of one-hole strings
    const std::vector<std::vector<std::tuple<size_t, size_t, double>>>&
    one_hole_first_string_list() const {
        return one_hole_first_string_list_;
    }

    /// @return The inverse substitution list of one-hole strings
    const std::vector<std::vector<std::tuple<size_t, size_t, double>>>&
    one_hole_first_string_list_inv() const {
        return one_hole_first_string_list_inv_;
    }

    /// @brief Map from one-hole string to its index
    const ankerl::unordered_dense::map<StringT, size_t, typename StringT::Hash>&
    one_hole_first_strings_index() const {
        return one_hole_first_strings_index_;
    }

    /// @return The one-hole strings for the second string
    const std::vector<StringT>& one_hole_second_strings() const { return one_hole_second_strings_; }

    /// @return The substitution list of one-hole strings for the second string
    const std::vector<std::vector<std::tuple<size_t, size_t, double>>>&
    one_hole_second_string_list() const {
        return one_hole_second_string_list_;
    }

    /// @return The inverse substitution list of one-hole strings for the second string
    const std::vector<std::vector<std::tuple<size_t, size_t, double>>>&
    one_hole_second_string_list_inv() const {
        return one_hole_second_string_list_inv_;
    }

    /// @return The two-hole strings
    const std::vector<StringT>& two_hole_strings() const { return two_hole_strings_; }

    /// @return The substitution list of two-hole strings
    const std::vector<std::vector<std::tuple<size_t, size_t, size_t, double>>>&
    two_hole_string_list() const {
        return two_hole_string_list_;
    }

    /// @return The inverse substitution list of two-hole strings
    const std::vector<std::vector<std::tuple<size_t, size_t, size_t, double>>>&
    two_hole_string_list_inv() const {
        return two_hole_string_list_inv_;
    }

  private:
    // == Class Private Functions ==
    void initialize_sorted_strings(std::vector<DetT>& dets);
    void build_second_string_to_det_index();
    void build_one_hole_strings_and_lists(
        const std::vector<StringT>& sorted_strings, std::vector<StringT>& one_hole_strings,
        std::vector<std::vector<std::tuple<size_t, size_t, double>>>& list,
        std::vector<std::vector<std::tuple<size_t, size_t, double>>>& inverse_list,
        ankerl::unordered_dense::map<StringT, size_t, typename StringT::Hash>& index_map);
    void build_two_hole_strings();

    // == Class Protected Variables ==

    /// @brief Number of orbitals
    size_t norb_ = 0;
    /// @brief Number of determinants
    size_t ndets_ = 0;
    /// @brief The sorted determinants
    std::vector<DetT> sorted_dets_;
    /// @brief The permutation that sorts the determinants
    /// det_permutation_[i] gives the index in the original det ordering
    std::vector<size_t> det_permutation_;
    /// @brief The range of each unique first string. first_string_range_[i] = (start, end)
    /// where start and end are indices in sorted_dets_ and sorted_dets_second_string_.
    std::vector<std::pair<size_t, size_t>> first_string_range_;
    /// @brief The unique first strings
    std::vector<StringT> sorted_first_string_;
    /// @brief The unique second strings
    std::vector<StringT> sorted_second_string_;
    /// @brief The unique addresses of the second strings corresponding to each determinant in
    /// sorted_dets_
    std::vector<size_t> sorted_dets_second_string_;
    /// @brief Map from first string to its index
    ankerl::unordered_dense::map<StringT, size_t, typename StringT::Hash> first_string_index_;
    /// @brief Map from second string to its index
    ankerl::unordered_dense::map<StringT, size_t, typename StringT::Hash> second_string_index_;
    /// @brief For each unique first string, map from second string index to determinant index
    std::vector<ankerl::unordered_dense::map<size_t, size_t, std::hash<size_t>>>
        second_string_to_sorted_det_index_;
    /// @brief For each unique first string, map from second string index to determinant index in
    /// the original ordering
    std::vector<ankerl::unordered_dense::map<size_t, size_t, std::hash<size_t>>>
        second_string_to_det_index_;

    /// @brief Precomputed list of one-hole strings
    std::vector<StringT> one_hole_first_strings_;
    /// @brief Map from one-hole string to its index
    ankerl::unordered_dense::map<StringT, size_t, typename StringT::Hash>
        one_hole_first_strings_index_;
    /// @brief Precomputed list of one-particle strings with sign for each orbital
    /// Stores I -> tuples of (orbital, K, sign) where K is the index of the one-hole string
    std::vector<std::vector<std::tuple<size_t, size_t, double>>> one_hole_first_string_list_;
    /// @brief Precomputed list of one-particle strings with sign for each orbital (inverse)
    /// Stores K -> tuples of (orbital, I, sign) where I is the index of the string
    std::vector<std::vector<std::tuple<size_t, size_t, double>>> one_hole_first_string_list_inv_;

    /// @brief Precomputed list of one-hole strings
    std::vector<StringT> one_hole_second_strings_;
    /// @brief Map from one-hole string to its index
    ankerl::unordered_dense::map<StringT, size_t, typename StringT::Hash>
        one_hole_second_strings_index_;
    /// @brief Precomputed list of one-particle strings with sign for each orbital
    /// Stores I -> tuples of (orbital, K, sign) where K is the index of the one-hole string
    std::vector<std::vector<std::tuple<size_t, size_t, double>>> one_hole_second_string_list_;
    /// @brief Precomputed list of one-particle strings with sign for each orbital (inverse)
    /// Stores K -> tuples of (orbital, I, sign) where I is the index of the string
    std::vector<std::vector<std::tuple<size_t, size_t, double>>> one_hole_second_string_list_inv_;

    /// @brief Two-hole strings
    std::vector<StringT> two_hole_strings_;
    /// @brief Map from two-hole string to its index
    ankerl::unordered_dense::map<StringT, size_t, typename StringT::Hash> two_hole_strings_index_;
    /// @brief Precomputed list of two-hole strings with sign for each pair of orbitals
    /// Stores I -> tuples of (orbital1, orbital2, K, sign) where K is the index of the two-hole
    /// string
    std::vector<std::vector<std::tuple<size_t, size_t, size_t, double>>> two_hole_string_list_;
    /// @brief Precomputed list of two-hole strings with sign for each pair of orbitals (inverse)
    /// Stores K -> tuples of (orbital1, orbital2, I, sign) where I is the index of the string
    std::vector<std::vector<std::tuple<size_t, size_t, size_t, double>>> two_hole_string_list_inv_;
};

using SelectedCIStrings = SelectedCIStringsImpl<Determinant>;
using RelSelectedCIStrings = SelectedCIStringsImpl<SpinorDeterminant>;

} // namespace forte2
