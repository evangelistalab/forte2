#include "helpers/logger.h"
#include "helpers/timer.hpp"
#include "helpers/ndarray.h"
#include "helpers/np_vector_functions.h"
#include "helpers/np_matrix_functions.h"
#include "helpers/parallel.h"
#include "helpers/spin.h"

#include "sci_helper.h"

namespace forte2 {

namespace {
/// A hash-map probe costs about this many comparisons of two beta strings, which sets where the
/// opposite-spin sigma build switches between scanning blocks and probing them.
constexpr double probe_to_compare_cost = 5.0;
} // namespace

void SelectedCIHelper::compute_det_energies() {
    // compute the energy of all the determinants
    const auto istart = det_energies_.size();
    det_energies_.resize(dets_.size());
    for (size_t i{istart}, n{dets_.size()}; i < n; ++i) {
        det_energies_[i] = slater_rules_.energy(dets_[i]);
    }
}

void SelectedCIHelper::prepare_strings() {
    // create the sorted string lists for alpha-beta and beta-alpha
    // Alpha-Beta
    std::vector<Determinant> sorted_dets = dets_;
    ab_list_ = SelectedCIStrings(norb_, sorted_dets);

    // Beta-Alpha (flip alpha and beta strings)
    for (size_t i{0}, n{dets_.size()}; i < n; ++i) {
        sorted_dets[i] = dets_[i].spin_flip();
    }
    ba_list_ = SelectedCIStrings(norb_, sorted_dets);

    // the largest alpha-string block, used to size the select_hbci_batch scratch buffers
    max_block_size_ = 0;
    for (const auto& block : ab_list_.second_string_to_det_index()) {
        max_block_size_ = std::max(max_block_size_, block.size());
    }

    ab_sorted_beta_strings_.resize(dets_.size());
    for (size_t jj{0}, n{dets_.size()}; jj < n; ++jj) {
        ab_sorted_beta_strings_[jj] =
            ab_list_.sorted_second_string(ab_list_.sorted_dets_second_string(jj));
    }

    const auto& beta_holes = ab_list_.one_hole_second_string_list();
    const auto& beta_holes_inv = ab_list_.one_hole_second_string_list_inv();
    std::vector<double> beta_partner_count(beta_holes.size(), 0.0);
    for (size_t k{0}, n{beta_holes.size()}; k < n; ++k) {
        for (const auto& [r, hole, sign] : beta_holes[k])
            beta_partner_count[k] += static_cast<double>(beta_holes_inv[hole].size());
    }
    ab_block_probe_count_.assign(ab_list_.first_string_size(), 0.0);
    for (size_t i{0}, n{ab_list_.first_string_size()}; i < n; ++i) {
        const auto [start, end] = ab_list_.range(i);
        for (size_t jj{start}; jj < end; ++jj)
            ab_block_probe_count_[i] += beta_partner_count[ab_list_.sorted_dets_second_string(jj)];
    }
}

void SelectedCIHelper::Hamiltonian(np_vector basis, np_vector sigma) const {
    local_timer t;
    vector::zero<double>(sigma);
    auto b_span = vector::as_span<double>(basis);
    auto s_span = vector::as_span<double>(sigma);

    H0(b_span, s_span);
    H1a(b_span, s_span);
    H1b(b_span, s_span);
    H2a(b_span, s_span);
    H2b(b_span, s_span);
    H2ab(b_span, s_span);
}

void SelectedCIHelper::H0(std::span<double> basis, std::span<double> sigma) const {
    // H0 is diagonal in the determinant basis
    for (size_t i{0}, i_max{dets_.size()}; i < i_max; ++i) {
        sigma[i] = det_energies_[i] * basis[i];
    }
}

void SelectedCIHelper::find_matching_dets(std::span<double> basis, std::span<double> sigma,
                                          const SelectedCIStrings& list, size_t i, size_t j,
                                          double coupling) const {
    // Find the range of determinants with the current alpha string
    const auto& [istart, iend] = list.range(i);
    const auto& [jstart, jend] = list.range(j);
    const auto& det_permutation = list.det_permutation();

    // Here we choose to loop over the smaller range and look up the determinants in the larger
    // range by using the hash map
    if (iend - istart >= jend - jstart) {
        const auto& i_map = list.second_string_to_det_index()[i];
        for (size_t jj{jstart}; jj < jend; ++jj) {
            const auto idx_j = list.sorted_dets_second_string(jj);
            if (const auto it = i_map.find(idx_j); it != i_map.end()) {
                // NOTE: when find_matching_dets is called from different threads,
                // this increment is contention-free, because each thread is working
                // on its own alpha string (i), and the sigma updates are on disjoint sets of
                // determinants because they have different alpha strings
                // Same logic applies to the other branch of this if statement
                sigma[it->second] += coupling * basis[det_permutation[jj]];
            }
        }
    } else {
        const auto& j_map = list.second_string_to_det_index()[j];
        for (size_t ii{istart}; ii < iend; ++ii) {
            const auto idx_i = list.sorted_dets_second_string(ii);
            if (const auto it = j_map.find(idx_i); it != j_map.end()) {
                sigma[det_permutation[ii]] += coupling * basis[it->second];
            }
        }
    }
}

void SelectedCIHelper::H1a(std::span<double> basis, std::span<double> sigma) const {
    const auto first_string_size = ab_list_.first_string_size();

    parallel_for(first_string_size, [&](size_t i) {
        const auto& sublist = ab_list_.one_hole_first_string_list()[i];
        for (const auto& [p, hole_idx, sign_p] : sublist) {
            const auto& inv_sublist = ab_list_.one_hole_first_string_list_inv()[hole_idx];
            for (const auto& [q, j, sign_q] : inv_sublist) {
                if (p == q)
                    continue; // skip diagonal contribution
                const double h_pq = h(p, q);
                if (std::fabs(h_pq) < integral_threshold)
                    continue;
                const double sign = sign_p * sign_q;
                find_matching_dets(basis, sigma, ab_list_, i, j, h_pq * sign);
            }
        }
    });
}

void SelectedCIHelper::H1b(std::span<double> basis, std::span<double> sigma) const {
    const auto first_string_size = ba_list_.first_string_size();

    parallel_for(first_string_size, [&](size_t i) {
        const auto& sublist = ba_list_.one_hole_first_string_list()[i];
        for (const auto& [p, hole_idx, sign_p] : sublist) {
            const auto& inv_sublist = ba_list_.one_hole_first_string_list_inv()[hole_idx];
            for (const auto& [q, j, sign_q] : inv_sublist) {
                if (p == q)
                    continue; // skip diagonal contribution
                const double h_pq = h(p, q);
                if (std::fabs(h_pq) < integral_threshold)
                    continue;
                const double sign = sign_p * sign_q;
                find_matching_dets(basis, sigma, ba_list_, i, j, h_pq * sign);
            }
        }
    });
}

void SelectedCIHelper::H2a(std::span<double> basis, std::span<double> sigma) const {
    const auto first_string_size = ab_list_.first_string_size();

    parallel_for(first_string_size, [&](size_t i) {
        const auto& sublist = ab_list_.two_hole_string_list()[i];
        for (const auto& [p, q, hole_idx, sign_pq] : sublist) { // (p < q)
            const auto& inv_sublist = ab_list_.two_hole_string_list_inv()[hole_idx];
            for (const auto& [r, s, j, sign_rs] : inv_sublist) { // (r < s)
                if ((p == r) and (q == s))
                    continue; // skip diagonal contribution
                const double v_pqrs = Va(p, q, r, s);
                if (std::fabs(v_pqrs) < integral_threshold)
                    continue;
                const double sign = sign_pq * sign_rs;
                find_matching_dets(basis, sigma, ab_list_, i, j, v_pqrs * sign);
            }
        }
    });
}

void SelectedCIHelper::H2b(std::span<double> basis, std::span<double> sigma) const {
    const auto first_string_size = ba_list_.first_string_size();

    parallel_for(first_string_size, [&](size_t i) {
        const auto& sublist = ba_list_.two_hole_string_list()[i];
        for (const auto& [p, q, hole_idx, sign_pq] : sublist) { // (p < q)
            const auto& inv_sublist = ba_list_.two_hole_string_list_inv()[hole_idx];
            for (const auto& [r, s, j, sign_rs] : inv_sublist) { // (r < s)
                if ((p == r) and (q == s))
                    continue; // skip diagonal contribution
                const double v_pqrs = Va(p, q, r, s);
                if (std::fabs(v_pqrs) < integral_threshold)
                    continue;
                const double sign = sign_pq * sign_rs;
                find_matching_dets(basis, sigma, ba_list_, i, j, v_pqrs * sign);
            }
        }
    });
}

void SelectedCIHelper::H2ab(std::span<double> basis, std::span<double> sigma) const {
    const size_t ndets = dets_.size();
    const auto& perm = ab_list_.det_permutation();
    const auto& to_sorted = ab_list_.second_string_to_sorted_det_index();
    const auto& beta_holes = ab_list_.one_hole_second_string_list();
    const auto& beta_holes_inv = ab_list_.one_hole_second_string_list_inv();
    const auto& beta = ab_sorted_beta_strings_;
    // basis (input) and sigma (output) coefficients
    // in the sorted order of ab_list_, where each alpha string's determinants are contiguous
    std::vector<double> b_sorted(ndets), s_sorted(ndets, 0.0);
    for (size_t jj{0}; jj < ndets; ++jj)
        b_sorted[jj] = basis[perm[jj]];
    const double* bs = b_sorted.data();
    double* ss = s_sorted.data();

    // the coupling a beta single excitation r -> s picks up from the alpha electrons
    auto beta_singles = [&](const String& alpha, size_t r, size_t s) {
        double v = 0.0;
        alpha.for_each_set_bit([&](size_t k) { v += V(k, r, k, s); });
        return v;
    };
    // the coupling an alpha single excitation q -> p picks up from the beta electrons
    auto alpha_singles = [&](const String& beta_string, size_t p, size_t q) {
        double v = 0.0;
        beta_string.for_each_set_bit([&](size_t k) { v += V(p, k, q, k); });
        return v;
    };

    parallel_for(ab_list_.first_string_size(), [&](size_t i) {
        const auto [istart, iend] = ab_list_.range(i);
        const double ni = static_cast<double>(iend - istart);
        const String& alpha_i = ab_list_.sorted_first_string(i);
        const auto& map_i = to_sorted[i];

        // Same alpha string: beta single excitations, with the alpha electrons as spectators.
        if (ni * ni <= probe_to_compare_cost * ab_block_probe_count_[i]) {
            for (size_t ii{istart}; ii < iend; ++ii) {
                const String& beta_ii = beta[ii];
                double acc = 0.0;
                for (size_t jj{istart}; jj < iend; ++jj) {
                    const auto x = beta_ii ^ beta[jj];
                    if (x.count() != 2)
                        continue;
                    const size_t r = (x & beta[jj]).find_first_one();
                    const size_t s = (x & beta_ii).find_first_one();
                    acc += beta[jj].slater_sign(r, s) * beta_singles(alpha_i, r, s) * bs[jj];
                }
                ss[ii] += acc;
            }
        } else {
            for (size_t ii{istart}; ii < iend; ++ii) {
                double acc = 0.0;
                for (const auto& [s, hole, sign_s] :
                     beta_holes[ab_list_.sorted_dets_second_string(ii)]) {
                    for (const auto& [r, k, sign_r] : beta_holes_inv[hole]) {
                        if (r == s)
                            continue;
                        if (const auto it = map_i.find(k); it != map_i.end())
                            acc += sign_s * sign_r * beta_singles(alpha_i, r, s) * bs[it->second];
                    }
                }
                ss[ii] += acc;
            }
        }

        // Alpha strings one excitation away: alpha single excitations with the beta electrons as
        // spectators when the beta strings match, alpha-beta double excitations when they differ
        // by one electron.
        for (const auto& [p, hole_idx, sign_p] : ab_list_.one_hole_first_string_list()[i]) {
            for (const auto& [q, j, sign_q] : ab_list_.one_hole_first_string_list_inv()[hole_idx]) {
                if (p == q)
                    continue; // the alpha string itself, handled above
                const double sign_a = sign_p * sign_q;
                const auto [jstart, jend] = ab_list_.range(j);
                const double pairs = ni * static_cast<double>(jend - jstart);
                const double gather = probe_to_compare_cost * ab_block_probe_count_[i];
                const double scatter = probe_to_compare_cost * ab_block_probe_count_[j];
                if (pairs <= std::min(gather, scatter)) {
                    for (size_t ii{istart}; ii < iend; ++ii) {
                        const String& beta_ii = beta[ii];
                        double acc = 0.0;
                        for (size_t jj{jstart}; jj < jend; ++jj) {
                            const auto x = beta_ii ^ beta[jj];
                            const size_t d = x.count();
                            if (d == 0) {
                                acc += alpha_singles(beta_ii, p, q) * bs[jj];
                            } else if (d == 2) {
                                const size_t r = (x & beta[jj]).find_first_one();
                                const size_t s = (x & beta_ii).find_first_one();
                                acc += beta[jj].slater_sign(r, s) * V(p, r, q, s) * bs[jj];
                            }
                        }
                        ss[ii] += sign_a * acc;
                    }
                } else if (gather <= scatter) {
                    // walk the target block and look up each coupled source determinant
                    const auto& map_j = to_sorted[j];
                    for (size_t ii{istart}; ii < iend; ++ii) {
                        const size_t beta_id_ii = ab_list_.sorted_dets_second_string(ii);
                        double acc = 0.0;
                        if (const auto it = map_j.find(beta_id_ii); it != map_j.end())
                            acc += alpha_singles(beta[ii], p, q) * bs[it->second];
                        for (const auto& [s, hole, sign_s] : beta_holes[beta_id_ii]) {
                            for (const auto& [r, k, sign_r] : beta_holes_inv[hole]) {
                                if (r == s)
                                    continue;
                                if (const auto it = map_j.find(k); it != map_j.end())
                                    acc += sign_s * sign_r * V(p, r, q, s) * bs[it->second];
                            }
                        }
                        ss[ii] += sign_a * acc;
                    }
                } else {
                    // walk the source block and look up each coupled target determinant
                    for (size_t jj{jstart}; jj < jend; ++jj) {
                        const size_t beta_id_jj = ab_list_.sorted_dets_second_string(jj);
                        const double c_jj = sign_a * bs[jj];
                        if (const auto it = map_i.find(beta_id_jj); it != map_i.end())
                            ss[it->second] += alpha_singles(beta[jj], p, q) * c_jj;
                        for (const auto& [r, hole, sign_r] : beta_holes[beta_id_jj]) {
                            for (const auto& [s, k, sign_s] : beta_holes_inv[hole]) {
                                if (r == s)
                                    continue;
                                if (const auto it = map_i.find(k); it != map_i.end())
                                    ss[it->second] += sign_r * sign_s * V(p, r, q, s) * c_jj;
                            }
                        }
                    }
                }
            }
        }
    });

    for (size_t jj{0}; jj < ndets; ++jj)
        sigma[perm[jj]] += s_sorted[jj];
}

} // namespace forte2
