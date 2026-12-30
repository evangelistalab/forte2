#pragma once

#include <concepts>
#include <functional>
#include <vector>
#include <cmath>
#include <optional>
#include <span>

#include "helpers/ndarray.h"
#include "helpers/parallel.h"
#include "helpers/random.hpp"
#include "helpers/spin.h"

#include "determinant/determinant.h"
#include "determinant/slater_rules.h"
#include "dsrg/dsrg_utils.h"
#include "sci/sci_strings.h"

namespace forte2 {

/// @brief A hash map from determinants to double values
using DetMap = ankerl::unordered_dense::map<Determinant, double, Determinant::Hash>;
/// @brief A hash map from determinants to their index in a coefficient vector
using DetRootMap = ankerl::unordered_dense::map<Determinant, size_t, Determinant::Hash>;
/// @brief A set of determinants
using DetSet = ankerl::unordered_dense::set<Determinant, Determinant::Hash>;
/// @brief The importance weights of the determinants drawn by one stochastic PT2 sample
///
/// Maps a determinant's index in the variational space to the two weights its multiplicity implies:
/// w / p for the linear channel and w (N - 1) / p - (w / p)^2 for the quadratic one. Only sampled
/// determinants are stored, so the size follows the sample rather than the variational space.
using PT2WeightMap = ankerl::unordered_dense::map<size_t, std::pair<double, double>>;

/// @brief Screening criteria for selected CI
enum class ScreeningCriterion { HBCI, eHBCI };

/// @brief Energy correction method for selected CI
enum class EnergyCorrection { PT2, Variational };

/// @brief Energy correction regularization method
enum class PT2Regularizer { None, Shift, DSRG };

/// @brief Assign a string to one of `num_batches` batches
/// @param s The string to assign
/// @param num_batches The number of batches (must be > 0)
/// @return The batch index in [0, num_batches)
template <size_t N> inline size_t batch_of(const StringImpl<N>& s, size_t num_batches) {
    // the hash returns just returns the string for Norb == 64
    // so hash % num_batches directly would distribute determinants
    // by the occupation of the lowest few orbitals, leading to load imbalance.
    // Add a pass through a mixer to send determinants equally to all batches.
    uint64_t x = splitmix64(static_cast<uint64_t>(typename StringImpl<N>::Hash()(s)));
    return static_cast<size_t>(x % num_batches);
}

/// @brief A helper class for selected CI methods such as CIPSI and HBCI
/// This class manages selection and sigma vector computation for selected CI methods.
class SelectedCIHelper {
  public:
    // == Class Constructor ==
    /// @brief Construct a SelectedCIHelper object
    /// @param norb Number of orbitals
    /// @param dets The initial determinants in the variational space
    /// @param c The initial CI coefficients for the determinants (shape: (n_dets, n_roots))
    /// @param E Hamiltonian scalar energy
    /// @param H One-electron integrals (shape: (n_orb, n_orb))
    /// @param V Two-electron integrals in physicist notation (shape: (n_orb, n_orb, n_orb, n_orb))
    /// @param log_level Logging level
    /// @param screening_criterion "hbci" or "ehbci" for heat-bath or energy heat-bath
    /// @param frozen_creation List of orbitals that cannot be created into
    /// @param frozen_annihilation List of orbitals that cannot be annihilated from
    SelectedCIHelper(size_t norb, const std::vector<Determinant>& dets, np_matrix& c, double E,
                     np_matrix& H, np_tensor4& V, int log_level = 3,
                     const std::string& screening_criterion = "hbci",
                     const std::vector<size_t>& frozen_creation = {},
                     const std::vector<size_t>& frozen_annihilation = {});

    // == Class Public Methods ==

    /// @brief Return the determinants in the variational space
    const std::vector<Determinant>& variational_dets() const { return dets_; }

    /// @brief Compute the Hamiltonian matrix element between two determinants.
    /// @param dets The list of determinants
    /// @param I The index of the first determinant
    /// @param J The index of the second determinant
    /// @return The Hamiltonian matrix element <I|H|J>
    double slater_rules(const std::vector<Determinant>& dets, size_t I, size_t J) const {
        if (I == J) {
            return slater_rules_.energy(dets[I]);
        }
        return slater_rules_.slater_rules(dets[I], dets[J]);
    }

    /// @brief Set the Hamiltonian integrals
    /// @param E New Hamiltonian scalar energy, or nullopt to keep the current value
    /// @param H New one-electron integrals, or nullopt to keep the current value
    /// @param V New two-electron integrals in physicist notation, or nullopt to keep the
    ///        current value
    /// @note This method also updates slater_rules and det_energies.
    void set_Hamiltonian(std::optional<double> E = std::nullopt,
                         std::optional<np_matrix> H = std::nullopt,
                         std::optional<np_tensor4> V = std::nullopt);

    /// @brief Set the CI coefficients
    /// @param c The CI coefficients for the determinants (shape: (n_dets, n_roots))
    void set_c(np_matrix& c);

    /// @brief Set the energy of the roots (as computed externally by the Davidson solver)
    void set_energies(np_vector e);

    /// @brief Set the number of batches per thread for parallelization
    void set_num_batches_per_thread(size_t n) { num_batches_per_thread_ = n; }

    /// @brief Set the orbital that should be excluded from the list of creation operators
    void set_frozen_creation(const std::vector<size_t>& frozen_creation);

    /// @brief Set the orbital that should be excluded from the list of annihilation operators
    void set_frozen_annihilation(const std::vector<size_t>& frozen_annihilation);

    /// @brief Set the screening criterion (hbci or ehbci)
    void set_screening_criterion(const std::string& criterion);

    /// @brief Set the energy correction method (variational or pt2)
    void set_energy_correction(const std::string& correction);

    /// @brief Set the PT2 regularization method (none, shift, dsrg)
    void set_pt2_regularizer(const std::string& regularizer, double strength = 0.5);

    /// @return The energies of the roots
    const std::vector<double>& energies() const { return root_energies_; }

    /// @return The PT2 energy contributions of the roots due to the new variational determinants
    const std::vector<double>& ept2_var() const { return ept2_var_; }

    /// @return The PT2 energy contributions of the roots due to the determinant excluded
    const std::vector<double>& ept2_pt() const { return ept2_pt_; }

    /// @return The number of determinants in the variational space
    const size_t num_dets_var() const { return dets_.size(); }

    /// @return The number new variational determinants added in the last selection step
    size_t num_new_dets_var() const { return num_new_dets_var_; }

    /// @return The number new PT2 determinants added in the last selection step
    size_t num_new_dets_pt2() const { return num_new_dets_pt2_; }

    /// @return The time taken for the last selection step
    double selection_time() const { return selection_time_; }

    /// @brief Perform HBCI selection with a reference implementation
    /// @param var_threshold The threshold for variational selection
    /// @param pt2_threshold The threshold for PT2 selection
    void select_hbci_ref(double var_threshold, double pt2_threshold);

    /// @brief Perform HBCI selection with an optimized batch implementation
    /// @param var_threshold The threshold for variational selection
    /// @param pt2_threshold The threshold for PT2 selection
    void select_hbci(double var_threshold, double pt2_threshold);

    /// @brief Compute the second-order correction deterministically for the current variational
    /// space and CI coefficients
    /// @param eps2 Contributions whose |coupling * c| does not exceed this are excluded
    /// @param num_batches Number of batches to split the external space into, which bounds the
    /// memory held at any one time; the result does not depend on it
    ///
    /// Unlike the correction reported by select_hbci, this does not modify the variational space
    /// and does not split the result by whether a determinant would have been selected.
    void compute_pt2_determ(double eps2, size_t num_batches);

    /// @brief Compute the second-order correction with the three-step semistochastic algorithm
    /// @param eps2 The target threshold, reached by the stochastic step
    /// @param eps2_pseudostoch The threshold reached by the pseudo-stochastic step, at least eps2
    /// @param eps2_determ The threshold reached by the deterministic step, at least
    /// eps2_pseudostoch
    /// @param num_batches Number of batches for the deterministic and pseudo-stochastic steps
    /// @param min_batches_pseudostoch Batches the pseudo-stochastic step evaluates before it may
    /// stop. At least two are needed for it to have a spread to measure.
    /// @param target_error The error the pseudo-stochastic step aims for, as a fraction of which
    /// its stopping rule is expressed
    /// @param num_batches_stoch Number of batches the stochastic step splits its space into
    /// @param batches_per_sample Batches evaluated per sample, scaled up by their sampled fraction
    /// @param num_samples Number of stochastic samples, or zero to skip the stochastic step
    /// @param sample_size Determinants drawn with replacement per sample
    /// @param seed Seed for the sampling, which is otherwise reproducible
    ///
    /// Li et al., J. Chem. Phys. 149, 214110 (2018), Eq. 11. The correction is a telescoping sum
    /// whose first term is deterministic, whose second extrapolates from a subset of batches, and
    /// whose third is estimated from samples of the variational space. Each of the last two is a
    /// difference between two thresholds evaluated in a single pass, so the two channels share
    /// their randomness and it cancels between them.
    void compute_pt2_semistoch(double eps2, double eps2_pseudostoch, double eps2_determ,
                               size_t num_batches, size_t min_batches_pseudostoch,
                               double target_error, size_t num_batches_stoch,
                               size_t batches_per_sample, size_t num_samples, size_t sample_size,
                               uint64_t seed);

    /// @return The second-order correction for each root from the last compute_pt2 call
    const std::vector<double>& ept2() const { return ept2_; }

    /// @return The standard deviation of the correction for each root, zero when deterministic
    const std::vector<double>& ept2_stddev() const { return ept2_stddev_; }

    /// @return The deterministic term of the last semistochastic correction
    const std::vector<double>& ept2_determ() const { return ept2_determ_; }

    /// @return The pseudo-stochastic term of the last semistochastic correction
    const std::vector<double>& ept2_pseudostoch() const { return ept2_pseudostoch_; }

    /// @return The stochastic term of the last semistochastic correction
    const std::vector<double>& ept2_stoch() const { return ept2_stoch_; }

    /// @return The standard deviation of the pseudo-stochastic term
    const std::vector<double>& ept2_pseudostoch_stddev() const { return ept2_pseudostoch_stddev_; }

    /// @return The standard deviation of the stochastic term
    const std::vector<double>& ept2_stoch_stddev() const { return ept2_stoch_stddev_; }

    /// @return The number of batches the pseudo-stochastic step evaluated
    size_t num_pseudostoch_batches() const { return num_pseudostoch_batches_; }

    /// @return The number of external determinants included in the last compute_pt2 call
    size_t num_pt2_dets() const { return num_pt2_dets_; }

    /// @return The wall time of the last compute_pt2 call
    double pt2_time() const { return pt2_time_; }

    /// @brief Compute the diagonal of the Hamiltonian matrix
    /// @return A vector of the diagonal elements of the Hamiltonian matrix
    np_vector Hdiag() const;

    /// @brief Apply the Hamiltonian to a given basis and sigma vectors
    /// @param basis The coefficients of the determinants
    /// @param sigma The coefficients of the sigma vector
    void Hamiltonian(np_vector basis, np_vector sigma) const;

    /// @brief Compute the expectation value of S^2 for each root
    /// @return A vector of <S^2> values for each root
    std::vector<double> compute_spin2() const;

    /// @brief Compute the alpha one-electron reduced density matrix
    /// @param left_root The left-hand side root index
    /// @param right_root The right-hand side root index
    /// @return The one-electron reduced density matrix stored as
    ///        gamma(alpha)[p][q] = <L| a^+_p a_q |R> with p,q orbitals of spin alpha
    /// @note If the number of orbitals is 0, a matrix of shape (0, 0) is returned
    np_matrix compute_a_1rdm(size_t left_root, size_t right_root) const;

    /// @brief Compute the beta one-electron reduced density matrix
    /// @param left_root The left-hand side root index
    /// @param right_root The right-hand side root index
    /// @return The one-electron reduced density matrix stored as
    ///        gamma(beta)[p][q] = <L| b^+_p b_q |R> with p,q orbitals of spin beta
    /// @note If the number of orbitals is 0, a matrix of shape (0, 0) is returned
    np_matrix compute_b_1rdm(size_t left_root, size_t right_root) const;

    /// @brief Compute the spin-free one-electron reduced density matrix
    /// @param left_root The left-hand side root index
    /// @param right_root The right-hand side root index
    /// @return The spin-free one-electron reduced density matrix stored as
    ///        Gamma[p][q] = gamma(alpha)[p][q] + gamma(beta)[p][q]
    np_matrix compute_sf_1rdm(size_t left_root, size_t right_root) const;

    /// @brief Compute the alpha-alpha two-electron reduced density matrix
    /// @param left_root The left-hand side root index
    /// @param right_root The right-hand side root index
    /// @return The alpha-alpha two-electron reduced density matrix stored in a packed format as
    ///         Gamma_aa[pq][rs] = <L| a^+_p a^+_q a_s a_r |R> with p>q and r>s
    /// @note If the number of orbitals is less than 2, a matrix of shape (0, 0) is returned
    np_matrix compute_aa_2rdm(size_t left_root, size_t right_root) const;

    /// @brief Compute the beta-beta two-electron reduced density matrix
    /// @param left_root The left-hand side root index
    /// @param right_root The right-hand side root index
    /// @return The beta-beta two-electron reduced density matrix stored in a packed format as
    ///         Gamma_bb[pq][rs] = <L| b^+_p b^+_q b_s b_r |R> with p>q and r>s
    /// @note If the number of orbitals is less than 2, a matrix of shape (0, 0) is returned
    np_matrix compute_bb_2rdm(size_t left_root, size_t right_root) const;

    /// @brief Compute the alpha-beta two-electron reduced density matrix
    /// @param left_root The left-hand side root index
    /// @param right_root The right-hand side root index
    /// @return The alpha-beta two-electron reduced density matrix stored as
    ///         Gamma_ab[p][q][r][s] = <L| a^+_p b^+_q b_s a_r |R> with p,r orbitals of spin alpha
    ///         and q,s orbitals of spin beta
    /// @note If the number of orbitals is 0, a tensor of shape (0, 0, 0, 0) is returned
    np_tensor4 compute_ab_2rdm(size_t left_root, size_t right_root) const;

    /// @brief Compute the spin-free two-electron reduced density matrix
    /// @param left_root The left-hand side root index
    /// @param right_root The right-hand side root index
    /// @return The spin-free two-electron reduced density matrix stored as
    ///         Gamma_sf[p][q][r][s] = Gamma_aa[pq][rs] + Gamma_bb[pq][rs] + Gamma_ab[p][r][q][s]
    np_tensor4 compute_sf_2rdm(size_t left_root, size_t right_root) const;

    /// @brief Compute the alpha transition one-electron reduced density matrix
    /// @param helper_right The right-hand side SelectedCIHelper
    /// @param left_root The left-hand side root index
    /// @param right_root The right-hand side root index
    /// @return The one-electron transition reduced density matrix stored as
    ///        gamma(alpha)[p][q] = <L| a^+_p a_q |R> with p,q orbitals of spin alpha
    /// @note If the number of orbitals is 0, a matrix of shape (0, 0) is returned
    np_matrix compute_a_1trdm(const SelectedCIHelper& helper_right, size_t left_root,
                              size_t right_root) const;

    /// @brief Compute the beta one-electron transition reduced density matrix
    /// @param helper_right The right-hand side SelectedCIHelper
    /// @param left_root The left-hand side root index
    /// @param right_root The right-hand side root index
    /// @return The one-electron transition reduced density matrix stored as
    ///        gamma(beta)[p][q] = <L| b^+_p b_q |R> with p,q orbitals of spin beta
    /// @note If the number of orbitals is 0, a matrix of shape (0, 0) is returned
    np_matrix compute_b_1trdm(const SelectedCIHelper& helper_right, size_t left_root,
                              size_t right_root) const;

    /// @brief Compute the spin-free transition one-electron reduced density matrix
    /// @param helper_right The right-hand side SelectedCIHelper
    /// @param left_root The left-hand side root index
    /// @param right_root The right-hand side root index
    /// @return The spin-free one-electron reduced density matrix stored as
    ///        gamma(sf)[p][q] = gamma(alpha)[p][q] + gamma(beta)[p][q]
    /// @note If the number of orbitals is 0, a matrix of shape (0, 0) is returned
    np_matrix compute_sf_1trdm(const SelectedCIHelper& helper_right, size_t left_root,
                               size_t right_root) const;

  private:
    // == Class Private Methods ==
    /// @brief Compute the energies of all determinants in the variational space
    void compute_det_energies();

    /// @brief Prepare the string lists for fast Hamiltonian application
    void prepare_strings();

    /// @brief Update the orbital energies, one- and two-electron integrals
    void update_orbital_energies();

    /// @brief Update the sorted two-electron integrals for fast Hamiltonian application
    void update_hbci_ints();

    /// @brief Reusable working buffers for generate_contributions
    ///
    /// Owned by the calling thread. Held separately from the state a particular caller accumulates
    /// into, so that callers keeping entirely different per-determinant state can still share the
    /// gather buffers.
    struct ContributionScratch {
        /// @brief Largest |c| over all roots for each determinant of the current alpha string
        std::vector<double> abs_c_max;
        /// @brief Coefficients of the current alpha string's determinants, as
        /// c_block[k * nroots + r]
        std::vector<double> c_block;
        /// @brief Scratch occupation vectors for alpha/beta occupied/virtual
        std::vector<size_t> aocc, bocc, avir, bvir;
    };

    /// @brief Reusable working buffers for select_hbci_batch
    struct SelectHbciScratch {
        /// @brief Maps each external determinant to the starting index of its coefficient block
        DetRootMap map;
        /// @brief The coupling <det|H|Psi_r> of each external determinant to each root, summed
        /// over every parent that reaches it, as coeffs[idx + r]
        std::vector<double> coeffs;
        /// @brief One flag per external determinant, indexed as promoted[idx / nroots], set when
        /// at least one of its contributions exceeds var_threshold and it therefore will join the
        /// variational space in the next iteration
        std::vector<uint8_t> promoted;
        /// @brief Buffers for the contribution generator that drives the selection
        ContributionScratch conn;
    };

    /// @brief Reusable working buffers for the perturbative batch routines
    struct Pt2Scratch {
        /// @brief Maps each external determinant to the start of its block in slots
        DetRootMap map;
        /// @brief Per-root accumulators for each external determinant. The number of slots per
        /// determinant depends on the routine: one channel for the deterministic correction, two
        /// for a difference between thresholds, three for the stochastic estimator.
        std::vector<double> slots;
        /// @brief Buffers for the contribution generator
        ContributionScratch conn;
    };

    /// @brief Compute the energy contribution for a given determinant
    double compute_delta_ept2(double delta, double v) const;

    /// @brief The factor multiplying v * v in the second-order correction
    ///
    /// This deliberately has no variational case. The stochastic step estimates v * v rather than
    /// v, which is unbiased only for a correction linear in it; the variational correction is
    /// concave in v * v and would acquire a bias that grows as the sample shrinks.
    double pt2_denominator(double delta) const;

    /// @brief Sum the second-order correction over the external determinants of one batch
    /// @param out Accumulates the correction for each root
    /// @param num_dets Accumulates the number of external determinants
    void pt2_determ_batch(Pt2Scratch& s, double eps2, size_t num_batches, size_t batch_id,
                          const DetSet& existing_dets, std::span<double> out,
                          size_t& num_dets) const;

    /// @brief Sum the correction between two thresholds over the external determinants of one batch
    /// @param eps_tight The threshold the tight channel applies
    /// @param eps_loose The threshold the loose channel applies, at least eps_tight
    /// @param out Accumulates the difference between the two thresholds for each root
    ///
    /// The contributions between the two thresholds accumulate apart from the rest, in a single
    /// pass over a shared map, so equal thresholds leave that band empty and the difference
    /// exactly zero.
    void pt2_difference_batch(Pt2Scratch& s, double eps_tight, double eps_loose, size_t num_batches,
                              size_t batch_id, const DetSet& existing_dets, std::span<double> out,
                              size_t& num_dets) const;

    /// @brief Estimate the correction between two thresholds over one batch, from one sample
    /// @param parent_mask The sampled determinants, one bit each
    /// @param weights The importance weights of each sampled determinant, keyed by its index
    /// @param out Accumulates the unnormalized estimate for each root
    ///
    /// Sharma et al., J. Chem. Theory Comput. 13, 1595 (2017), Eq. 10. The result still has to be
    /// divided by sample_size * (sample_size - 1).
    void pt2_stoch_batch(Pt2Scratch& s, double eps_tight, double eps_loose, size_t num_batches,
                         size_t batch_id, const DetSet& existing_dets,
                         std::span<const uint64_t> parent_mask, const PT2WeightMap& weights,
                         std::span<double> out) const;

    /// @brief Apply the Hamiltonian operator H0, H1a, H1b, H2a, H2b, H2ab to the basis and
    /// accumulate the result in sigma
    /// @param basis
    /// @param sigma
    void H0(std::span<double> basis, std::span<double> sigma) const;
    void H1a(std::span<double> basis, std::span<double> sigma) const;
    void H1b(std::span<double> basis, std::span<double> sigma) const;
    void H2a(std::span<double> basis, std::span<double> sigma) const;
    void H2b(std::span<double> basis, std::span<double> sigma) const;
    void H2ab(std::span<double> basis, std::span<double> sigma) const;

    /// @brief Find matching determinants for the given excitation and accumulate their
    /// contributions to the sigma vector
    void find_matching_dets(std::span<double> basis, std::span<double> sigma,
                            const SelectedCIStrings& list, size_t i, size_t j,
                            double int_sign) const;

    /// @brief Enumerate the contributions that the variational space makes to the external
    /// determinants of one batch, and hand each to an accumulator
    /// @param s Working buffers owned by the calling thread
    /// @param prefilter An upper bound below which a contribution cannot survive, used only to
    /// skip work: sorted integral lists break on it and all-zero blocks are dropped. It never
    /// decides whether a contribution counts, which is left to acc.
    /// @param num_batches The total number of batches
    /// @param batch_id The batch index to process
    /// @param parent_mask One bit per variational determinant, packed 64 to a word. A determinant
    /// whose bit is clear makes no contributions. Pass an empty span to use the whole space.
    /// @param acc Called as acc(det, c_parent, det_index, coupling, criterion) once per
    /// contribution, where `coupling` carries the excitation sign and `criterion` is the screening
    /// value, which is not |coupling| under the eHBCI criterion
    ///
    /// An external determinant reached by several parents produces several calls, one per parent.
    /// Batch membership is decided by the external determinant alone, so all of them fall in the
    /// same batch and an accumulator can sum them before squaring.
    ///
    /// The mask is a bitset rather than a modified copy of the coefficients because the stochastic
    /// PT2 step draws a new parent set per sample per thread: at ten million determinants and ten
    /// roots a coefficient copy costs hundreds of megabytes per thread against about one megabyte
    /// for the bitset.
    ///
    /// The definition lives in sci_helper_contributions.hpp.
    template <class Acc>
    void generate_contributions(ContributionScratch& s, double prefilter, size_t num_batches,
                                size_t batch_id, std::span<const uint64_t> parent_mask,
                                Acc&& acc) const;

    /// @brief Enumerate the determinants of one batch that are connected to the variational space
    /// and accumulate their couplings
    /// @param s Working buffers owned by the calling thread, cleared on entry
    /// @param var_threshold Connections above this promote their determinant into the variational
    /// space. Must not be negative.
    /// @param pt2_threshold Connections whose criterion does not exceed this are discarded. Must
    /// not be negative.
    /// @param num_batches The total number of batches
    /// @param batch_id The batch index to process
    /// @param existing_dets The set of determinants already in the variational space to skip
    /// @note Batch membership is decided by the external determinant alone, so every parent
    /// that reaches a given determinant is guaranteed to be visited in the same batch
    void select_hbci_batch(SelectHbciScratch& s, double var_threshold, double pt2_threshold,
                           size_t num_batches, size_t batch_id, const DetSet& existing_dets);

    /// @brief Compute the expectation value of S^2 for a given batch of determinants
    /// @param num_batches The total number of batches
    /// @param batch_id The batch index to process
    std::vector<double> spin2_batch(size_t num_batches, size_t batch_id) const;

    /// @brief Find matching determinants for the given excitation and compute their
    /// contributions to the one-electron reduced density matrix
    double find_matching_dets_1rdm(size_t left_root, size_t right_root,
                                   const SelectedCIStrings& list, size_t i, size_t j,
                                   double sign) const;

    np_matrix compute_s_1trdm(const SelectedCIHelper& helper_right, size_t left_root,
                              size_t right_root, Spin spin) const;

    /// @brief Find matching determinants for the given excitation and compute their
    /// contributions to the one-electron transition reduced density matrix
    /// @param left_root The left-hand side root index (in the left SelectedCIHelper)
    /// @param right_root The right-hand side root index (in the right SelectedCIHelper)
    /// @param left_list The list of determinants for the left state
    /// @param right_list The list of determinants for the right state
    /// @param i The index of the excitation in the left list
    /// @param j The index of the excitation in the right list
    /// @param sign
    double find_matching_dets_1trdm(size_t left_root, size_t right_root,
                                    const SelectedCIStrings& left_list,
                                    const SelectedCIStrings& right_list,
                                    const std::vector<double>& left_c,
                                    const std::vector<double>& right_c, size_t left_nroots,
                                    size_t right_nroots, size_t i, size_t j, double sign) const;

    // == Class Private Variables ==

    /// @brief Threshold for integral screening
    static constexpr double integral_threshold = 1e-12;

    /// @brief Screening criterion for selected CI
    ScreeningCriterion screening_criterion_ = ScreeningCriterion::HBCI; // Default to HBCI screening

    /// @brief Energy correction method for selected CI
    EnergyCorrection energy_correction_ = EnergyCorrection::PT2; // Default to PT2 correction

    /// @brief PT2 regularization method
    PT2Regularizer pt2_regularizer_ = PT2Regularizer::None; // Default to no regularization
    double pt2_regularizer_strength_ = 0.0;                 // Default strength

    /// @brief logging level for the class
    int log_level_ = 3;

    /// @brief Number of batches per thread for parallelization
    size_t num_batches_per_thread_ = 1;

    /// @brief Number of orbitals
    const size_t norb_;

    /// @brief Number of spatial orbitals squared
    const size_t norb2_;
    /// @brief Number of spatial orbitals cubed
    const size_t norb3_;

    /// @brief Number of alpha electrons
    size_t na_;
    /// @brief Number of beta electrons
    size_t nb_;

    /// @brief The scalar energy
    double E_;

    /// @brief The Slater rules for the current set of determinants
    SlaterRules slater_rules_;

    /// @brief The mask that controls which spatial orbitals cannot be created into.
    String frozen_creation_mask_ = String::zero();

    /// @brief The mask that controls which spatial orbitals cannot be annihilated from.
    String frozen_annihilation_mask_ = String::zero();

    /// @brief Orbital energies: e[p] = <p|H|p>
    std::vector<double> epsilon_;
    /// @brief One-electron integrals: H[p][q] = <p|H|q> = h_pq
    std::vector<double> h_;
    /// @brief Two-electron integrals: V[p][q][r][s] = <pq|rs> = (pr|qs)
    std::vector<double> v_;
    /// @brief Two-electron integrals: V[p][q][r][s] = <pq||rs> = (pr|qs) - (ps|qr)
    std::vector<double> v_a_;

    /// @brief Sorted antisymmetrized two-electron integrals for fast HBCI selection (two hole
    /// indices), filled only for p < q, each list holding only r < s
    std::vector<std::vector<std::tuple<double, double, u_int32_t, u_int32_t>>> va_sorted_;

    /// @brief Sorted antisymmetrized two-electron integrals for HBCI selection (hole-particle
    /// indices)
    std::vector<std::vector<std::tuple<double, double, u_int32_t, u_int32_t>>> vab_sorted_;

    /// @return Return the one-electron integral <i|h|j>
    inline const double& h(std::size_t i, std::size_t j) const noexcept {
        return h_[i * norb_ + j];
    }

    /// @return Return the two-electron integral <pq|rs>
    inline const double& V(std::size_t p, std::size_t q, std::size_t r,
                           std::size_t s) const noexcept {
        return v_[p * norb3_ + q * norb2_ + r * norb_ + s];
    }

    /// @return Return the antisymmetrized two-electron integral <pq||rs>
    inline const double& Va(std::size_t p, std::size_t q, std::size_t r,
                            std::size_t s) const noexcept {
        return v_a_[p * norb3_ + q * norb2_ + r * norb_ + s];
    }

    inline bool creation_allowed(std::size_t orbital) const noexcept {
        return !frozen_creation_mask_.get_bit(orbital);
    }

    inline bool creation_allowed(std::size_t orbital1, std::size_t orbital2) const noexcept {
        return creation_allowed(orbital1) && creation_allowed(orbital2);
    }

    inline bool annihilation_allowed(std::size_t orbital) const noexcept {
        return !frozen_annihilation_mask_.get_bit(orbital);
    }

    inline bool annihilation_allowed(std::size_t orbital1, std::size_t orbital2) const noexcept {
        return annihilation_allowed(orbital1) && annihilation_allowed(orbital2);
    }

    /// @brief The number of roots to compute
    size_t nroots_;
    /// @brief The initial guess for the CI coefficients
    np_matrix c_guess_;
    /// @brief The initial guess for the determinants
    std::vector<Determinant> guess_dets_;

    /// @brief The variational determinants
    std::vector<Determinant> dets_;
    /// @brief The energies of the determinants in the variational space
    std::vector<double> det_energies_;
    /// @brief The CI coefficients of the determinants in the variational space
    /// Stored as a flat vector of size dets_.size() * nroots_, where the coefficients for each
    /// root are stored contiguously. E.g., the coefficient for determinant i and root r is at
    /// index i * nroots_ + r.
    std::vector<double> c_;

    /// @brief The alpha and beta strings for the determinants in the variational space
    SelectedCIStrings ab_list_;
    /// @brief The largest number of determinants sharing one alpha string in ab_list_
    size_t max_block_size_ = 0;
    /// @brief The beta and alpha strings for the determinants in the variational space
    SelectedCIStrings ba_list_;

    /// @brief The energies of the roots
    std::vector<double> root_energies_;
    /// @brief The perturbative energy contributionsdue to the new variational determinants
    std::vector<double> ept2_var_;
    /// @brief The perturbative energy contributions due to the determinants excluded
    std::vector<double> ept2_pt_;

    /// @brief The second-order correction for each root from the last compute_pt2 call
    std::vector<double> ept2_;
    /// @brief The standard deviation of that correction for each root
    std::vector<double> ept2_stddev_;
    /// @brief The three terms of the last semistochastic correction, which sum to ept2_
    std::vector<double> ept2_determ_;
    std::vector<double> ept2_pseudostoch_;
    std::vector<double> ept2_stoch_;
    /// @brief The standard deviations of the two estimated terms
    std::vector<double> ept2_pseudostoch_stddev_;
    std::vector<double> ept2_stoch_stddev_;
    /// @brief The number of batches the pseudo-stochastic step evaluated
    size_t num_pseudostoch_batches_ = 0;
    /// @brief The number of external determinants included in the last compute_pt2 call
    size_t num_pt2_dets_ = 0;
    /// @brief The wall time of the last compute_pt2 call
    double pt2_time_ = 0.0;

    /// @brief The number of new variational determinants added in the last selection step
    size_t num_new_dets_var_ = 0;
    /// @brief The number of new PT2 determinants added in the last selection step
    size_t num_new_dets_pt2_ = 0;

    /// @brief Time taken for the last selection step
    double selection_time_ = 0.0;
};

} // namespace forte2
