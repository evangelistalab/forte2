import time
from dataclasses import dataclass, field
from itertools import combinations
from typing import ClassVar, Literal

import numpy as np

from forte2.lib import det, cpp_helpers
from forte2.lib.cpp_helpers import get_num_threads
from forte2.lib.det import Determinant, Configuration, SlaterRules
from forte2.lib.ci_helpers import SelectedCIHelper, CIStrings
from forte2.helpers.table import AsciiTable
from forte2.state import State, MOSpace
from forte2.symmetry.sym_utils import irrep_product
from forte2.helpers.comparisons import approx
from forte2.helpers.davidsonliu import DavidsonLiuSolver
from forte2.base_classes import DeterminantCIBase
from forte2.params import SelectedCIParams, DavidsonLiuParams
from forte2.helpers import logger
from forte2.jkbuilder import RestrictedMOIntegrals
from forte2.ci.ci_utils import (
    orthonormalize_guesses,
    pretty_print_ci_summary,
    validate_single_state_rdm,
    make_cumulant_from_rdms,
    unpack_sd_rdm,
)


@dataclass
class _SelectedCISingleStateSolver:
    """
    A general selected configuration interaction (CI) solver class for a single `State`.
    Although possible, is not recommended to instantiate this class directly.
    Consider using the `SelectedCISolver` class instead.

    Parameters
    ----------
    sci_params : SelectedCIParams, optional
        Parameters for the selected CI solver.
    davidson_liu_params : DavidsonLiuParams, optional
        Parameters for the Davidson-Liu eigensolver.
    mo_space : MOSpace
        Specifies the GASes and core orbitals.
    state : State
        The electronic state for which the CI is solved.
    ints : RestrictedMOIntegrals
        The molecular orbital integrals for the system.
    nroot : int
        The number of roots to compute.
    do_test_rdms : bool, optional, default=False
        If True, compute and test the reduced density matrices (RDMs) after the CI calculation.
    log_level : int, optional
        The logging level for the CI solver. Defaults to ``logger.VERBOSITY_DEBUG``.
    die_if_not_converged : bool, optional, default=False
        If True, raise an error if the CI solver does not converge.
    ci_vector_guess : list, optional
        The initial CI vectors of this state, as ``DeterminantCIBase`` processes them: one
        ``(absolute_root, {Determinant: coefficient})`` tuple per root. The guess
        determinants make up the initial determinant space. If
        ``sci_params.do_spin_penalty`` is True, a spin-impure guess keeps only its
        component of the target multiplicity. Each guess is normalized.
    guess_dets : list[Determinant], optional
        The candidate determinants for the initial determinant space of this state. If
        None, the candidates are generated from the occupation windows.
    pinned_guess_dets : list[Determinant], optional
        Determinants that always join the initial determinant space of this state.

    Attributes
    ----------
    eigensolver : DavidsonLiuSolver
        The eigensolver used to find the roots of the CI problem.
    E (evals) : NDArray
        The eigenvalues (energies) of the CI problem.
    evecs : NDArray
        The eigenvectors (CI coefficients) of the CI problem.

    """

    ### Init attributes
    sci_params: SelectedCIParams = field(default_factory=SelectedCIParams)
    davidson_liu_params: DavidsonLiuParams = field(default_factory=DavidsonLiuParams)
    mo_space: MOSpace = field(default=None)
    state: State = field(default=None)
    ints: RestrictedMOIntegrals = field(default=None)
    nroot: int = field(default=1)
    active_orbsym: list[list[int]] = field(default_factory=list)
    do_test_rdms: bool = False
    die_if_not_converged: bool = False
    log_level: int = logger.VERBOSITY_DEBUG
    ci_vector_guess: list | None = None
    guess_dets: list | None = None
    pinned_guess_dets: list | None = None

    ### Non-init attributes
    ci_builder_memory: int = field(default=1024, init=False)  # in MB
    first_run: bool = field(default=True, init=False)
    executed: bool = field(default=False, init=False)

    ### Representation hooks, overridden by _RelSelectedCISingleStateSolver
    two_component: ClassVar[bool] = False
    dtype: ClassVar[type] = float
    _allowed_algorithms: ClassVar[tuple] = ("iterative", "exact")
    _allowed_pt2_algorithms: ClassVar[tuple] = ("deterministic", "semistochastic")

    def __post_init__(self):
        self.norb = self.mo_space.nactv
        self.ncore = self.mo_space.ncore + self.mo_space.nfrozen_core
        self.ngas = self.mo_space.ngas
        self.gas_min = self.state.gas_min
        self.gas_max = self.state.gas_max
        self.eigensolver = None
        spaces = self.active_orbsym or [[0] * self.norb]
        self._orbital_irreps = [h for space in spaces for h in space]
        self._check_guess_symmetry = not self.two_component and (
            self.state.symmetry != 0 or any(self._orbital_irreps)
        )

        assert self.sci_params.ci_algorithm.lower() in self._allowed_algorithms, (
            f"{type(self).__name__} supports CI algorithms "
            f"{self._allowed_algorithms}. Got '{self.sci_params.ci_algorithm}'."
        )
        assert self.sci_params.pt2_algorithm in self._allowed_pt2_algorithms, (
            f"{type(self).__name__} supports PT2 algorithms "
            f"{self._allowed_pt2_algorithms}. Got '{self.sci_params.pt2_algorithm}'."
        )

    def _make_sci_helper(self):
        """Build the C++ selected CI helper that owns selection and the sigma build."""
        return SelectedCIHelper(
            self.norb,
            self.guess_determinants,
            self.guess_c,
            self.ints.E,
            self.ints.H,
            self.ints.V,
            self.log_level,
            self.sci_params.screening_criterion,
            self.sci_params.frozen_creation,
            self.sci_params.frozen_annihilation,
        )

    def _compute_spin2(self):
        """Return <S^2> for each root. Overridden in the two-component solver, where spin is
        not a good quantum number and the helper does not expose compute_spin2."""
        return self.sci_helper.compute_spin2()

    def _sci_solver_startup(self):
        # Create an initial guess
        (
            self.guess_determinants,
            self.guess_c,
            self.guess_energies,
            self.project_out,
        ) = self._initial_guess()
        self.evecs = self.guess_c.copy()

        self.ndet = len(self.guess_determinants)
        logger.log(f"Number of determinants: {self.ndet}", self.log_level)

    def _update_sci_helper_ints(self):
        """Push the current active-space integrals into the existing sci helper."""
        self.sci_helper.set_Hamiltonian(self.ints.E, self.ints.H, self.ints.V)

    def run(self):
        if not self.executed:
            self._sci_solver_startup()
            # Create the selected CI helper to manage the selected CI procedure
            self.sci_helper = self._make_sci_helper()
        else:
            # Reuse the existing helper (e.g. across MCSCF/DSRG iterations) instead of
            # reconstructing it: guess_determinants/guess_c at this point already equal the
            # helper's own dets_/c_ from the end of the previous run, so only the integrals
            # it holds need to be refreshed.
            self._update_sci_helper_ints()

        self.sci_helper.set_energies(self.guess_energies)
        self.sci_helper.set_num_batches_per_thread(
            self.sci_params.num_batches_per_thread
        )
        self.sci_helper.set_energy_correction(self.sci_params.energy_correction)
        self.sci_helper.set_pt2_regularizer(
            self.sci_params.pt2_regularizer.lower(),
            self.sci_params.pt2_regularizer_strength,
        )

        var_threshold = self.sci_params.var_threshold
        pt2_threshold = self.sci_params.pt2_threshold
        pt2_every_cycle = self.sci_params.pt2_every_cycle
        # A determinant is promoted only through a connection above var_threshold, so a cycle that
        # only has to find the determinants to add can screen at var_threshold.
        cycle_pt2_threshold = pt2_threshold if pt2_every_cycle else var_threshold
        # True once a cycle has swept at pt2_threshold with the final CI coefficients
        final_sweep_done = False
        # True once a diagonalization in this run has converged
        ci_converged = False

        old_evals = None
        for cycle in range(self.sci_params.maxcycle):
            logger.log(f"\n{'=' * 67}", self.log_level)
            logger.log(f"Selected CI Cycle {cycle + 1}", self.log_level)
            logger.log(f"{'=' * 67}", self.log_level)

            logger.log(
                f"Algorithm: {self.sci_params.selection_algorithm}", self.log_level
            )
            logger.log(f"  var_threshold = {var_threshold}", self.log_level)
            logger.log(
                f"  pt2_threshold = {pt2_threshold}"
                + ("" if pt2_every_cycle else " (applied in the final cycle)"),
                self.log_level,
            )

            old_ndets = self.sci_helper.ndets()

            if self.sci_params.selection_algorithm.lower() == "hbci_ref":
                self.sci_helper.select_hbci_ref(
                    var_threshold=var_threshold,
                    pt2_threshold=cycle_pt2_threshold,
                )
            elif self.sci_params.selection_algorithm.lower() == "hbci":
                self.sci_helper.select_hbci(
                    var_threshold=var_threshold,
                    pt2_threshold=cycle_pt2_threshold,
                )
            else:
                raise ValueError(
                    f"Unknown selection algorithm: {self.sci_params.selection_algorithm}"
                )

            num_added = self.sci_helper.num_new_dets_var()

            # These are the CI energies of each root
            self.e_var = np.array(self.sci_helper.energies())
            # These are the expectation values of S^2 for each root computed from the CI vectors
            self.spin2_var = np.array(self._compute_spin2())
            if pt2_every_cycle:
                # These are the PT2 corrections due to the new variational determinants added in this cycle
                self.ept2_var = np.array(self.sci_helper.ept2_var())
                # These are the PT2 corrections due to the new perturbative determinants added in this cycle
                self.ept2_pt = np.array(self.sci_helper.ept2_pt())
                # These are the total energies of each root including the new variational and perturbative contributions
                self.e_tot = self.e_var + self.ept2_var + self.ept2_pt

            summary = "\nSummary of selection:"
            summary += f"\n  {'Initial # of variational determinants:':<40}{old_ndets}"
            summary += f"\n  {'Variational added:':<40}{num_added}"
            summary += (
                f"\n  {'Total variational determinants:':<40}{self.sci_helper.ndets()}"
            )
            if pt2_every_cycle:
                summary += f"\n  {'Perturbatively included:':<40}{self.sci_helper.num_new_dets_pt2()}"
            summary += (
                f"\n  {'Selection time:':<40}{self.sci_helper.selection_time():.3f} s\n"
            )
            logger.log(summary, self.log_level)

            columns = ["Root", "E (CI) [Eh]", "S^2 (CI)"]
            formats = ["{:>4}", "{:>20.12f}", "{:>6.3f}"]
            if pt2_every_cycle:
                columns.append("E (CI) + E (PT2) [Eh]")
                formats.append("{:>20.12f}")
            table = AsciiTable(columns=columns, formats=formats)

            logger.log(table.header(), self.log_level)
            for r in range(self.nroot):
                row = [r, self.e_var[r], self.spin2_var[r]]
                if pt2_every_cycle:
                    row.append(self.e_tot[r])
                logger.log(table.row(*row), self.log_level)
            logger.log(table.footer(), self.log_level)

            if num_added == 0 and ci_converged:
                # Nothing was added, so the variational space and the CI vectors of the
                # previous cycle are final and there is nothing left to diagonalize.
                logger.log(
                    f"Selected CI converged in {cycle + 1} cycles: no determinants were added.",
                    self.log_level,
                )
                # with pt2_every_cycle, this sweep ran at pt2_threshold with those CI vectors
                final_sweep_done = pt2_every_cycle
                break

            self.ndet = self.sci_helper.ndets()
            self.dets = self.sci_helper.dets()
            # Keep determinant guesses aligned with the current CI basis for subsequent reruns.
            self.guess_determinants = list(self.dets)

            self.b_det = np.zeros((self.ndet), dtype=self.dtype)
            self.sigma_det = np.zeros((self.ndet), dtype=self.dtype)

            # Save the current CI vectors as the guess for the next iteration
            # Here we assume that new determinants are added to the end of the list
            # so we can just take the first part of the CI vectors as the guess for the next iteration
            num_guess = min(self.evecs.shape[1], self.nroot)
            self.guess_c = np.zeros((self.ndet, num_guess), dtype=self.dtype)
            self.guess_c[0 : self.evecs.shape[0], 0:num_guess] = self.evecs[
                :, 0:num_guess
            ]

            if self.sci_params.ci_algorithm.lower() == "exact":
                self._do_exact_diagonalization()
            elif self.sci_params.ci_algorithm.lower() == "iterative":
                self._do_iterative_ci()
            else:
                raise ValueError(
                    f"Unknown CI algorithm: {self.sci_params.ci_algorithm}. Must be 'exact' or 'iterative'."
                )

            self.sci_helper.set_c(self.evecs)
            self.sci_helper.set_energies(np.ascontiguousarray(self.evals.real))
            ci_converged = (
                self.sci_params.ci_algorithm.lower() == "exact"
                or self.ndet == 1
                or self.eigensolver.converged
            )

            # fewer roots than requested while ndet < nroot, so compare only like for like
            if old_evals is not None and old_evals.shape == self.evals.shape:
                delta_energy = np.max(np.abs(self.evals - old_evals))
                if delta_energy < self.sci_params.e_tol:
                    logger.log(
                        f"Selected CI converged in {cycle + 1} cycles: largest energy "
                        f"change {delta_energy:.3e} Eh.",
                        self.log_level,
                    )
                    break
            old_evals = self.evals.copy()
        else:
            message = (
                f"Selected CI did not converge in {self.sci_params.maxcycle} cycles."
            )
            if self.die_if_not_converged:
                raise RuntimeError(message)
            logger.log_warning(message)

        if self.sci_params.pt2_algorithm == "semistochastic":
            self._final_semistoch_pt2()
            if self.do_test_rdms:
                self._test_rdms()
            self.executed = True
            return self

        # final selection to update var' and pt2 contributions with the final CI coefficients
        logger.log(f"\n{'=' * 67}", self.log_level)
        logger.log(f"Final Selected CI Cycle", self.log_level)
        logger.log(f"{'=' * 67}", self.log_level)

        logger.log(f"Algorithm: {self.sci_params.selection_algorithm}", self.log_level)
        logger.log(f"  var_threshold = {var_threshold}", self.log_level)
        logger.log(f"  pt2_threshold = {pt2_threshold}", self.log_level)

        if final_sweep_done:
            # The last cycle was this very sweep: same thresholds, same CI coefficients, and
            # no determinant added. Its energies are already stored.
            logger.log(
                "\nThe last cycle already swept at pt2_threshold with the final CI coefficients.\n",
                self.log_level,
            )
        else:
            if self.sci_params.selection_algorithm.lower() == "hbci_ref":
                self.sci_helper.select_hbci_ref(
                    var_threshold=var_threshold,
                    pt2_threshold=pt2_threshold,
                )
            elif self.sci_params.selection_algorithm.lower() == "hbci":
                self.sci_helper.select_hbci(
                    var_threshold=var_threshold,
                    pt2_threshold=pt2_threshold,
                )
            else:
                raise ValueError(
                    f"Unknown selection algorithm: {self.sci_params.selection_algorithm}"
                )

            self.e_var = np.array(self.sci_helper.energies())
            self.ept2_var = np.array(self.sci_helper.ept2_var())
            self.ept2_pt = np.array(self.sci_helper.ept2_pt())
            self.spin2_var = np.array(self._compute_spin2())
            self.e_tot = self.e_var + self.ept2_var + self.ept2_pt

            summary = "\nSummary of selection:"
            summary += (
                f"\n  Variational added:     {self.sci_helper.num_new_dets_var()}"
            )
            summary += (
                f"\n  Perturbative included: {self.sci_helper.num_new_dets_pt2()}"
            )
            summary += f"\n  Total determinants:    {self.sci_helper.ndets()}"
            summary += (
                f"\n  Selection time:        {self.sci_helper.selection_time():.3f} s\n"
            )
            logger.log(summary, self.log_level)

        self.ept2_stddev = np.zeros(self.nroot)

        table = AsciiTable(
            columns=[
                "Root",
                "E (var) [Eh]",
                "S^2 (var)",
                "E (var') [Eh]",
                "E (var'+PT2) [Eh]",
            ],
            formats=["{:>4}", "{:>20.12f}", "{:>6.3f}", "{:>20.12f}", "{:>20.12f}"],
        )

        logger.log(table.header(), self.log_level)
        for r in range(self.nroot):
            logger.log(
                table.row(
                    r,
                    self.e_var[r],
                    self.spin2_var[r],
                    self.e_var[r] + self.ept2_var[r],
                    self.e_tot[r],
                ),
                self.log_level,
            )
        logger.log(table.footer(), self.log_level)

        if self.do_test_rdms:
            self._test_rdms()

        self.executed = True

        return self

    def _final_semistoch_pt2(self):
        """Replace the final selection cycle with the semistochastic correction.

        The final selection cycle exists to refresh the perturbative correction with the converged
        CI coefficients, and it grows the variational space as a side effect. Running it before the
        correction would leave the helper holding determinants with zero coefficients and root
        energies that predate them, so the correction is computed on the converged space instead.
        """
        p = self.sci_params
        num_batches = p.pt2_num_batches_per_thread * get_num_threads()

        logger.log(f"\n{'=' * 67}", self.log_level)
        logger.log("Final Semistochastic PT2", self.log_level)
        logger.log(f"{'=' * 67}", self.log_level)
        logger.log(f"  pt2_threshold             = {p.pt2_threshold}", self.log_level)
        logger.log(
            f"  pt2_threshold_pseudostoch = {p.pt2_threshold_pseudostoch}",
            self.log_level,
        )
        logger.log(
            f"  pt2_threshold_determ      = {p.pt2_threshold_determ}", self.log_level
        )
        logger.log(f"  batches                   = {num_batches}", self.log_level)
        logger.log(
            f"  samples                   = {p.pt2_num_samples} x {p.pt2_sample_size} dets",
            self.log_level,
        )

        self.sci_helper.compute_pt2_semistoch(
            eps2=p.pt2_threshold,
            eps2_pseudostoch=p.pt2_threshold_pseudostoch,
            eps2_determ=p.pt2_threshold_determ,
            num_batches=num_batches,
            min_batches_pseudostoch=p.pt2_min_batches_pseudostoch,
            target_error=p.pt2_target_error,
            num_batches_stoch=p.pt2_num_batches_stoch,
            batches_per_sample=p.pt2_batches_per_sample,
            num_samples=p.pt2_num_samples,
            sample_size=p.pt2_sample_size,
            seed=p.pt2_seed,
        )

        self.e_var = np.array(self.sci_helper.energies())
        # the variational space is untouched here, so the whole correction is perturbative and the
        # split that the selection-fused correction reports does not apply
        self.ept2_var = np.zeros(self.nroot)
        self.ept2_pt = np.array(self.sci_helper.ept2())
        self.ept2_stddev = np.array(self.sci_helper.ept2_stddev())
        self.spin2_var = np.array(self._compute_spin2())
        self.e_tot = self.e_var + self.ept2_pt

        summary = "\nSummary of the correction:"
        summary += (
            f"\n  Deterministic term:    {np.array(self.sci_helper.ept2_determ())}"
        )
        summary += (
            f"\n  Pseudo-stochastic:     {np.array(self.sci_helper.ept2_pseudostoch())}"
        )
        summary += (
            f"\n  Stochastic term:       {np.array(self.sci_helper.ept2_stoch())}"
        )
        summary += (
            f"\n  Batches evaluated:     {self.sci_helper.num_pseudostoch_batches()}"
            f" of {num_batches}"
        )
        summary += f"\n  Total determinants:    {self.sci_helper.ndets()}"
        summary += f"\n  PT2 time:              {self.sci_helper.pt2_time():.3f} s\n"
        logger.log(summary, self.log_level)

        table = AsciiTable(
            columns=[
                "Root",
                "E (var) [Eh]",
                "S^2 (var)",
                "E (var+PT2) [Eh]",
                "sigma [Eh]",
            ],
            formats=["{:>4}", "{:>20.12f}", "{:>6.3f}", "{:>20.12f}", "{:>12.2e}"],
        )
        logger.log(table.header(), self.log_level)
        for r in range(self.nroot):
            logger.log(
                table.row(
                    r,
                    self.e_var[r],
                    self.spin2_var[r],
                    self.e_tot[r],
                    self.ept2_stddev[r],
                ),
                self.log_level,
            )
        logger.log(table.footer(), self.log_level)

    def _initial_guess(self):
        # local object used only to build initial guess
        # exact diag uses sci_helper's slater_rules
        slater_rules = SlaterRules(self.norb, self.ints.E, self.ints.H, self.ints.V)
        initial_dets = self._initial_determinants(slater_rules)
        logger.log(f"Number of guess determinants: {len(initial_dets)}", self.log_level)

        ndet = len(initial_dets)
        S2guess = np.zeros((ndet, ndet), dtype=self.dtype)
        Hguess = np.zeros((ndet, ndet), dtype=self.dtype)
        for i in range(ndet):
            for j in range(i + 1):
                Hguess[i, j] = slater_rules.slater_rules(
                    initial_dets[i], initial_dets[j]
                )
                Hguess[j, i] = np.conj(Hguess[i, j])
                S2guess[i, j] = det.spin2(initial_dets[i], initial_dets[j])
                S2guess[j, i] = np.conj(S2guess[i, j])

        svals, svecs = np.linalg.eigh(S2guess)
        logger.log(f"S^2 values of the guess determinants: {svals}", self.log_level)
        # find the multiplicity of the eigenvalue closest to S(S+1)
        S = (self.state.multiplicity - 1) / 2
        target_s2 = S * (S + 1)
        close_idx = [
            i for i, v in enumerate(svals) if np.isclose(v, target_s2, atol=1e-8)
        ]
        # find the indices of the eigenvalues that are not close to target_s2
        not_close_idx = [i for i in range(len(svals)) if i not in close_idx]

        logger.log(
            f"Target S(S+1) = {target_s2}, found {len(close_idx)} eigenvalues close to it.",
            self.log_level,
        )

        # project the guess determinants into the S^2 subspace
        S2sub = svecs[:, close_idx]
        S2project_out = (
            [svecs[:, i].copy() for i in not_close_idx]
            if self.sci_params.do_spin_penalty
            else []
        )

        if self.ci_vector_guess is not None:
            spin_projector = S2sub if self.sci_params.do_spin_penalty else None
            c = self._ci_vector_guess_vectors(initial_dets, spin_projector)
            energies = np.real(np.einsum("ir,ij,jr->r", c.conj(), Hguess, c))
        else:
            Hguess = (
                S2sub.conj().T @ Hguess @ S2sub
                if self.sci_params.do_spin_penalty
                else Hguess
            )
            # Diagonalize the Hamiltonian to get the initial guess coefficients
            evals, evecs = np.linalg.eigh(Hguess)
            if self.sci_params.energy_shift is not None:
                # take the eigenvectors nearest the shift rather than the lowest
                order = np.argsort(np.abs(evals - self.sci_params.energy_shift))
                evals = evals[order]
                evecs = evecs[:, order]
            self._check_guess_space_size(len(evals))
            c = (
                S2sub @ evecs[:, : self.nroot].copy()
                if self.sci_params.do_spin_penalty
                else evecs[:, : self.nroot].copy()
            )
            energies = evals[: self.nroot].copy()
        logger.log(f"Initial guess energies: {energies}", self.log_level)
        # log the following at a more verbose log level
        logger.log(f"Initial guess states:", self.log_level + 1)
        for r in range(c.shape[1]):
            logger.log(f"  Root {r}:", self.log_level + 1)
            for i in range(c.shape[0]):
                if abs(c[i, r]) > 1e-4:
                    logger.log(
                        f"    {initial_dets[i].str(self.norb)}: {c[i, r]:20.12f}",
                        self.log_level + 1,
                    )
        return initial_dets, c, energies, S2project_out

    def _generate_initial_guess_dets(self, window_occ, window_vir):
        logger.log("Generating initial determinant guess", self.log_level)

        na_active = self.state.na - self.ncore
        nb_active = self.state.nb - self.ncore
        nel_active = na_active + nb_active

        if window_occ < 0:
            raise ValueError(
                f"guess_occ_window must be non-negative, got {window_occ}."
            )
        if window_vir < 0:
            raise ValueError(
                f"guess_vir_window must be non-negative, got {window_vir}."
            )

        if window_occ + window_vir == 0:
            logger.log_warning(
                "No guess determinants provided and guess occupation windows set to 0. "
                "Using the Hartree-Fock determinant as the only guess."
                "This is not recommended if spin penalty is used."
            )
            # use the Hartree-Fock determinant as the guess
            d0 = Determinant.zero()
            for i in range(na_active):
                d0.set_na(i, True)
            for i in range(nb_active):
                d0.set_nb(i, True)
            return [d0]

        nocc = nel_active // 2 - window_occ
        if nocc < 0:
            raise ValueError(
                f"guess_occ_window={window_occ} is larger than the number of active "
                f"occupied orbital pairs ({nel_active // 2}). Reduce guess_occ_window "
                "to generate valid guess determinants."
            )
        noccel = 2 * nocc
        nactv = window_occ + window_vir

        if nocc + nactv > self.norb:
            raise ValueError(
                f"Not enough orbitals to generate guess determinants with the specified occupation windows.\n"
                f"Number of occupied orbitals needed: {nocc + nactv}, number of active orbitals available: {self.norb}.\n"
                f"Reduce guess_occ_window and/or guess_vir_window to generate valid guess determinants."
            )

        if noccel == 0:
            ci_strings = CIStrings(
                na_active,
                nb_active,
                0,
                [[0] * nactv],
                [],
                [],
            )
        else:
            ci_strings = CIStrings(
                na_active,
                nb_active,
                0,
                [[0] * nocc, [0] * nactv],
                [noccel],
                [noccel],
            )
        return ci_strings.make_determinants()

    def _initial_determinants(self, slater_rules):
        """
        The determinants of the initial space: those of ci_vector_guess, or else the
        guess determinants narrowed by determinant energy (or by distance from
        energy_shift) plus the pinned guess determinants, completed by _complete_guess_dets.
        """
        if self.ci_vector_guess is not None:
            dets = [
                d for _, det_coeffs in self.ci_vector_guess for d in det_coeffs.keys()
            ]
            self._check_in_space(dets, "ci_vector_guess")
            return self._complete_guess_dets(dets)

        if self.guess_dets is None:
            candidates = self._generate_initial_guess_dets(
                self.sci_params.guess_occ_window, self.sci_params.guess_vir_window
            )
            if self._check_guess_symmetry:
                candidates = [
                    d for d in candidates if self._guess_irrep(d) == self.state.symmetry
                ]
        else:
            candidates = list(dict.fromkeys(self.guess_dets))
            self._check_in_space(candidates, "guess_dets")
        pinned = list(self.pinned_guess_dets or [])
        if pinned:
            self._check_in_space(pinned, "pinned_guess_dets")
            pinned_set = set(pinned)
            candidates = [d for d in candidates if d not in pinned_set]

        # use the determinantal energies to refine the candidates
        # if there are more than needed for the initial guess
        # this can be controlled by DavidsonLiuParams
        if len(candidates) > 0:
            guess_hdiag = slater_rules.energies(candidates)
            num_guess_states = min(
                self.davidson_liu_params.guess_per_root * self.nroot, len(candidates)
            )
            nguess_dets = min(
                self.davidson_liu_params.ndets_per_guess * num_guess_states,
                len(candidates),
            )
        else:
            guess_hdiag = np.empty(0)
            nguess_dets = 0

        # find the candidates with the lowest energies, subject to an optional energy
        # shift, which can be used to target specific states (e.g. excited states)
        if self.sci_params.energy_shift is not None:
            indices = np.argsort(np.abs(guess_hdiag - self.sci_params.energy_shift))[
                :nguess_dets
            ]
        else:
            indices = np.argsort(guess_hdiag)[:nguess_dets]

        return self._complete_guess_dets([candidates[i] for i in indices] + pinned)

    def _complete_guess_dets(self, dets):
        """Add the missing spin complements of the guess determinants."""
        return self._generate_spin_complement_pairs(dets)

    def _guess_irrep(self, d):
        """Doubly occupied orbitals contribute the totally symmetric irrep."""
        socc = Configuration(d).get_socc_vec()
        return irrep_product([self._orbital_irreps[i] for i in socc])

    def _check_in_space(self, dets, owner):
        """Raise if a determinant of owner is not in the CI space."""
        for d in dets:
            if self.two_component:
                nactive = sum(d.get(i) for i in range(self.norb))
            else:
                nactive = sum(d.na(i) + d.nb(i) for i in range(self.norb))
            if nactive != d.count():
                raise ValueError(
                    f"{owner} has the determinant {d!r}, which is not in the CI space: "
                    f"it occupies orbitals beyond the {self.norb} active ones."
                )
            try:
                self._check_guess_dets([d])
            except ValueError as error:
                raise ValueError(f"{owner} is not in the CI space: {error}") from None
            if self._check_guess_symmetry:
                irrep = self._guess_irrep(d)
                if irrep != self.state.symmetry:
                    raise ValueError(
                        f"{owner} has the determinant {d.str(self.norb)} in irrep "
                        f"{irrep}, expected irrep {self.state.symmetry}."
                    )

    def _check_guess_space_size(self, nstates):
        """Raise if the guess space after spin projection cannot span all roots."""
        if nstates < self.nroot:
            raise ValueError(
                f"The guess space of {self.state} spans {nstates} states, fewer than "
                f"the {self.nroot} roots requested."
            )

    def _ci_vector_guess_vectors(self, initial_dets, spin_projector=None):
        """
        ci_vector_guess as orthonormal columns over initial_dets, projected onto the target
        spin if spin_projector is given.
        """
        index = {d: i for i, d in enumerate(initial_dets)}
        vectors = []
        for root, det_coeffs in self.ci_vector_guess:
            vec = np.zeros(len(initial_dets), dtype=self.dtype)
            for d, coefficient in det_coeffs.items():
                vec[index[d]] = coefficient
            full_norm = np.linalg.norm(vec)
            if spin_projector is not None:
                vec = spin_projector @ (spin_projector.conj().T @ vec)
            vec_norm = np.linalg.norm(vec)
            if vec_norm < 1e-8 * full_norm:
                raise ValueError(
                    f"The guess for root {root} has no component of multiplicity "
                    f"{self.state.multiplicity}."
                )
            vectors.append((root, vec / vec_norm))
        return orthonormalize_guesses(vectors)

    def _generate_spin_complement_pairs(self, guess_dets):
        # find all the unique electronic configurations
        configurations = {Configuration(d) for d in guess_dets}
        spin_complete_guess_dets = []
        for conf in configurations:
            docc = conf.get_docc_vec()
            socc = conf.get_socc_vec()
            # generate all combinations of spin complements that satisfy the same ms constraint
            nopen = len(socc)
            na = (nopen + self.state.twice_ms) // 2
            nb = nopen - na

            for alpha_indices in combinations(range(nopen), na):
                beta_indices = set(range(nopen)) - set(alpha_indices)
                dcomp = Determinant.zero()
                for i in docc:
                    dcomp.set_na(i, True)
                    dcomp.set_nb(i, True)
                for ia in alpha_indices:
                    orb = socc[ia]
                    dcomp.set_na(orb, True)
                for ib in beta_indices:
                    orb = socc[ib]
                    dcomp.set_nb(orb, True)
                spin_complete_guess_dets.append(dcomp)
        return spin_complete_guess_dets

    def _check_guess_dets(self, guess_dets):
        for d in guess_dets:
            if not isinstance(d, Determinant):
                raise TypeError(
                    f"Guess determinants must be Determinant, got {type(d).__name__}."
                )
            na = d.count_alpha()
            nb = d.count_beta()
            if na + self.ncore != self.state.na:
                raise ValueError(
                    f"Guess determinant {d.str(self.norb)} has {na} alpha electrons, expected {self.state.na - self.ncore}."
                )
            if nb + self.ncore != self.state.nb:
                raise ValueError(
                    f"Guess determinant {d.str(self.norb)} has {nb} beta electrons, expected {self.state.nb - self.ncore}."
                )

    def _compute_hdiag(self):
        """Diagonal of the Hamiltonian over the current selected determinant list."""
        return self.sci_helper.Hdiag()

    def _make_sigma_builder(self):
        """Return a sigma-build closure for the Davidson-Liu solver.

        The non-relativistic sigma build is delegated to the real C++ `SelectedCIHelper`.
        """

        def sigma_builder(Bblock, Sblock):
            # Compute the sigma block from the basis block
            ncols = Bblock.shape[1]
            for i in range(ncols):
                self.b_det = Bblock[:, i].copy()
                self.sci_helper.Hamiltonian(self.b_det, self.sigma_det)
                Sblock[:, i] = self.sigma_det.copy()

        return sigma_builder

    def _do_iterative_ci(self):
        """
        Solve CI with an iterative Davidson-Liu solver.
        """
        Hdiag = self._compute_hdiag()

        # If there is only one determinant, we can skip calling the eigensolver
        if self.ndet == 1:
            self.evals = np.array([Hdiag[0]]).real
            self.evecs = np.ones((1, 1), dtype=self.dtype)
            logger.log(
                f"Final CI Energy Root {0}: {self.evals[0]:20.12f} [Eh]", self.log_level
            )
            self.executed = True
            return self

        # 3. Instantiate and configure solver
        # if self.eigensolver is None:
        self.eigensolver = DavidsonLiuSolver(
            size=self.ndet,  # size of the basis (number of CSF if we spin adapt)
            nroot=self.nroot,
            davidson_liu_params=self.davidson_liu_params,
            energy_shift=self.sci_params.energy_shift,
            log_level=self.log_level,
            dtype=self.dtype,
        )

        # 4. Compute diagonal of the Hamiltonian
        self.eigensolver.add_h_diag(Hdiag)

        # # 5. Build the guess vectors
        self.eigensolver.add_guesses(self.guess_c)

        # Project out any states as needed
        if len(self.project_out) > 0:
            self.eigensolver.add_project_out(self.project_out)

        self.eigensolver.add_sigma_builder(self._make_sigma_builder())

        # 6. Run Davidson
        start = time.monotonic()
        self.evals, self.evecs = self.eigensolver.solve()
        end = time.monotonic()
        elapsed = end - start

        if self.eigensolver.converged:
            logger.log(
                f"\nDavidson-Liu solver converged in {elapsed:.3f} seconds.\n",
                self.log_level,
            )
        else:
            if self.die_if_not_converged:
                raise RuntimeError("Davidson-Liu solver did not converge.")
            else:
                logger.log_warning(
                    f"Davidson-Liu solver did not converge in {self.eigensolver.maxiter} iterations."
                )

    def _do_exact_diagonalization(self):
        logger.log("Using CI algorithm: Exact Diagonalization", self.log_level)

        dets = self.sci_helper.dets()
        H = np.zeros((self.ndet,) * 2, dtype=self.dtype)
        for i in range(self.ndet):
            for j in range(i + 1):
                H[i, j] = self.sci_helper.slater_rules(dets, i, j)
                H[j, i] = np.conj(H[i, j])

        self.evals_full, self.evecs_full = np.linalg.eigh(H)
        if self.sci_params.energy_shift is not None:
            argsort = np.argsort(np.abs(self.evals_full - self.sci_params.energy_shift))
            self.evals_full = self.evals_full[argsort]
            self.evecs_full = self.evecs_full[:, argsort]

        self.evals = self.evals_full[: self.nroot]
        self.evecs = self.evecs_full[:, : self.nroot]

    def _test_rdms(self):
        # Compute the RDMs from the CI vectors
        # and verify the energy from the RDMs matches the CI energy
        logger.log("\nComputing RDMs from CI vectors.\n", self.log_level)

        for root in range(self.nroot):
            root_rdms = {}
            root_rdms["rdm1"] = self.make_rdm(root, order=1, spin_type="sf")
            rdm2_aa, rdm2_ab, rdm2_bb = self.make_rdm(root, order=2, spin_type="sd")
            root_rdms["rdm2_aa"] = rdm2_aa
            root_rdms["rdm2_ab"] = rdm2_ab
            root_rdms["rdm2_bb"] = rdm2_bb

            # Convert to full-dimension RDMs
            root_rdms["rdm2_aa_full"] = cpp_helpers.packed_tensor4_to_tensor4(rdm2_aa)
            root_rdms["rdm2_bb_full"] = cpp_helpers.packed_tensor4_to_tensor4(rdm2_bb)

            root_rdms["rdm2_sf"] = self.make_rdm(root, order=2, spin_type="sf")

            # Compute the energy from the RDMs
            # from the numpy tensor V[i, j, k, l] = <ij|kl> make the np matrix with indices
            # V[i > j, k > l] = <ij|kl>
            i_idx, j_idx = np.tril_indices(self.norb, k=-1)
            # broadcast into a 2D matrix
            i_row = i_idx[:, None]
            j_row = j_idx[:, None]
            i_col = i_idx[None, :]
            j_col = j_idx[None, :]
            # Create the antisymmetrized two electron integrals matrix
            A = self.ints.V.copy()
            A -= np.einsum("ijkl->ijlk", self.ints.V)
            M = A[i_row, j_row, i_col, j_col]
            rdms_energy = (
                self.ints.E
                + np.einsum("ij,ij", root_rdms["rdm1"], self.ints.H)
                + np.einsum("ij,ij", root_rdms["rdm2_aa"], M)
                + np.einsum("ijkl,ijkl", root_rdms["rdm2_ab"], self.ints.V)
                + np.einsum("ij,ij", root_rdms["rdm2_bb"], M)
            )
            logger.log(
                f"CI energy from RDMs:           {rdms_energy:.12f} Eh", self.log_level
            )
            assert np.isclose(
                self.e_var[root], rdms_energy
            ), f"CI energy {self.e_var[root]} Eh does not match RDMs energy {rdms_energy} Eh"

            rdms_energy = (
                self.ints.E
                + np.einsum("ij,ij", root_rdms["rdm1"], self.ints.H)
                + np.einsum("ijkl,ijkl", root_rdms["rdm2_aa_full"], A) * 0.25
                + np.einsum("ijkl,ijkl", root_rdms["rdm2_ab"], self.ints.V)
                + np.einsum("ijkl,ijkl", root_rdms["rdm2_bb_full"], A) * 0.25
            )
            logger.log(
                f"CI energy from expanded RDMs:  {rdms_energy:.12f} Eh", self.log_level
            )

            assert self.e_var[root] == approx(rdms_energy)

            rdms_energy = (
                self.ints.E
                + np.einsum("ij,ij", root_rdms["rdm1"], self.ints.H)
                + np.einsum(
                    "ijkl,ijkl",
                    0.5 * root_rdms["rdm2_sf"],
                    self.ints.V,
                )
            )
            logger.log(
                f"CI energy from spin-free RDMs: {rdms_energy:.12f} Eh", self.log_level
            )

            assert self.e_var[root] == approx(rdms_energy)

            logger.log(
                f"RDMs for root {root} validated successfully.\n", self.log_level
            )

    _rdm_orders: ClassVar[tuple[int, ...]] = (1, 2)
    _rdm_spin_types: ClassVar[tuple[str, ...]] = ("sd", "sf")
    # only the 2-cumulant: it needs the 1- and 2-RDMs, and selected CI has no 3-RDM
    _cumulant_orders: ClassVar[tuple[int, ...]] = (2,)
    _cumulant_spin_types: ClassVar[tuple[str, ...]] = ("sf",)

    def make_rdm(
        self,
        left_root: int,
        right_root: int | None = None,
        *,
        order: Literal[1, 2],
        spin_type: Literal["sd", "sf"],
        packed: bool = True,
    ):
        """
        Make the RDM of the given order and representation for two CI roots.

        Parameters
        ----------
        left_root : int
            the CI root for the bra state.
        right_root : int | None, optional (default=left_root)
            the CI root for the ket state.
        order : int
            The RDM order (1 or 2; selected CI has no 3-RDM).
        spin_type : str
            "sd" (spin-dependent) or "sf" (spin-free). The aliases "spin_dependent",
            "spin-dependent", "spin_free", and "spin-free" are also accepted.
        packed : bool, optional, default=True
            For spin_type=sd, if True, the same-spin index pairs are packed (see
            ``pack_sd_rdm``); if False, every block is a full tensor.

        Returns
        -------
        NDArray or tuple[NDArray, ...]
            spin_type=sd -> (a, b) at order 1 and (aa, ab, bb) at order 2;
            spin_type=sf -> a single full tensor.
        """
        spin_type = validate_single_state_rdm(
            self,
            left_root,
            right_root,
            order,
            self._rdm_orders,
            spin_type,
            self._rdm_spin_types,
        )
        if right_root is None:
            right_root = left_root
        helper = self.sci_helper
        if spin_type == "sd":
            if order == 1:
                return helper.a_1rdm(left_root, right_root), helper.b_1rdm(
                    left_root, right_root
                )
            rdms = (
                helper.aa_2rdm(left_root, right_root),
                helper.ab_2rdm(left_root, right_root),
                helper.bb_2rdm(left_root, right_root),
            )
            return rdms if packed else unpack_sd_rdm(rdms, self.norb)
        # spin_type == "sf"
        if order == 1:
            return helper.sf_1rdm(left_root, right_root)
        return helper.sf_2rdm(left_root, right_root)

    def make_cumulant(
        self,
        root: int,
        *,
        order: Literal[2, 3],
        spin_type: Literal["sf", "so"],
    ):
        """
        Make the cumulant of the given order for one CI root.

        Parameters
        ----------
        root : int
            the CI root.
        order : int
            The cumulant order (2; selected CI has no 3-RDM).
        spin_type : str
            "sf" (spin-free) or "so" (spin-orbital), depending on the backend. The
            aliases "spin_free", "spin-free", "spin_orbital", "spin-orbital", and
            "spinorbital" are also accepted.

        Returns
        -------
        NDArray
            The cumulant.
        """
        spin_type = validate_single_state_rdm(
            self,
            root,
            None,
            order,
            self._cumulant_orders,
            spin_type,
            self._cumulant_spin_types,
        )
        return make_cumulant_from_rdms(self, root, order=order, spin_type=spin_type)

    def compute_natural_occupation_numbers(self):
        """
        Compute the natural occupation numbers from the 1-RDM.

        Returns
        -------
        (norb, nroot) NDArray
            The natural occupation numbers for each root.
        """
        if not self.executed:
            raise RuntimeError("CI solver has not been executed yet.")
        spin_type = "so" if self.two_component else "sf"
        no = np.zeros((self.norb, self.nroot))
        for i in range(self.nroot):
            g1 = self.make_rdm(i, order=1, spin_type=spin_type)
            no[:, i] = np.linalg.eigvalsh(g1)[::-1]

        return no

    def set_ints(self, scalar, oei, tei):
        """
        Set the active-space integrals for the CI solver.

        Parameters
        ----------
        scalar : float
            The scalar energy term.
        oei : NDArray
            One-electron active-space integrals in the MO basis.
        tei : NDArray
            Two-electron active-space integrals in the MO basis.
        """
        self.ints.E = scalar
        self.ints.H = oei
        self.ints.V = tei

    def get_top_determinants(self, n=5):
        """
        Get the top `n` determinants for each root based on their coefficients in the CI vector.

        Parameters
        ----------
        n : int, optional, default=5
            The number of top determinants to return.

        Returns
        -------
        list[list[tuple[Determinant, float]]]
            A list of lists, where each inner list contains tuples of the top determinants
            and their coefficients for each root.
        """
        if not self.executed:
            raise RuntimeError("CI solver has not been executed yet.")

        top_dets_per_root = []
        for i in range(self.nroot):
            top_dets = []
            ci_det = self.evecs[:, i]
            argsort = np.argsort(np.abs(ci_det))[::-1]  # descending in absolute coeff
            for j in range(n):
                if j < len(argsort):
                    top_dets.append((self.dets[argsort[j]], ci_det[argsort[j]]))
            top_dets_per_root.append(top_dets)

        return top_dets_per_root


@dataclass
class SelectedCISolver(DeterminantCIBase):
    """
    A selected configuration interaction (sCI) solver class.
    This solver is can be called iteratively, e.g., in a MCSCF loop or a DSRG reference relaxation loop.

    Parameters
    ----------
    sci_params : SelectedCIParams or list[SelectedCIParams], optional
        Parameters specific to the selected CI algorithm.
        If a list is provided, it should have one entry per state.
        If only a single SelectedCIParams is provided, it will be used for all states.
    davidson_liu_params : DavidsonLiuParams or list[DavidsonLiuParams], optional
        Parameters for the Davidson-Liu iterative eigensolver.
        If a list is provided, it should have one entry per state.
        If only a single DavidsonLiuParams is provided, it will be used for all states.
    do_test_rdms : bool, optional, default=False
        If True, compute and test the reduced density matrices (RDMs) after the CI calculation.
    log_level : int, optional
        The logging level for the CI solver. Defaults to ``logger.VERBOSITY_DEBUG``.
    ci_vector_guess : list, optional
        Initial CI vectors, exactly one per root in absolute root order, used as given
        rather than diagonalized. Each entry is a list of ``(Determinant, coefficient)``
        pairs. Determinants span only the active orbitals,
        in the same order as the output of ``get_top_determinants``, which you can pass
        here to restart a calculation. The guess determinants make up the initial
        determinant space. If ``sci_params.do_spin_penalty`` is True, each guess is
        projected onto the target multiplicity, so a spin-impure guess, such as a single
        open-shell determinant, keeps only its component of the target multiplicity.
        Each guess is normalized. Selection and the Davidson-Liu solver start from
        exactly these vectors, so the guess windows, ``guess_per_root``, and
        ``ndets_per_guess`` don't apply. You can't combine this option with
        ``guess_dets`` or ``pinned_guess_dets``.
    guess_dets : list, optional
        The candidate determinants for the initial determinant space, which is also the
        guess space: a list of ``Determinant`` objects if there is one state, or one
        entry per state, each a list or None. If None, for the whole option or for one
        state, the candidates are generated from ``sci_params.guess_occ_window`` and
        ``sci_params.guess_vir_window``. The candidates are narrowed by determinant
        energy, or by distance from ``sci_params.energy_shift``, to at most
        ``ndets_per_guess * guess_per_root * nroot``, and then completed with every spin
        arrangement of their configurations. The initial vectors are the lowest
        ``nroot`` eigenvectors of the Hamiltonian in that space, within the target
        multiplicity if ``sci_params.do_spin_penalty`` is True.
    pinned_guess_dets : list, optional
        Determinants that always join the initial determinant space, without the
        narrowing, in the same per-state format as ``guess_dets``.

    Attributes
    ----------
    sub_solvers : list[_SelectedCISingleStateSolver]
        A list of CI solvers for each state in the state-averaged CI.
    evar/evals_[per_solver/flat] : list[NDArray] / NDArray
        The variational eigenvalues (energies) computed by each sub-solver / concatenated into a single array.
    ept2_var_[per_solver/flat] : list[NDArray] / NDArray
        The PT2 correction due to the new variational determinants, computed by each sub-solver / concatenated into a single array.
    ept2_pt_[per_solver/flat] : list[NDArray] / NDArray
        The PT2 correction due to the perturbative determinants, computed by each sub-solver / concatenated into a single array.
    etot_[per_solver/flat] : list[NDArray] / NDArray
        The total energy (variational + PT2) computed by each sub-solver / concatenated into a single array.
    E : NDArray
        Alias for `evar_flat`, the variational energies of the CI roots.
    E_pt2 : NDArray
        The total PT2 correction (variational + perturbative) for each CI root.
    E_pt2_stddev : NDArray
        The statistical error of the PT2 correction for each CI root, which is zero unless
        `pt2_algorithm="semistochastic"` was used. A multi-root run shares its samples across roots,
        so these errors are correlated: the error of an energy difference has to be computed from
        the per-sample differences rather than by adding two of these in quadrature.
    E_tot : NDArray
        Alias for `etot_flat`, the total energies of the CI roots.
    E_avg : float
        The average variational energy computed from the state-averaged CI roots.
    """

    sci_params: SelectedCIParams | list[SelectedCIParams] = field(
        default_factory=SelectedCIParams
    )
    davidson_liu_params: DavidsonLiuParams | list[DavidsonLiuParams] = field(
        default_factory=DavidsonLiuParams
    )
    do_test_rdms: bool = False

    # Label for the two energy tables this solver prints; the relativistic
    # subclass differs only here.
    _energy_summary_label: ClassVar[str] = "Selected CI energy"
    # Active-space integral class
    _integrals_cls: ClassVar[type] = RestrictedMOIntegrals
    # Per-state worker class
    _ss_solver_cls: ClassVar[type] = _SelectedCISingleStateSolver

    def _print_energy_summary(self) -> None:
        pretty_print_ci_summary(
            self.sa_info,
            self.evar_per_solver,
            header=f"\n{self._energy_summary_label} (variational)",
        )
        pretty_print_ci_summary(
            self.sa_info,
            self.etot_per_solver,
            header=f"\n{self._energy_summary_label} (variational + PT2)",
        )

    def _transition_property_energies(self):
        return self.evar_per_solver

    def _validate_params(self):
        """
        Broadcast sci_params and davidson_liu_params to one (fresh copy) per
        state, without mutating self.sci_params/self.davidson_liu_params: those
        stay exactly what the user configured, so every _startup() call (e.g.
        after reset()) rebroadcasts from that untouched source instead of
        reusing per-state copies already mutated by a previous run.
        """
        sci_params = self.sci_params
        davidson_liu_params = self.davidson_liu_params

        if self.sa_info.ncis > 1:
            if not isinstance(sci_params, list):
                logger.log_warning(
                    "Multiple states specified but only one set of SelectedCIParams "
                    "provided. Using the same parameters for all states."
                )
                sci_params = [sci_params] * self.sa_info.ncis
            if len(sci_params) != self.sa_info.ncis:
                raise ValueError(
                    f"Number of SelectedCIParams provided ({len(sci_params)}) does "
                    f"not match the number of states ({self.sa_info.ncis})."
                )
            if not isinstance(davidson_liu_params, list):
                logger.log_warning(
                    "Multiple states specified but only one set of DavidsonLiuParams "
                    "provided. Using the same parameters for all states."
                )
                davidson_liu_params = [davidson_liu_params] * self.sa_info.ncis
            if len(davidson_liu_params) != self.sa_info.ncis:
                raise ValueError(
                    f"Number of DavidsonLiuParams provided "
                    f"({len(davidson_liu_params)}) does not match the number of "
                    f"states ({self.sa_info.ncis})."
                )
        else:
            sci_params = [sci_params]
            davidson_liu_params = [davidson_liu_params]

        self._runtime_sci_params = [p.copy() for p in sci_params]
        self._runtime_davidson_liu_params = [p.copy() for p in davidson_liu_params]

    def _startup(self):
        self._validate_params()
        super()._startup()

    def _extra_worker_kwargs(self, index, state):
        return {
            **super()._extra_worker_kwargs(index, state),
            "sci_params": self._runtime_sci_params[index],
            "davidson_liu_params": self._runtime_davidson_liu_params[index],
        }

    def _collect_root_results(self):
        """Gather the selected-CI-specific PT2 bookkeeping after the state loop."""
        self.evar_per_solver = self.evals_per_solver
        self.ept2_var_per_solver = [s.ept2_var for s in self.sub_solvers]
        self.ept2_pt_per_solver = [s.ept2_pt for s in self.sub_solvers]
        self.ept2_stddev_per_solver = [s.ept2_stddev for s in self.sub_solvers]
        self.etot_per_solver = [s.e_tot for s in self.sub_solvers]

        self.evar_flat = self.evals_flat
        self.ept2_var_flat = np.concatenate(self.ept2_var_per_solver)
        self.ept2_pt_flat = np.concatenate(self.ept2_pt_per_solver)
        self.etot_flat = np.concatenate(self.etot_per_solver)

        self.E_pt2 = self.ept2_var_flat + self.ept2_pt_flat
        # zero unless the semistochastic algorithm ran; the per-root errors of a multi-root run
        # share their samples and are therefore correlated, so they must not be combined in
        # quadrature to get the error of an energy difference
        self.E_pt2_stddev = np.concatenate(self.ept2_stddev_per_solver)
        self.E_tot = self.etot_flat

    _rdm_orders: ClassVar[tuple[int, ...]] = (1, 2)
    _rdm_spin_types: ClassVar[tuple[str, ...]] = ("sd", "sf")
    _rdm_cross_state_orders: ClassVar[tuple[int, ...]] = (1,)
    # only the 2-cumulant: it needs the 1- and 2-RDMs, and selected CI has no 3-RDM
    _cumulant_orders: ClassVar[tuple[int, ...]] = (2,)
    _cumulant_spin_types: ClassVar[tuple[str, ...]] = ("sf",)

    def make_rdm(
        self,
        left_root: int,
        right_root: int | None = None,
        *,
        order: Literal[1, 2],
        spin_type: Literal["sd", "sf"],
        packed: bool = True,
    ):
        """
        Make the RDM of the given order and representation for two absolute CI roots.
        Cross-state (transition) requests are only supported at order=1.

        Parameters
        ----------
        left_root : int
            the absolute CI root for the bra state.
        right_root : int | None, optional (default=left_root)
            the absolute CI root for the ket state.
        order : int
            The RDM order (1 or 2; selected CI has no 3-RDM).
        spin_type : str
            "sd" (spin-dependent) or "sf" (spin-free). The aliases "spin_dependent",
            "spin-dependent", "spin_free", and "spin-free" are also accepted.
        packed : bool, optional, default=True
            For spin_type=sd, if True, the same-spin index pairs are packed (see
            ``pack_sd_rdm``); if False, every block is a full tensor.

        Returns
        -------
        NDArray or tuple[NDArray, ...]
            spin_type=sd -> (a, b) at order 1 and (aa, ab, bb) at order 2;
            spin_type=sf -> a single full tensor.
        """
        left_state, right_state, left_root_in_state, right_root_in_state, spin_type = (
            self._validate_rdm_inputs(
                left_root,
                right_root,
                order,
                self._rdm_orders,
                spin_type,
                self._rdm_spin_types,
                self._rdm_cross_state_orders,
            )
        )
        if left_state == right_state:
            return self.sub_solvers[left_state].make_rdm(
                left_root_in_state,
                right_root_in_state,
                order=order,
                spin_type=spin_type,
                packed=packed,
            )
        # Cross-state: the validator above only lets this fall through when order == 1.
        left_helper = self.sub_solvers[left_state].sci_helper
        right_helper = self.sub_solvers[right_state].sci_helper
        if spin_type == "sd":
            return (
                left_helper.a_1trdm(
                    right_helper, left_root_in_state, right_root_in_state
                ),
                left_helper.b_1trdm(
                    right_helper, left_root_in_state, right_root_in_state
                ),
            )
        return left_helper.sf_1trdm(
            right_helper, left_root_in_state, right_root_in_state
        )

    def reset_eigensolver(self, guesses=None):
        # sCI eigensolver gets reset every iteration anyway
        pass

    def get_convergence_status(self):
        pass
