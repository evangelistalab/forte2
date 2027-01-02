from dataclasses import dataclass, field
from abc import abstractmethod

import numpy as np
from numpy.typing import NDArray

from forte2.base_classes import Method
from forte2.base_classes.rebuild import fresh_copy
from forte2.helpers import logger
from forte2.orbitals import Semicanonicalizer
from forte2.ci.ci_utils import pretty_print_ci_summary


@dataclass(frozen=True, eq=False)
class DSRGHbar:
    """A DSRG energy and its de-normal-ordered active-space effective Hamiltonian.

    The one- and two-body terms are in the active basis of the reference's CI
    solver, so terms from DSRG calculations on the same reference can be
    combined. Subtracting two gives a shift that a downstream DSRG method adds
    to its own energy and effective Hamiltonian.

    Attributes
    ----------
    e_dsrg : float
        The DSRG energy with the reference the Hamiltonian was built on.
    hbar0 : float
        The scalar term.
    hbar1 : NDArray
        The one-body term.
    hbar2 : NDArray
        The two-body term.
    """

    e_dsrg: float
    hbar0: float
    hbar1: NDArray
    hbar2: NDArray

    def __sub__(self, other):
        return DSRGHbar(
            self.e_dsrg - other.e_dsrg,
            self.hbar0 - other.hbar0,
            self.hbar1 - other.hbar1,
            self.hbar2 - other.hbar2,
        )


@dataclass
class DSRGBase(Method):
    """Base class for DSRG methods."""

    flow_param: float = 0.5

    # Reference relaxation options
    relax_reference: int | str | bool = False
    relax_maxiter: int = 10
    relax_tol: float = 1e-6

    # options to freeze orbitals
    frozen_core_orbitals: int | list[int] = None
    frozen_virtual_orbitals: int | list[int] = None

    # Build the active-space effective Hamiltonian even without reference relaxation
    save_hbar: bool = False

    # Non-init attributes
    converged: bool = field(init=False, default=False)
    # Whether the parent is a DSRG_FNO, whose hbar_shift this method applies
    _parent_is_fno: bool = field(init=False, default=False)
    # The DSRG energy before the parent's hbar_shift, if any, is added
    _E_dsrg_bare: float | None = field(init=False, default=None)
    # The energy and effective Hamiltonian, set by _build_hbar
    hbar: DSRGHbar | None = field(init=False, default=None)

    def __call__(self, parent_method):
        from .dsrg_fno import DSRG_FNO

        # DSRG cannot be chained onto another DSRG
        if isinstance(parent_method, DSRGBase):
            raise TypeError(
                f"{type(self).__name__} cannot use {type(parent_method).__name__} "
                "as its reference: chain it onto CI or MCOptimizer."
            )

        self._register_parent_method(parent_method)
        self._parent_is_fno = isinstance(parent_method, DSRG_FNO)
        if self._parent_is_fno and (
            self.frozen_core_orbitals is not None
            or self.frozen_virtual_orbitals is not None
        ):
            raise ValueError("Frozen orbitals need to be set on DSRG_FNO.")
        return self

    def __post_init__(self):
        self.requires = {"system", "mos", "mo_space"}
        self.provides = {"system", "mos", "mo_space"}
        # the reference: a driver (CI or MCOptimizer), or a method that passes one on
        self.requires_attrs |= {"ci_solver": None}

        # parse reference relaxation options
        self._fixed_relaxations = False
        if isinstance(self.relax_reference, bool):
            self.nrelax = self.relax_maxiter if self.relax_reference else 0
        elif isinstance(self.relax_reference, int):
            assert self.relax_reference >= 0, "relax_reference must be non-negative."
            self.nrelax = min(self.relax_reference, self.relax_maxiter)
        elif isinstance(self.relax_reference, str):
            assert self.relax_reference.lower() in [
                "once",
                "twice",
                "iterate",
            ], "relax_reference must be one of 'once', 'twice', or 'iterate'."
            self._fixed_relaxations = self.relax_reference.lower() != "iterate"
            if self.relax_reference.lower() == "once":
                self.nrelax = 1
            elif self.relax_reference.lower() == "twice":
                self.nrelax = 2
            else:
                self.nrelax = self.relax_maxiter
        else:
            logger.log_warning(
                "Reference relaxation options not recognized, no relaxation will be performed."
            )
            self.nrelax = 0

    def _startup(self):
        # [Edsrg(fixed_reference), Edsrg(relaxed_reference), Eref]
        self.relax_energies = np.zeros((self.nrelax + 1, 3))
        self.relax_eigvals_history = []
        self.hbar = None

        if not self.parent_method.executed:
            self.parent_method.run()

        self.system = self.parent_method.system
        self.mos = self.parent_method.mos.copy()
        self.mo_space = self.parent_method.mo_space

        # update the MOSpace object if frozen orbitals are specified
        if (
            self.frozen_core_orbitals is not None
            or self.frozen_virtual_orbitals is not None
        ):
            self.mo_space = self.mo_space.update_frozen_orbitals(
                frozen_core_orbitals=self.frozen_core_orbitals,
                frozen_virtual_orbitals=self.frozen_virtual_orbitals,
            )

        self.ncorr = self.mo_space.corr.stop - self.mo_space.corr.start
        self.ncore = self.mo_space.core_corr.stop - self.mo_space.core_corr.start
        self.nact = self.mo_space.actv_corr.stop - self.mo_space.actv_corr.start
        self.nvirt = self.mo_space.virt_corr.stop - self.mo_space.virt_corr.start
        self.nhole = self.ncore + self.nact
        self.npart = self.nact + self.nvirt
        self.frozen_core = self.mo_space.frozen_core
        self.corr = self.mo_space.corr
        self.actv = self.mo_space.actv_corr
        self.core = self.mo_space.core_corr
        self.virt = self.mo_space.virt_corr
        self.hole = slice(0, self.nhole)
        self.part = slice(self.ncore, self.ncorr)
        self.ha = self.actv
        self.pa = slice(0, self.nact)
        self.hc = self.core
        self.pv = slice(self.nact, self.nact + self.nvirt)

        self.mos = self.parent_method.mos.copy()
        contig = self.mos.permute(self.mo_space.orig_to_contig)
        self._C = contig.C[0]

        self.ci_solver = self.parent_method.ci_solver
        self.E_core_orig = self.ci_solver.sub_solvers[0].ints.E
        self.H_orig = self.ci_solver.sub_solvers[0].ints.H.copy()
        self.V_orig = self.ci_solver.sub_solvers[0].ints.V.copy()

        self.semicanonicalizer = Semicanonicalizer(
            system=self.system,
            mo_space=self.mo_space,
            irrep_indices=np.array(contig.irrep_indices[0]),
            mix_active=False,
            # do not mix correlated core and frozen core orbitals after MCSCF
            mix_inactive=False,
        )

        self.fock_builder = self.system.fock_builder
        self.ints, self.cumulants = self.get_integrals()

    def _solve(self, form_hbar):
        """Solve, and return the energy with the parent's shift, if any, added."""
        e_dsrg = self.solve_dsrg(form_hbar)
        if abs(e_dsrg.imag) > 1e-12:
            logger.log_warning(
                f"DSRG energy has a significant imaginary component: {e_dsrg.imag}"
            )
        self._E_dsrg_bare = e_dsrg
        if self.save_hbar:
            self._build_hbar()
        if self._parent_is_fno:
            return e_dsrg + self.ints["E_shift"]
        return e_dsrg

    def run(self):
        self._startup()
        form_hbar = self.nrelax > 0 or self.save_hbar

        self.E_dsrg = self._solve(form_hbar)
        if self._parent_is_fno:
            logger.log_info1(
                f"\n  Energy shift from {type(self.parent_method).__name__}: "
                f"{self.ints['E_shift']:.12f}"
            )

        self.relax_energies[0, 0] = self.E_dsrg.real
        # self.ints["E"] is <Psi_current| bare H |Psi_current>
        self.relax_energies[0, 2] = self.ints["E"].real
        self.E = self.E_dsrg

        width = 88
        for irelax in range(self.nrelax):
            if irelax == 0:
                logger.log_info1("\n DSRG reference relaxation glossary")
                logger.log_info1(" -E0      : <Psi_n     | bare H | Psi_n    >")
                logger.log_info1(" -Edsrg   : <Psi_n     | Hbar   | Psi_n    >")
                logger.log_info1(" -Erelaxed: <Psi_{n+1} | Hbar   | Psi_{n+1}>")
                logger.log_info1("=" * width)
                logger.log_info1("DSRG Reference Relaxation Summary".center(width))
                logger.log_info1("=" * width)
                logger.log_info1(
                    f"{'Iteration':>10} {'E0 (a.u.)':>25} {'Edsrg (a.u.)':>25} {'Erelaxed (a.u.)':>25}"
                )
                logger.log_info1("-" * width)
            self.relax_energies[irelax, 0] = self.E_dsrg.real
            self.relax_energies[irelax, 2] = self.ints["E"].real
            if irelax == 0:
                # relax a copy, so that the reference's CI solver keeps the bare
                # Hamiltonian and the reference states
                self.ci_solver = fresh_copy(self.ci_solver)(self.parent_method)
            self.E_relaxed_ref = self.do_reference_relaxation()
            self.relax_eigvals_history.append(self.relax_eigvals)
            self.relax_energies[irelax, 1] = self.E_relaxed_ref.real

            logger.log_info1(
                f"{irelax:>10d} {self.relax_energies[irelax,2]:>25.12f} {self.relax_energies[irelax,0]:>25.12f} {self.relax_energies[irelax,1]:>25.12f}"
            )

            last = irelax == self.nrelax - 1
            # "once" and "twice" run a fixed number of relaxations
            if last and self._fixed_relaxations:
                self.converged = True
                break

            self.converged = self.test_relaxation_convergence(irelax)
            if self.converged or last:
                break

            self.ints, self.cumulants = self.get_integrals()
            self.E_dsrg = self._solve(form_hbar)
            self.E = self.E_dsrg

        if self.nrelax > 0 and not self.converged:
            logger.log_warning(
                f"DSRG reference relaxation did not converge in {self.nrelax} iterations."
            )
        if self.nrelax > 0:
            logger.log_info1("=" * width)
        logger.log_info1("\nFinal DSRG energies (a.u.):")
        logger.log_info1(f"  E0       : {self.ints['E'].real:.12f}")
        logger.log_info1(f"  Edsrg    : {self.E_dsrg.real:.12f}")
        if self.nrelax > 0:
            logger.log_info1(f"  Erelaxed : {self.E_relaxed_ref.real:.12f}")
            if len(self.relax_eigvals) > 1:
                logger.log_info1("")
                pretty_print_ci_summary(
                    self.ci_solver.sa_info, self.ci_solver.evals_per_solver
                )
        self.relax_eigvals_history = np.array(self.relax_eigvals_history)
        self.executed = True
        return self

    def test_relaxation_convergence(self, irelax):
        if irelax == 0:
            return False

        delta_fixed_ref = abs(
            self.relax_energies[irelax, 0] - self.relax_energies[irelax - 1, 0]
        )
        delta_relaxed_ref = abs(
            self.relax_energies[irelax, 1] - self.relax_energies[irelax - 1, 1]
        )
        deltas = [delta_fixed_ref, delta_relaxed_ref]
        # 1- and 2-QDSRG approximate the RDMs, so the two energies differ at
        # self-consistency. The relativistic methods have no cumulant_approximation.
        if getattr(self, "cumulant_approximation", "full") in ("full", "2p-qdsrg"):
            deltas.append(
                abs(self.relax_energies[irelax, 1] - self.relax_energies[irelax, 0])
            )
        return all(e < self.relax_tol for e in deltas)

    def do_reference_relaxation(self):
        self._build_hbar()
        self._release_ints()
        self.ci_solver.set_ints(self.hbar.hbar0, self.hbar.hbar1, self.hbar.hbar2)
        self.ci_solver.run()
        e_relaxed = self.ci_solver.compute_average_energy()
        self.relax_eigvals = self.ci_solver.evals_flat.copy()
        return e_relaxed

    def _release_ints(self):
        """Free integrals that the next get_integrals rebuilds, before the CI solve."""

    @abstractmethod
    def solve_dsrg(self): ...

    @abstractmethod
    def get_integrals(self): ...

    @abstractmethod
    def _build_hbar(self): ...
