import numpy as np
from typing import Any
from numpy.typing import NDArray
import scipy as sp
from forte2.base_classes import ActiveSpaceDriver
from forte2.lib import cpp_helpers
from forte2.jkbuilder import RestrictedMOIntegrals
from itertools import combinations, product, permutations


class MutualCorrelationAnalysis:
    """
    Performs a mutual correlation analysis.

    Parameters
    ----------
    driver : forte2 driver object of type ActiveSpaceDriver 
        The object from which to extract the RDMs. This should be a driver that owns a solver (`CI`, `MCOptimizer`).
    root : int, optional
        The root index for which to perform the analysis. Default is 0.
    sub_solver_index : int, optional
        The index of the sub-solver within the active space solver. Default is 0.

    Attributes
    ----------
    total_correlation : float
        Total correlation measure.
    M1 : NDArray
        Single orbital correlation measure.
    M2 : NDArray
        Dyad mutual correlation measure.
    M3 : NDArray
        Triad mutual correlation measure.
    M4 : NDArray
        Tetrad mutual correlation measure.
    Q : NDArray
        Orthogonal transformation matrix to form the maximally correlated orbitals.

    Notes
    ----------------------
    This analysis takes a driver that owns an active-space solver (`CI` or
    `MCOptimizer`) and reaches the workers through `solver.ci_solver.sub_solvers`.
    It expects the following API on the selected sub-solver:

    - make_rdm(root, order=1, spin_type="sd") -> tuple[NDArray, NDArray]
            Returns (γa, γb) spin-dependent 1-RDMs with shape (norb, norb) each.
    - make_rdm(root, order=2, spin_type="sd") -> tuple[NDArray, NDArray, NDArray]
            Returns (γaa, γab, γbb) spin-dependent 2-RDMs.
            γaa and γbb are packed (lower-triangular pair indices) and are
            converted to full (norb, norb, norb, norb) tensors via
            `cpp_helpers.packed_tensor4_to_tensor4`. γab is already full with shape
            (norb, norb, norb, norb).

    Derived tensors and outputs:
    - Γ1 = γa + γb with shape (norb, norb).
    - Cumulants λaa, λab, λbb with shape (norb, norb, norb, norb) each.
    - total_correlation: scalar.
    - M1: shape (norb,), orbital correlation.
    - M2: shape (norb, norb), dyad mutual correlations (diagonal zeroed).
    - M3: shape (norb, norb, norb), triad mutual correlations (entries with
        any repeated indices are zeroed).
    - M4: shape (norb, norb, norb, norb), tetrad mutual correlations (entries
        with any repeated pair of indices are zeroed).
    - Q: shape (norb, norb), real orthogonal matrix from expm of a real
        antisymmetric generator. Stored after `optimize_orbitals`.

    Notes:
    - This implementation targets the non-relativistic case.
    """

    def __init__(self, driver, root=0, sub_solver_index=0):
        self.Q = None

        # check that a driver is passed before attempting to extract properties
        if not isinstance(driver, ActiveSpaceDriver):
            raise TypeError("driver must be an ActiveSpaceDriver, for example, forte2.CI or forte2.MCOptimizer")

        self.active_mo_indices = driver.mo_space.active_indices[:]

        sub_solver = driver.ci_solver.sub_solvers[sub_solver_index]

        # extract the spin-dependent 1-RDM  from the solver
        γa, γb = sub_solver.make_rdm(root, order=1, spin_type="sd")

        # compute the spin-dependent 1-RDM
        self.Γ1 = γa + γb

        # extract the spin-dependent 2-RDM from the solver
        γaa, γab, γbb = sub_solver.make_rdm(root, order=2, spin_type="sd")

        # convert packed 2-RDMs to full tensors (only the aa and bb components are packed)
        γaa = cpp_helpers.packed_tensor4_to_tensor4(γaa)
        γbb = cpp_helpers.packed_tensor4_to_tensor4(γbb)

        # convert the spin-dependent 2-RDMs to cumulants
        self.λaa = (
            γaa - np.einsum("pr,qs->pqrs", γa, γa) + np.einsum("ps,qr->pqrs", γa, γa)
        )
        self.λab = γab - np.einsum("pr,qs->pqrs", γa, γb)
        self.λbb = (
            γbb - np.einsum("pr,qs->pqrs", γb, γb) + np.einsum("ps,qr->pqrs", γb, γb)
        )

        # compute the various mutual correlation measures
        self._compute_mutual_correlation_measures(self.λaa, self.λab, self.λbb)

        # Verify that the total correlation is consistent with the sum of the mutual correlations
        total = self.M1.sum()
        total += self.M2.sum() / 2
        total += self.M3.sum() / 6
        total += self.M4.sum() / 24
        assert np.isclose(total, self.total_correlation, atol=1e-8, rtol=0)

    def _compute_mutual_correlation_measures(self, λaa, λab, λbb) -> None:
        """Recomputes the mutual correlation measures from the current cumulant RDMs."""
        C_PQRS = self._spin_free_correlation(λaa, λab, λbb)
        self.total_correlation = self._total_correlation(λaa, λab, λbb)
        self.M1 = self._orbital_correlation(C_PQRS)
        self.M2 = self._dyad_mutual_correlation(C_PQRS)
        self.M3 = self._triad_mutual_correlation(C_PQRS)
        self.M4 = self._tetrad_mutual_correlation(C_PQRS)

    def _total_correlation(self, λaa, λab, λbb) -> np.floating[Any] | np.float64:
        """Computes the total correlation from the cumulant 2-RDMs."""
        return 0.25 * (
            np.linalg.norm(λaa) ** 2
            + 4 * np.linalg.norm(λab) ** 2
            + np.linalg.norm(λbb) ** 2
        )

    def _spin_free_correlation(self, λaa, λab, λbb) -> NDArray:
        """
        Computes the spin-free correlation C_PQRS from the spin-dependent cumulant 2-RDMs.
        Here we take the absolute value squared of the cumulants so this can work with complex quantities.
        """
        C_PQRS = 0.25 * (np.abs(λaa) ** 2).copy()
        C_PQRS += 0.25 * (np.abs(λab) ** 2)
        C_PQRS += 0.25 * np.einsum("ijlk->ijkl", np.abs(λab) ** 2)
        C_PQRS += 0.25 * np.einsum("jikl->ijkl", np.abs(λab) ** 2)
        C_PQRS += 0.25 * np.einsum("jilk->ijkl", np.abs(λab) ** 2)
        C_PQRS += 0.25 * (np.abs(λbb) ** 2)
        return C_PQRS

    def _orbital_correlation(self, C_PQRS) -> NDArray:
        """Computes the orbital correlation from the spin-free correlation C_PQRS."""
        M1 = np.einsum("iiii->i", C_PQRS).copy()
        return M1

    def _dyad_mutual_correlation(self, C_PQRS) -> NDArray:
        """Computes the dyad mutual correlation M2 from the spin-free correlation C_PQRS."""
        M2 = 4 * np.einsum("iiij->ij", C_PQRS).copy()
        M2 += 2 * np.einsum("iijj->ij", C_PQRS)
        M2 += 4 * np.einsum("ijij->ij", C_PQRS)
        M2 += 4 * np.einsum("ijjj->ij", C_PQRS)
        # zero the diagonal
        idx = np.arange(M2.shape[0])
        M2[idx, idx] = 0
        return M2

    def _triad_mutual_correlation(self, C_PQRS) -> NDArray:
        """Computes the triad mutual correlation M3 from the spin-free correlation C_PQRS."""
        M3 = 4 * np.einsum("ijkk->ijk", C_PQRS).copy()
        M3 += 8 * np.einsum("ikjk->ijk", C_PQRS)
        M3 += 4 * np.einsum("ikjj->ijk", C_PQRS)
        M3 += 8 * np.einsum("ijkj->ijk", C_PQRS)
        M3 += 4 * np.einsum("jkii->ijk", C_PQRS)
        M3 += 8 * np.einsum("ijik->ijk", C_PQRS)
        # zero the terms with any two equal indices
        idx = np.arange(M3.shape[0])
        M3[idx, idx, :] = 0
        M3[idx, :, idx] = 0
        M3[:, idx, idx] = 0
        return M3

    def _tetrad_mutual_correlation(self, C_PQRS) -> NDArray:
        """Computes the tetrad mutual correlation M4 from the spin-free correlation C_PQRS."""
        M4 = 8 * C_PQRS.copy()
        M4 += 8 * np.einsum("ikjl->ijkl", C_PQRS)
        M4 += 8 * np.einsum("iljk->ijkl", C_PQRS)
        # zero the terms with any two equal indices
        idx = np.arange(M4.shape[0])
        M4[idx, idx, :, :] = 0
        M4[idx, :, idx, :] = 0
        M4[idx, :, :, idx] = 0
        M4[:, idx, idx, :] = 0
        M4[:, idx, :, idx] = 0
        M4[:, :, idx, idx] = 0
        return M4

    def mutual_correlation_matrix_summary(self, print_threshold: float = 7.5e-4) -> str:
        """
        Generates a summary of the mutual correlation matrix M2.

        Parameters
        ----------
        print_threshold : float, optional, default=7.5e-4
            Only values greater than this threshold are printed.

        Returns
        -------
        summary : str
            A formatted string summarizing the mutual correlation matrix M2.
        """

        s_lines = [
            f"Total λ2 Correlation: {self.total_correlation:8.6f}",
            f"Mutual Correlation Matrix M2 (only values > {print_threshold:.1e}):",
            "=====================",
            "    P     Q      M_PQ",
            "---------------------",
        ]

        # get the upper triangle indices and values
        M2_vals = []
        for i in range(self.M2.shape[0]):
            for j in range(i + 1, self.M2.shape[1]):
                M2_vals.append(
                    (
                        self.M2[i, j],
                        self.active_mo_indices[i],
                        self.active_mo_indices[j],
                    )
                )
        M2_vals.sort(reverse=True, key=lambda x: x[0])

        for val, i, j in M2_vals:
            if val < print_threshold:
                break
            s_lines.append(f"{i:>5} {j:>5}  {val:8.6f}")

        s_lines.append("=====================")

        return "\n".join(s_lines)

    def optimize_orbitals(
        self, k=2, random_guess_noise=0.001, method="L-BFGS-B", seed: int | None = None
    ) -> NDArray:
        """
        Optimize the orbitals by maximizing the sum of the k-th power of the mutual correlation M2.

        Parameters
        ----------
        k : int, optional, default=2
            The power to which to raise the mutual correlation values in the cost function.
        random_guess_noise : float, optional, default=0.001
            The amplitude of the random noise to add to the initial guess for the antisymmetric matrix.
        method : str, optional, default="L-BFGS-B"
            The optimization method to use.
        seed : int | None, optional
            Seed for the random initial antisymmetric matrix. If None, a
            nondeterministic seed is used (different results across runs).

        Returns
        -------
        Q : NDArray
            The optimized orthogonal transformation matrix.
        """

        # Generate a random antisymmetric matrix
        N = self.Γ1.shape[0]
        # If seed is None, default_rng uses a nondeterministic seed
        rng = np.random.default_rng(seed)
        a = rng.random(N**2) * random_guess_noise

        # define the objective function to minimize
        def objective(x):
            # construct the orthogonal matrix Q from the antisymmetric matrix A
            A = x.reshape(N, N)
            A = A - A.T
            Q = sp.linalg.expm(A)

            # apply the orthogonal transformation to the RDMs
            λaa_trans = np.einsum(
                "pqrs,pi,qj,rk,sl->ijkl", self.λaa, Q, Q, Q, Q, optimize=True
            )
            λab_trans = np.einsum(
                "pqrs,pi,qj,rk,sl->ijkl", self.λab, Q, Q, Q, Q, optimize=True
            )
            λbb_trans = np.einsum(
                "pqrs,pi,qj,rk,sl->ijkl", self.λbb, Q, Q, Q, Q, optimize=True
            )

            # compute the new mutual correlation matrix
            C_PQRS_trans = self._spin_free_correlation(λaa_trans, λab_trans, λbb_trans)
            M2_trans = self._dyad_mutual_correlation(C_PQRS_trans)

            # compute the objective function value
            obj = -np.sum(np.abs(M2_trans) ** k)

            return obj

        # minimize the objective function as a function of the antisymmetric matrix A
        res = sp.optimize.minimize(objective, a, method=method)

        A = res["x"].reshape(N, N)
        A = A - A.T
        Q = sp.linalg.expm(A)
        self.Q = Q

        # Apply the orthogonal transformation to the 1-RDM and 2-RDM cumulants
        self.Γ1 = np.einsum("pq,pi,qj->ij", self.Γ1, Q, Q)
        self.λaa = np.einsum("pqrs,pi,qj,rk,sl->ijkl", self.λaa, Q, Q, Q, Q)
        self.λab = np.einsum("pqrs,pi,qj,rk,sl->ijkl", self.λab, Q, Q, Q, Q)
        self.λbb = np.einsum("pqrs,pi,qj,rk,sl->ijkl", self.λbb, Q, Q, Q, Q)

        # Recompute the mutual correlation measures
        self._compute_mutual_correlation_measures(self.λaa, self.λab, self.λbb)

        return self.Q

class MutualCorrelationEnergyAnalysis:
    """
    Analyze fragment contributions to the correlation energy from the 2-cumulant.

    Parameters
    ----------
    ci : ActiveSpaceDriver
        A completed active-space driver, such as :class:`forte2.CI` or
        :class:`forte2.MCOptimizer`. Its active-space solver supplies the RDMs.
    fragments : sequence of sequence of int, optional
        Disjoint groups of active molecular-orbital indices. If omitted, each
        active orbital is treated as its own fragment. 
    root : int, optional
        Root used to construct the RDMs. Defaults to 0.
    max_body_order : int, optional
        Highest fragment body order to compute, from one through four.
        Defaults to 4.
    core_orbitals : sequence of int, optional
        Frozen-core orbital indices. If omitted, uses
        ``ci.ci_solver.core_indices``.
    sub_solver_index : int, optional
        Index of the sub-solver whose RDMs are analyzed. Defaults to 0.

    Attributes
    ----------
    fragments : list[list[int]]
        Fragment orbital indices.
    E1 : dict[tuple[int], float]
        One-fragment correlation contributions, keyed by fragment index.
    E2 : dict[tuple[int, int], float]
        Two-fragment contributions, keyed by fragment-index pairs.
    E3 : dict[tuple[int, int, int], float]
        Three-fragment contributions.
    E4 : dict[tuple[int, int, int, int], float]
        Four-fragment contributions.
    total_correlation : float
        Sum of the computed contributions through ``max_body_order``.

    Notes
    -----
    The energy contributions use the spin-free 2-cumulant contraction with
    two-electron integrals. Integral construction is performed once for the
    active orbital space and reused for all fragment combinations.

    Examples
    --------
    >>> analysis = MutualCorrelationEnergyAnalysis(ci)
    >>> analysis.E2[(0, 1)]
    >>> analysis.mce_matrix_summary()
    >>> analysis.get_E2_matrix()
    """

    def __init__(
        self,
        ci,
        fragments=None,
        root=0,
        max_body_order=4,
        core_orbitals=None,
        sub_solver_index=0,
    ):

        self.ci = ci
        self.root = root
        self.max_body_order = max_body_order
        self.core_orbitals = core_orbitals
        self.sub_solver_index = sub_solver_index

        if not isinstance(self.max_body_order, int) or not 1 <= self.max_body_order <= 4:
            raise ValueError("max_body_order must be an integer between 1 and 4")

        if fragments is None:
            self.fragments = [[orb] for orb in ci.mo_space.active_indices]
        else:
            self.fragments = [list(f) for f in fragments]

        self.nfragments = len(self.fragments)

        self.C = self.ci.mos.C[0]
        if self.core_orbitals is None:
            self.core_orbitals = list(self.ci.ci_solver.core_indices)

        ints = RestrictedMOIntegrals(
            system=self.ci.system,
            C=self.C,
            orbitals=self.ci.mo_space.active_indices,
            core_orbitals=self.core_orbitals,
        )
        self.V = ints.V #ints.H not needed for 2-cumulant terms

        self.E1 = {}
        self.E2 = {}
        self.E3 = {}
        self.E4 = {}

        self._build_terms()

    def _build_terms(self):

        n = self.nfragments
        max_order = min(self.max_body_order, n, 4)

        if max_order >= 1:
            for i in range(n):
                self.E1[(i,)] = onefrag_correlation_energy_enumerated(
                    self.ci,
                    self.fragments[i],
                    core_orbitals=self.core_orbitals,
                    root=self.root,
                    sub_solver_index=self.sub_solver_index,
                    C=self.C,
                    V=self.V,
                )

        if max_order >= 2:
            for i, j in combinations(range(n), 2):
                self.E2[(i, j)] = twofrag_correlation_energy_enumerated(
                    self.ci,
                    self.fragments[i],
                    self.fragments[j],
                    core_orbitals=self.core_orbitals,
                    root=self.root,
                    sub_solver_index=self.sub_solver_index,
                    C=self.C,
                    V=self.V,
                )

        if max_order >= 3:
            for i, j, k in combinations(range(n), 3):
                self.E3[(i, j, k)] = threefrag_correlation_energy_enumerated(
                    self.ci,
                    self.fragments[i],
                    self.fragments[j],
                    self.fragments[k],
                    core_orbitals=self.core_orbitals,
                    root=self.root,
                    sub_solver_index=self.sub_solver_index,
                    C=self.C,
                    V=self.V,
                )

        if max_order >= 4:
            for i, j, k, l in combinations(range(n), 4):
                self.E4[(i, j, k, l)] = fourfrag_correlation_energy_enumerated(
                    self.ci,
                    self.fragments[i],
                    self.fragments[j],
                    self.fragments[k],
                    self.fragments[l],
                    core_orbitals=self.core_orbitals,
                    root=self.root,
                    sub_solver_index=self.sub_solver_index,
                    C=self.C,
                    V=self.V,
                )
        #This is really never used if you're evaluating E2. It is not the same as the total CI energy,
        #since it excludes terms not contracted with the 2-cumulant. But retained for completeness
        self.total_correlation = (
           sum(self.E1.values())
           + sum(self.E2.values())
           + sum(self.E3.values())
           + sum(self.E4.values())
        )

    @property
    def fragment_labels(self):
        return [
            frag[0] if len(frag) == 1 else tuple(frag)
            for frag in self.fragments
        ]

    def get_E2_matrix(self):
        """
        Return a symmetric NxN E2 matrix.
        Note that symmetry implies i->j and j->i are both 
        included in upper triangular elements.
        """
        n = self.nfragments
        E2 = np.zeros((n, n))

        for (i, j), value in self.E2.items():
            E2[i, j] = value
            E2[j, i] = value

        return E2

    def get_E3_tensor(self):
        """
        Return full symmetric M3 tensor.
        """
        n = self.nfragments
        E3 = np.zeros((n, n, n))

        for inds, value in self.E3.items():
            for perm in set(permutations(inds)):
                E3[perm] = value

        return E3

    def get_E4_tensor(self):
        """
        Return full symmetric M4 tensor.
        """
        n = self.nfragments
        E4 = np.zeros((n, n, n, n))

        for inds, value in self.E4.items():
            for perm in set(permutations(inds)):
                E4[perm] = value

        return E4

    def mce_matrix_summary(
        self,
        print_threshold=7.5e-4,
    ):

        lines = [
            f"Two-Fragment Correlation Energy E2(Lambda): {sum(self.E2.values()):16.10f}",
            "",
            f"E2(Lambda) AB Terms (|value| > {print_threshold:.1e})",
            "------------------------------------------",
        ]

        entries = [
            (abs(v), v, i, j)
            for (i, j), v in self.E2.items()
        ]
        entries.sort(reverse=True)
        labels = self.fragment_labels

        for _, value, i, j in entries:
            if abs(value) < print_threshold:
                break

            lines.append(
                f"{str(labels[i]):>8} "
                f"{str(labels[j]):>8} "
                f"{value:16.10f}"
            )

        return "\n".join(lines)

    def __repr__(self):
        return (
            f"MutualCorrelationEnergyAnalysis("
            f"nfragments={self.nfragments}, "
            f"total_correlation={sum(self.E2.values()):.8f})"
        )

def _fragment_index_maps(ci, orbital_fragments):
    """
    generate index maps for the 1, 2RDM and 2-electron integral V 
    from the supplied list of orbital fragments.
    """
    frag_orbs, global_subs, local_subs = _subspaces(
        *orbital_fragments,
        rdm_orbitals=ci.mo_space.active_indices,
    )

    nlocal = len(frag_orbs)
    local_to_global = np.empty(nlocal, dtype=int)
    local_to_fragment = np.empty(nlocal, dtype=int)

    for frag_id, (global_sub, local_sub) in enumerate(zip(global_subs, local_subs)):
        for g, l in zip(global_sub, local_sub):
            local_to_global[l] = g
            local_to_fragment[l] = frag_id

    return frag_orbs, local_to_global, local_to_fragment

def _spin_summed_2cumulant(ci, root=0, sub_solver_index=0):
    """
    Returns
    -------
    gamma_1
    gamma_2
    spin_summed_cumulant
    """
    
    ci_solver = ci.ci_solver.sub_solvers[sub_solver_index]

    gamma1 = ci_solver.make_rdm(root, order=1, spin_type="sf")
    gamma2 = ci_solver.make_rdm(root, order=2, spin_type="sf")

    #Using spin-free definition
    spin_summed_2cumulant = gamma2 -np.einsum("pr,qs->pqrs",gamma1, gamma1) + 0.5*np.einsum("ps,qr->pqrs", gamma1, gamma1)

    #Setting 1-rdm to zero, after 2-cumulant is built (MCE definition)
    n = gamma1.shape[0]
    gamma1 = np.zeros((n, n))

    return gamma1, gamma2, spin_summed_2cumulant

def fragment_correlation_energy_enumerated(
    ci,
    *orbital_fragments,
    body_order=None,
    core_orbitals=None,
    root=0,
    C=None,
    V=None,
    sub_solver_index=0,
):

    """
    Compute an n-fragment correlation contribution by explicit
    enumeration of orbital indices.

    One-electron contributions are included only for one- and two-body
    terms, while two-electron cumulant contributions are included for
    body orders one through four.
    """
    
    if core_orbitals is None:
        core_orbitals = tuple(ci.ci_solver.core_indices)
    else:
        core_orbitals = tuple(core_orbitals)
        #check that user-supplied core orbs match ci calc
        if core_orbitals != tuple(ci.ci_solver.core_indices):
            raise ValueError(
                "The supplied core_orbitals do not match ci.core_indices.\n"
                f"core_orbitals = {core_orbitals}\n"
                f"ci.ci_solver.core_indices = {tuple(ci.ci_solver.core_indices)}"
            )
        
    if C is None:
        C = ci.mos.C[0]

    #Compute an n-fragment energy contribution by explicit index enumeration.

    #One-electron terms contribute only to body_order 1 or 2. Two-electron terms
    #can contribute to body_order 1, 2, 3, or 4.

    if body_order < 1 or body_order > 4:
        raise ValueError(f"body_order must be between 1 and 4; got {body_order}")
    if body_order > len(orbital_fragments):
        raise ValueError(
            f"body_order={body_order} cannot exceed the number of fragments "
            f"({len(orbital_fragments)})"
        )

    #build index maps, rdms using helper functions
    frag_orbs, local_to_global, local_to_fragment = _fragment_index_maps(ci, orbital_fragments)
    gamma1, gamma2, spin_summed_cumulant = _spin_summed_2cumulant(
        ci,
        root=root,
        sub_solver_index=sub_solver_index,
    )
    if V is None:
        ints = RestrictedMOIntegrals(
            system=ci.system,
            C=C,
            orbitals=ci.mo_space.active_indices,
            core_orbitals=list(core_orbitals),
        )
        V = ints.V

    nlocal = len(frag_orbs)
    local_range = range(nlocal)

    e2 = 0.0
    for p, q, r, s in product(local_range, repeat=4): 
        #iterates over all indices instead of exploiting symmetry
        if len({local_to_fragment[p],local_to_fragment[q],local_to_fragment[r],local_to_fragment[s]}) == body_order:
            gp, gq, gr, gs = local_to_global[[p, q, r, s]]
            e2 += 0.5 * V[gp, gq, gr, gs] * spin_summed_cumulant[gp, gq, gr, gs]
            #V is a spin-free quantity

    return e2

def onefrag_correlation_energy_enumerated(
    ci, A_orbs, core_orbitals=None, root=0, **kwargs
):
    return fragment_correlation_energy_enumerated(
        ci,
        A_orbs,
        body_order=1,
        core_orbitals=core_orbitals,
        root=root,
        **kwargs,
    )

def twofrag_correlation_energy_enumerated(
    ci, A_orbs, B_orbs, core_orbitals=None, root=0, **kwargs
):
    return fragment_correlation_energy_enumerated(
        ci,
        A_orbs,
        B_orbs,
        body_order=2,
        core_orbitals=core_orbitals,
        root=root,
        **kwargs,
    )

def threefrag_correlation_energy_enumerated(
    ci, A_orbs, B_orbs, C_orbs, core_orbitals=None, root=0, **kwargs
):
    return fragment_correlation_energy_enumerated(
        ci,
        A_orbs,
        B_orbs,
        C_orbs,
        body_order=3,
        core_orbitals=core_orbitals,
        root=root,
        **kwargs,
    )

def fourfrag_correlation_energy_enumerated(
    ci, A_orbs, B_orbs, C_orbs, D_orbs, core_orbitals=None, root=0, **kwargs
):
    return fragment_correlation_energy_enumerated(
        ci,
        A_orbs,
        B_orbs,
        C_orbs,
        D_orbs,
        body_order=4,
        core_orbitals=core_orbitals,
        root=root,
        **kwargs,
    )

def _subspaces(*orbital_subspaces, rdm_orbitals=None):
    """
    This code helps create indexed arrays for mapping user-inputted orbital fragments 
    (which may be noncontiguous) to indexing conventions appropriate for Forte2's 
    integral and RDM tensors. It will also raise an error for bad user-supplied 
    orbital fragments (e.g., non-disjoint subspaces).

    This helper function is also used in the total energy decomposition code
    and should be imported from this script. 
    """
 
    frag_orbs = []
    seen = set() #creates an unorded list of obritals stored in a single variable
     
    for subspace in orbital_subspaces:
        for orb in subspace:
            if orb in seen: #checks if the same orbital has already been added to the unordered list, meaning that orbital is redundant
                raise ValueError(f"Orbital {orb} appears in more than one subspace")
            seen.add(orb)
            frag_orbs.append(orb)

    local_pos = {orb: i for i, orb in enumerate(frag_orbs)}
    local_subspaces = [
        [local_pos[orb] for orb in subspace]
        for subspace in orbital_subspaces
    ] #indexing convention for the two-electron integral V

    if rdm_orbitals is None:
        global_subspaces = [list(subspace) for subspace in orbital_subspaces]
    else:
        rdm_pos = {orb: i for i, orb in enumerate(rdm_orbitals)}
        missing = sorted(set(frag_orbs) - set(rdm_pos))
        if missing:
            raise ValueError(
                f"Fragment orbitals are not present in the RDM orbital space: {missing}"
            )

        global_subspaces = [
            [rdm_pos[orb] for orb in subspace]
            for subspace in orbital_subspaces
        ] #indexing convention for the 2-rdm

    #Example: for a problem with core orbitals [0,1], the fragment active space might be [2,3,4]
    #V wants indices [2,3,4] while 2rdm is built for indices [0,1,2] corresponding to orbitals no. 2, 3, and 4

    return frag_orbs, global_subspaces, local_subspaces
