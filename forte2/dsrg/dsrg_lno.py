from contextlib import nullcontext
from dataclasses import dataclass, field
from threading import Lock

import numpy as np
from numpy.typing import NDArray
from scipy.sparse.csgraph import connected_components

from forte2.helpers import logger, parallel
from forte2.helpers.matrix_functions import invsqrt_matrix
from forte2.jkbuilder.jkbuilder import FockBuilderOTF
from forte2.jkbuilder.screened_jkbuilder import FockBuilderScreened
from forte2.lib import cpp_helpers
from forte2.orbitals.orbital_charges import IAO
from forte2.orbitals.pipek_mezey import pipek_mezey_rotation
from forte2.state import MOSpace

from .dsrg_common import _DSRGHelper
from .dsrg_fno import DSRG_FNO, _TruncatedReference
from .dsrg_mrpt2 import DSRG_MRPT2
from .dsrg_mrpt3 import DSRG_MRPT3
from .lno_domains import _LocalPT2
from .utils import compute_t2_block, rotate_active_ints


@dataclass
class LNOCluster:
    """
    One cluster of an LNO calculation and its share of the correlation energy.

    Attributes
    ----------
    target : int | None
        The localized core orbital whose energy the cluster gives, or None for the
        cluster of the amplitudes without core indices.
    ncore : int
        The number of core orbitals in the cluster.
    nvirt : int
        The number of virtual orbitals in the cluster.
    naux : int
        The number of auxiliary functions in the cluster.
    e_pt2 : float
        The DSRG-MRPT2 energy of the target in the cluster.
    e_pt3 : float
        The sum of the third-order terms of the target in the cluster.
    """

    target: int | None
    ncore: int
    nvirt: int
    naux: int
    e_pt2: float
    e_pt3: float


@dataclass
class LNO_DSRG_MRPT3(DSRG_MRPT2):
    r"""
    Local natural orbital (LNO) DSRG-MRPT3.

    The DSRG energy and active-space effective Hamiltonian are linear in the
    amplitudes of the outermost commutator, so each splits exactly into one term per
    localized core orbital, plus one of the amplitudes without core indices. Each term
    is computed by the canonical
    DSRG-MRPT3 code in a cluster: the active orbitals, the target core orbital,
    and the natural orbitals that couple to it most strongly. The energy is

    .. math::
        E = E_\mathrm{PT2} + \sum_k E^{(3)}_k,

    where :math:`E_\mathrm{PT2}` is the DSRG-MRPT2 energy in the full orbital
    space and :math:`E^{(3)}_k` are the third-order terms of cluster :math:`k`. The
    effective Hamiltonian that relaxes the reference is built in the same way.

    Parameters
    ----------
    flow_param : float, optional, default=0.5
        The flow parameter, for both DSRG-MRPT2 and DSRG-MRPT3.
    core_cutoff : float, optional, default=1e-5
        Keep the core natural orbitals with an occupation number (of holes) of at
        least this value.
    virtual_cutoff : float, optional, default=1e-5
        Keep the virtual natural orbitals with an occupation number of at least
        this value. The default suits energy differences. Use 1e-6 for total
        energies.
    auxiliary_cutoff : float, optional, default=3e-3
        Keep the natural auxiliary functions of each cluster with an eigenvalue
        (in Hartree) of at least this value [1]_. Zero keeps the auxiliary basis of
        the whole molecule. If all five cutoffs are zero, the result is that of
        DSRG-MRPT3, unless ``local_pt2=True``.
    fitting_cutoff : float, optional, default=0.0
        Fit the integrals of each cluster with the auxiliary functions of nearby atoms
        only. An atom is nearby if the orbitals of the cluster span at least this
        fraction of its basis functions. Zero uses all atoms, and 0.1 is a good choice
        for large molecules. A nonzero value requires a `System` with
        ``df_screening_tol``.
    ladder_cutoff : float, optional, default=1e-7
        In each cluster, compute the particle-particle ladder only for the combinations
        of pairs of core orbitals that matter to the energy. This is the largest sum of
        the weights left out, for the parts symmetric and antisymmetric in the virtual
        orbitals each. The errors of the clusters add up: the default changed the
        energies of molecules with up to 27 carbon atoms by less than 0.1 microhartree.
        Zero computes the ladder of every pair.
    local_pt2 : {"auto", True, False}, optional, default="auto"
        Compute the DSRG-MRPT2 energy, and the natural orbitals of the clusters, in
        domains around each localized core orbital, instead of in the full orbital
        space. "auto" does so if a domain has at most half of the core orbitals on
        average, unless a zero cutoff asks for all orbitals. The same object keeps this
        choice for other geometries of a molecule, so that finite differences and
        geometry optimizations use a single method. Domains require a `System` with
        ``df_screening_tol``.
    pt2_pair_cutoff : float, optional, default=1e-6
        With ``local_pt2``, a domain has the core orbitals with an estimated pair energy
        (in Hartree) of at least this value, or ``core_cutoff`` if that is smaller. The
        energy of the others is estimated.
    pt2_virtual_cutoff : float, optional, default=1e-7
        With ``local_pt2``, a domain has the natural virtual orbitals with an estimated
        occupation number of at least this value, or ``virtual_cutoff`` if that is
        smaller. The energy of the others is estimated.
    relax_reference, relax_maxiter, relax_tol : optional
        The reference relaxation options, as for `DSRG_MRPT3`.
    frozen_core_orbitals, frozen_virtual_orbitals : int | list[int], optional
        Orbitals left out of the correlation treatment, as for `DSRG_MRPT3`.
    cumulant_approximation : {"full", "1-qdsrg", "2-qdsrg", "2p-qdsrg"}, optional, default="full"
        The cumulants retained, as for `DSRG_MRPT3`.
    save_hbar : bool, optional, default=False
        Build ``hbar`` even without reference relaxation.

    Attributes
    ----------
    E_dsrg : float
        The LNO-DSRG-MRPT3 total energy evaluated with the current reference.
    E_pt2 : float
        The DSRG-MRPT2 total energy in the full orbital space, or from the domains if
        `uses_local_pt2`, with the current reference.
    uses_local_pt2 : bool
        Whether the DSRG-MRPT2 energy was computed in domains.
    clusters : list[LNOCluster]
        The size and energies of each cluster, with the current reference.
    E_relaxed_ref, relax_energies, relax_eigvals, relax_eigvals_history, hbar
        As for `DSRG_MRPT3`.

    Notes
    -----
    This class extends `DSRG_MRPT2`, which gives the second-order part.

    The clusters are chosen with the unrelaxed reference and then keep their
    orbitals, so that the energy is a smooth function of the reference while it
    relaxes. The natural orbitals are eigenvectors of the
    spin-free densities :math:`D^i_{ab} = 2 \sum_{jc} (T_{ij}^{ac} T_{ij}^{bc} +
    T_{ij}^{ca} T_{ij}^{cb})` and :math:`D^i_{jk} = 2 \sum_{ab} T_{ij}^{ab}
    T_{ik}^{ab}` of the first-order amplitudes, with :math:`i` localized. They
    leave out the exchange terms and active-space cumulants of the
    DSRG-MRPT2 1-RDM, which keeps them positive semidefinite.

    The natural auxiliary functions are eigenvectors of :math:`\sum_{pq} B^P_{pq}
    B^Q_{pq}`, with :math:`B` the three-index integrals over the orbitals of the
    cluster. A cluster needs far fewer of them than the whole molecule does, and
    the cost of its largest contractions is proportional to their number. Finding them
    still takes the integrals over all auxiliary functions, unless ``fitting_cutoff``
    limits those to nearby atoms.

    With ``local_pt2``, the DSRG-MRPT2 energy is a sum over the localized core orbitals
    as well. The amplitudes of a target use the semicanonical orbitals of its domain:
    the core orbitals that interact with it, and natural virtual orbitals. Amplitudes
    with the diagonal elements of the Fock matrix choose both, and estimate the energy
    that they leave out. The domains and this estimate are kept while the reference
    relaxes. Domains that change with the geometry make the energy slightly
    discontinuous.

    The ladder of the amplitudes with two core indices contributes only to the energy,
    not to the effective Hamiltonian. The energy is linear in it,
    :math:`\sum_{ij} \langle W_{ij}, L(T_{ij}) \rangle`, with :math:`W_{ij}` known in
    advance. Few combinations of the pairs :math:`ij` have a significant weight, because
    the energy is that of one target orbital, and the ladder is computed for those.

    With the optional package threadpoolctl and a BLAS library that it supports, as many
    clusters run at the same time as Forte2 has threads, and BLAS threads share what is
    left. Every running cluster holds its own integrals and amplitudes, so fewer threads
    also need less memory. Otherwise, the clusters run one after another.

    References
    ----------
    .. [1] M. Kállay, "A systematic way for the cost reduction of density fitting methods",
           J. Chem. Phys. 2014, 141, 244113.
    """

    core_cutoff: float = 1e-5
    virtual_cutoff: float = 1e-5
    auxiliary_cutoff: float = 3e-3
    fitting_cutoff: float = 0.0
    ladder_cutoff: float = 1e-7
    local_pt2: bool | str = "auto"
    pt2_pair_cutoff: float = 1e-6
    pt2_virtual_cutoff: float = 1e-7

    clusters: list[LNOCluster] = field(init=False, default_factory=list)
    uses_local_pt2: bool = field(init=False, default=False)

    def __post_init__(self):
        super().__post_init__()
        for name in (
            "core_cutoff",
            "virtual_cutoff",
            "auxiliary_cutoff",
            "fitting_cutoff",
            "ladder_cutoff",
            "pt2_pair_cutoff",
            "pt2_virtual_cutoff",
        ):
            if getattr(self, name) < 0:
                raise ValueError(
                    f"{name} must be non-negative, got {getattr(self, name)}."
                )
        # numpy booleans are fine, but numbers are not
        if self.local_pt2 != "auto" and not isinstance(
            self.local_pt2, (bool, np.bool_)
        ):
            raise ValueError(
                f'local_pt2 must be "auto", True, or False, got {self.local_pt2!r}.'
            )
        if self.local_pt2 != "auto":
            self.local_pt2 = bool(self.local_pt2)
        # The molecule of the last calculation with "auto", and the choice made for it.
        # Unlike other results, this must survive a new geometry.
        self._auto_choice = None, False
        if self.do_compute_1rdm_vv:
            raise ValueError("LNO_DSRG_MRPT3 does not compute a 1-RDM.")

    def __call__(self, parent_method):
        if isinstance(parent_method, DSRG_FNO):
            raise TypeError(
                "LNO_DSRG_MRPT3 cannot use DSRG_FNO as its reference. Use CI or "
                "MCOptimizer."
            )
        return super().__call__(parent_method)

    def _startup(self):
        parent = self.parent_method
        if not parent.executed:
            parent.run()
        if not isinstance(parent.mo_space, MOSpace):
            raise NotImplementedError(
                "LNO_DSRG_MRPT3 supports only MOSpace references, got "
                f"{type(parent.mo_space).__name__}."
            )
        if len(set(parent.mos.irrep_indices[0])) > 1:
            raise ValueError(
                "Localization breaks point-group symmetry, but the orbitals of "
                f"{type(parent).__name__} span more than one irrep. Build the System "
                "with symmetry=False."
            )
        builder = parent.system.fock_builder
        screened = isinstance(builder, FockBuilderScreened)
        for name, needed in (
            ("A nonzero fitting_cutoff", self.fitting_cutoff > 0),
            ("local_pt2=True", self.local_pt2 is True),
        ):
            if needed:
                if not screened:
                    raise ValueError(f"{name} requires a System with df_screening_tol.")
                builder._check_local_fit()
        self._may_use_domains = self.local_pt2 is True or (
            self.local_pt2 == "auto"
            and screened
            and builder.metric_ortho_rtol is None
            and min(self.core_cutoff, self.virtual_cutoff) > 0
        )
        self._domains = self._domain_results = None
        self.uses_local_pt2 = False
        self._spaces = None
        super()._startup()

    def _reference_densities(self):
        # kept for the clusters, which use the same reference
        self._densities = super()._reference_densities()
        return self._densities

    def _add_two_body_integrals(self, ints, cumulants):
        if self._spaces is None and self._may_use_domains:
            self._choose_domains(ints["eps"], cumulants)
        if not self.uses_local_pt2:
            return super()._add_two_body_integrals(ints, cumulants)

        # Everything but B["cv"], the largest block
        B = self._b_blocks(["ca", "aa", "av"])
        labels = [x for x in self.dsrg_helper.hp_2_small_labels if x != "cava"]
        ints["V"] = self._v_blocks(B, labels + ["aaaa"])
        C = {x: self._C_semican[:, sl] for x, sl in self._space_slices.items()}
        # V["cava"][i,u,a,v] = (ia|uv)
        V = self.fock_builder.contract_auxiliary(
            B["aa"].reshape(B["aa"].shape[0], -1), C["c"], C["v"]
        )
        V = V.reshape(self.nact, self.nact, self.ncore, self.nvirt)
        ints["V"]["cava"] = V.transpose(2, 0, 3, 1).copy()
        ints["B"] = None

    def _choose_domains(self, eps, cumulants):
        """Find candidate domains, and decide whether to use them."""
        if self.ncore == 0 or self.nvirt == 0:
            return
        C_loc = self._C_semican[:, self.core] @ self._localize_core()
        local = _LocalPT2(self, eps, cumulants, C_loc)
        domains = local.candidates(self._pt2_cutoffs()[0])
        size = np.mean([len(d.partners) for d in domains])
        if self.local_pt2 is True:
            self.uses_local_pt2 = True
        else:
            molecule = (tuple(self.system.atomic_charges), self.ncore, self.nvirt)
            if molecule != self._auto_choice[0]:
                self._auto_choice = molecule, bool(size <= 0.5 * self.ncore)
            self.uses_local_pt2 = self._auto_choice[1]
        logger.log_info1(
            f"\nLNO-DSRG-MRPT3: domains of {size:.0f} of {self.ncore} core orbitals on "
            f"average, DSRG-MRPT2 in {'the domains' if self.uses_local_pt2 else 'the full space'}"
        )
        if self.uses_local_pt2:
            self._domains, self._C_loc = domains, C_loc

    def _pt2_cutoffs(self):
        """
        The pair and virtual cutoffs of the domains.

        A cluster takes its orbitals from the domain, which therefore needs all those
        that the cutoffs of the cluster ask for.
        """
        return (
            min(self.pt2_pair_cutoff, self.core_cutoff),
            min(self.pt2_virtual_cutoff, self.virtual_cutoff),
        )

    def _solve_domains(self, small=None):
        """
        The results of every domain, in order.

        `small` has the amplitudes that enter the virtual densities of each target from
        the blocks stored in full. If given, the domains are refined first.
        """
        local = _LocalPT2(self, self.ints["eps"], self.cumulants, self._C_loc)
        self.fock_builder.prepare(fitted=False)

        def solve(i):
            domain = self._domains[i]
            if small is None:
                return local.solve(domain)
            integrals = local.refine(domain, small[i], *self._pt2_cutoffs())
            return local.solve(domain, *integrals)

        return list(
            parallel.run_parallel(
                solve, range(self.ncore), lambda i: len(self._domains[i].partners)
            )
        )

    def _compute_pt2_energy_large(self, form_hbar):
        if not self.uses_local_pt2:
            return super()._compute_pt2_energy_large(form_hbar)
        results, self._domain_results = self._domain_results, None
        if results is None:
            results = self._solve_domains()
        if form_hbar:
            self.hbar1 += sum(r.hbar1 for r in results)
        return sum(r.energy for r in results)

    def solve_dsrg(self, form_hbar=False):
        if self._spaces is None:
            if self.uses_local_pt2:
                self._spaces = self._cluster_spaces_from_domains()
            else:
                self._spaces = self._cluster_spaces()
        self.E_pt2 = super().solve_dsrg(form_hbar)
        # the clusters transform their own integrals
        self.ints["B"] = None

        self.clusters = []
        for cluster, hbar1, hbar2 in self._solve_clusters(form_hbar):
            self.clusters.append(cluster)
            if form_hbar:
                self.hbar1 += hbar1
                self.hbar2 += hbar2
        logger.log_info1(f"\n  DSRG-MRPT2 energy: {self.E_pt2:.12f}")
        return self.E_pt2 + sum(c.e_pt3 for c in self.clusters)

    def _solve_clusters(self, form_hbar):
        """Solve the clusters in parallel, and yield their results in order."""
        shared = _SharedData(self, self._densities)
        spaces = self._spaces
        nworkers = parallel.num_workers(len(spaces))
        if not parallel.can_limit_blas() and cpp_helpers.get_num_threads() > 1:
            logger.log_warning(
                "LNO-DSRG-MRPT3 runs one cluster at a time. To run them in parallel, "
                "install threadpoolctl and use a BLAS library that it supports, such as "
                "OpenBLAS or MKL."
            )
        logger.log_info1(
            f"\nLNO-DSRG-MRPT3: {len(spaces)} clusters, {nworkers} at a time, core "
            f"cutoff {self.core_cutoff:.1e}, virtual cutoff {self.virtual_cutoff:.1e}, "
            f"auxiliary cutoff {self.auxiliary_cutoff:.1e}, fitting cutoff "
            f"{self.fitting_cutoff:.1e}"
        )
        logger.log_info1(
            f"{'target':>8} {'ncore':>6} {'nvirt':>6} {'naux':>6} {'E(PT2)':>18} "
            f"{'E(PT3 terms)':>18}"
        )
        for result in parallel.run_parallel(
            lambda space: self._solve_cluster(shared, space, form_hbar),
            spaces,
            lambda space: space.cost(self.nact),
        ):
            cluster = result[0]
            label = "active" if cluster.target is None else cluster.target
            logger.log_info1(
                f"{label:>8} {cluster.ncore:>6d} {cluster.nvirt:>6d} "
                f"{cluster.naux:>6d} "
                f"{cluster.e_pt2:>18.12f} {cluster.e_pt3:>18.12f}"
            )
            yield result

    def _localize_core(self):
        """The rotation from semicanonical to intrinsic bond core orbitals."""
        if self.ncore == 0:
            return np.eye(0)
        iao = IAO.from_mos(self.system, self.mos, self.mo_space)
        Q = iao.charge_matrices(self._C_semican[:, self.core])
        U, Q, _ = pipek_mezey_rotation(Q, exponent=4, maxiter=200, g_tol=1e-7)
        return U @ _separate_equivalent(Q, U.T @ (self.eps[self.core][:, None] * U))

    def _cluster_spaces(self):
        """The orbitals of every cluster, the active one last."""
        U_loc = self._localize_core()
        F = self.ints["F"]
        V = {blk: self.ints["V"][blk] for blk in self.dsrg_helper.hp_2_small_labels}
        _, T2, _ = self._build_tamps(F, V)
        C_core = self._C_semican[:, self.core]
        C_virt = self._C_semican[:, self.virt]

        spaces = []
        for k, (D_core, D_virt) in enumerate(zip(*_lno_densities(self, T2, U_loc))):
            W_virt, nvirt = _natural_orbitals(D_virt, self.virtual_cutoff)
            # A cluster needs a virtual orbital, even if none is above the cutoff.
            nvirt = max(nvirt, min(1, self.nvirt))
            if k == self.ncore:
                target = None
                W_core, ncore = _natural_orbitals(D_core, self.core_cutoff)
            else:
                # natural orbitals of the core space orthogonal to the target
                target, u = k, U_loc[:, k]
                Q = np.linalg.qr(np.column_stack((u, np.eye(self.ncore))))[0][:, 1:]
                W, ncore = _natural_orbitals(Q.T @ D_core @ Q, self.core_cutoff)
                W_core = np.column_stack((u, Q @ W))
                ncore += 1
            spaces.append(
                _ClusterSpace(
                    target, C_core @ W_core[:, :ncore], C_virt @ W_virt[:, :nvirt]
                )
            )
        return spaces

    def _cluster_spaces_from_domains(self):
        """
        The orbitals of every cluster, the active one last, from the domains.

        This also keeps the results of the domains for the DSRG-MRPT2 energy.
        """
        nc, nv = self.ncore, self.nvirt
        S = self.system.ints_overlap()
        C_virt = self._C_semican[:, self.virt]
        F = self.ints["F"]
        V = {blk: self.ints["V"][blk] for blk in self.dsrg_helper.hp_2_small_labels}
        _, T2, _ = self._build_tamps(F, V)
        U = self._C_semican[:, self.core].T @ S @ self._C_loc
        T2 = {
            blk: np.tensordot(U, T, axes=(0, 0)) if blk[0] == "c" else T
            for blk, T in T2.items()
        }
        T_ccaa = np.tensordot(T2["ccaa"], U, axes=(1, 0)).reshape(nc, -1, nc)

        # the stored blocks with a virtual index, as in _lno_densities
        small = np.concatenate(
            (
                T2["caav"].transpose(0, 3, 1, 2).reshape(nc, nv, -1),
                T2["cava"].transpose(0, 2, 1, 3).reshape(nc, nv, -1),
            ),
            axis=2,
        )
        results = self._domain_results = self._solve_domains(small)

        spaces = []
        D_active = np.zeros((nc, nc))
        for k, (domain, result) in enumerate(zip(self._domains, results)):
            partners = domain.partners
            D_active[k, partners] = result.D_active_row

            # core orbitals: the target, then the natural orbitals of its partners
            X = T_ccaa[k][:, partners]
            D = (result.D_core + 2.0 * X.T @ X)[1:, 1:]
            W, ncore = _natural_orbitals(D, self.core_cutoff)
            C_core = np.column_stack(
                (self._C_loc[:, k], self._C_loc[:, partners[1:]] @ W[:, :ncore])
            )

            X = C_virt.T @ S @ domain.C_virt
            L = X.T @ small[k]
            W, nvirt = _natural_orbitals(
                result.D_virt + 2.0 * L @ L.T, self.virtual_cutoff
            )
            # A cluster needs a virtual orbital, even if none is above the cutoff.
            nvirt = max(nvirt, 1)
            spaces.append(_ClusterSpace(k, C_core, domain.C_virt @ W[:, :nvirt]))

        # the cluster of the amplitudes without core indices
        D_active = 0.5 * (D_active + D_active.T)
        for blk in ("caaa", "caav", "cava"):
            T = T2[blk].reshape(nc, -1)
            D_active += 2.0 * T @ T.T
        D_virt = np.zeros((nv, nv))
        for blk, axes in (("aavv", (2, 3)), ("aaav", (3,))):
            for axis in axes:
                T = np.moveaxis(T2[blk], axis, 0).reshape(nv, -1)
                D_virt += 2.0 * T @ T.T
        W_core, ncore = _natural_orbitals(D_active, self.core_cutoff)
        W_virt, nvirt = _natural_orbitals(D_virt, self.virtual_cutoff)
        spaces.append(
            _ClusterSpace(
                None,
                self._C_loc @ W_core[:, :ncore],
                C_virt @ W_virt[:, : max(nvirt, 1)],
            )
        )
        return spaces

    def _solve_cluster(self, shared, space, form_hbar):
        """
        The energies of one cluster, and its third-order part of hbar1 and hbar2.

        Clusters run at the same time, so this must not modify ``self``, ``shared``
        or ``space``.
        """
        # the retained orbitals come first in both spaces
        ms = self.mo_space
        contig = self.mos.permute(ms.orig_to_contig)
        for C_kept, sl, contig_sl in (
            (space.C_core, self.core, ms.core),
            (space.C_virt, self.virt, ms.virt),
        ):
            C = self._C_semican[:, sl]
            Q = np.linalg.qr(C.T @ shared.S @ C_kept, mode="complete")[0]
            rest = C @ Q[:, C_kept.shape[1] :]
            contig.C[0][:, contig_sl] = np.hstack((C_kept, rest))
        orig = np.asarray(ms.orig_to_contig)
        mo_space = ms.update_frozen_orbitals(
            frozen_core_orbitals=sorted(
                ms.frozen_core_orbitals + orig[ms.core][space.ncore :].tolist()
            ),
            frozen_virtual_orbitals=sorted(
                ms.frozen_virtual_orbitals + orig[ms.virt][space.nvirt :].tolist()
            ),
        )
        mos = contig.permute(ms.contig_to_orig)

        solver = _ClusterMRPT3(
            flow_param=self.flow_param,
            cumulant_approximation=self.cumulant_approximation,
        )(_TruncatedReference(self.system, mos, mo_space, self.parent_method.ci_solver))
        solver.shared = shared
        solver.auxiliary_cutoff = self.auxiliary_cutoff
        solver.fitting_cutoff = self.fitting_cutoff
        solver.ladder_cutoff = self.ladder_cutoff
        if space.target is not None:
            solver.C_target = space.C_core[:, 0]
        solver._startup()
        solver.solve_dsrg(form_hbar)
        cluster = LNOCluster(
            target=space.target,
            ncore=space.ncore,
            nvirt=space.nvirt,
            naux=solver.naux,
            e_pt2=float(solver.e_dsrg_mrpt2),
            e_pt3=float(
                solver.e_dsrg_mrpt3_1 + solver.e_dsrg_mrpt3_2 + solver.e_dsrg_mrpt3_3
            ),
        )
        if not form_hbar:
            return cluster, None, None
        # The semicanonical active orbitals of the cluster can differ from those
        # here by signs, or by a rotation of degenerate orbitals.
        U = self.Uactv.T @ solver.Uactv
        return cluster, *rotate_active_ints(solver.hbar1, solver.hbar2, U)


@dataclass
class _ClusterSpace:
    """
    The orbitals of a cluster.

    The target, if any, is the first core orbital.
    """

    target: int | None
    C_core: NDArray
    C_virt: NDArray

    @property
    def ncore(self):
        return self.C_core.shape[1]

    @property
    def nvirt(self):
        return self.C_virt.shape[1]

    def cost(self, nact):
        """The scaling of the particle-particle ladder, up to a constant."""
        if self.target is None:
            pairs = nact**2
        else:
            pairs = self.ncore * (self.ncore + 2 * nact)
        return pairs * self.nvirt**3


class _SharedData:
    """
    What every cluster would otherwise recompute for the same reference.

    Computing it up front also keeps the CI solver and the AO integral engines
    out of the threads that solve the clusters.
    """

    def __init__(self, pt2, densities):
        system, ms = pt2.system, pt2.mo_space
        self.densities = densities
        self.S = system.ints_overlap()
        self.fock_ao = system.fock_builder.build_generalized_fock(
            C_core=pt2._C[:, ms.docc], C_act=pt2._C[:, ms.actv], g1=densities[0]
        )
        # the on-the-fly builder transforms integrals through buffers it reuses
        otf = isinstance(system.fock_builder, FockBuilderOTF)
        self.b_lock = Lock() if otf else nullcontext()
        self._ao_ranges = np.array(system.basis.center_first_and_last)
        self._S_half = invsqrt_matrix(self.S, rtol=0.0)[1]

    def nearby_atoms(self, C, cutoff):
        """The atoms with at least a fraction `cutoff` of their basis spanned by C."""
        weights = np.sum((self._S_half @ C) ** 2, axis=1)
        fractions = np.array([weights[i:j].mean() for i, j in self._ao_ranges])
        return np.flatnonzero(fractions >= min(cutoff, fractions.max()))


class _ClusterMRPT3(DSRG_MRPT3):
    """DSRG-MRPT3 for one target of an LNO calculation."""

    C_target: NDArray | None = None
    shared: _SharedData | None = None
    auxiliary_cutoff: float = 0.0
    fitting_cutoff: float = 0.0
    ladder_cutoff: float = 0.0

    def get_integrals(self):
        fock_ao = self.shared.fock_ao
        self.semicanonicalizer._build_fock = lambda g1, C: C.T @ fock_ao @ C
        ints, cumulants = super().get_integrals()
        x = None
        if self.C_target is not None:
            x = self._C_semican[:, self.core].T @ self.shared.S @ self.C_target
        self.dsrg_helper = _ProjectedDSRGHelper(self, x)
        return ints, cumulants

    def _reference_densities(self):
        return self.shared.densities

    def _b_blocks(self, pairs):
        # Transform all orbitals of the cluster at once. The pass over the AO
        # integrals, which are much larger than those of the cluster, is what costs.
        C = {x: self._C_semican[:, self._space_slices[x]] for x in "cav"}
        C_all = np.hstack(list(C.values()))
        with self.shared.b_lock:
            if self.fitting_cutoff > 0:
                atoms = self.shared.nearby_atoms(C_all, self.fitting_cutoff)
                B_all = self.fock_builder.B_tensor_local_fit(C_all, C_all, atoms)
            else:
                B_all = self.fock_builder.B_tensor_gen_block(C_all, C_all)
        if self.auxiliary_cutoff > 0:
            B_all = _compress_auxiliary(B_all, self.auxiliary_cutoff)
        self.naux = B_all.shape[0]

        ends = np.cumsum([c.shape[1] for c in C.values()])
        sl = {x: slice(end - C[x].shape[1], end) for x, end in zip(C, ends)}
        B = dict()
        for x, y in pairs:
            B[x + y] = np.ascontiguousarray(B_all[:, sl[x], sl[y]])
            B[y + x] = B[x + y].transpose(0, 2, 1)
        return B

    def _compute_energy_pt2(self, form_hbar):
        # the second-order part of hbar comes from the full orbital space
        return super()._compute_energy_pt2(form_hbar=False)

    def _compute_energy_pt3_2(self, form_hbar):
        # The ladder also contributes to the energy of the third stage, through the
        # intermediate that this stage builds. All of it is added here.
        E = 0.0
        if self.C_target is not None and self.nvirt > 0 and self.ladder_cutoff > 0:
            self.dsrg_helper.ccvv_ladder = False
            E = self._ccvv_ladder_energy()
        return E + super()._compute_energy_pt3_2(form_hbar)

    def _ccvv_ladder_weights(self):
        """
        The derivative of the energy with respect to Y2["ccvv"].

        Y2 is the intermediate that the ladder adds to. The second stage contracts
        X2 with the amplitudes S2 of Y2, and the third contracts the renormalized Y2
        with S2_1, both projected onto the target. Projecting the other factor
        instead gives the same energy.
        """
        project = self.dsrg_helper._project
        e_c, e_v = self.ints["eps"]["c"], self.ints["eps"]["v"]
        W = project("ccvv", self._make_s2({"ccvv": self.X2["ccvv"]})["ccvv"])
        compute_t2_block(W, e_c, e_c, e_v, e_v, self.flow_param)
        d = e_c[:, None, None, None] + e_c[:, None, None] - e_v[:, None] - e_v
        W += np.exp(-self.flow_param * d**2) * project("ccvv", self.S2_1["ccvv"])
        return W

    def _ccvv_ladder_energy(self):
        """The energy from V["vvvv"] contracted with the ccvv amplitudes."""
        nc, nv = self.ncore, self.nvirt
        # T2[ijab] = T2[jiba], so the pairs with i <= j are enough
        i, j = np.triu_indices(nc)
        W = self._ccvv_ladder_weights()[i, j]
        W[i != j] *= 2.0
        T = self.T2_1["ccvv"][i, j]

        # The ladder does not mix matrices that are symmetric in the virtual indices
        # with antisymmetric ones, so one ladder serves a combination of each.
        parts = [
            _reduce_pairs(
                0.5 * (W + sign * W.transpose(0, 2, 1)),
                0.5 * (T + sign * T.transpose(0, 2, 1)),
                self.ladder_cutoff,
            )
            for sign in (1, -1)
        ]
        n = max(len(w) for w, _ in parts)
        W, T = np.zeros((2, n, nv, nv))
        for w, t in parts:
            W[: len(w)] += w
            T[: len(t)] += t

        E = 0.0
        Bvv = self.ints["B"]["vv"]
        for q in self.dsrg_helper._aux_chunks(Bvv.shape[0]):
            # sum_Q B[Q]^T T B[Q] as two GEMMs, as in H2_T2_C2_non_od_large
            B = np.ascontiguousarray(Bvv[q].transpose(1, 0, 2))
            B_m, B_l = B.reshape(nv, -1), B.reshape(-1, nv)
            for w, t in zip(W, T):
                E += np.vdot(w, B_l.T @ (t @ B_m).reshape(-1, nv))
        return E


class _ProjectedDSRGHelper(_DSRGHelper):
    """
    Contraction kernels with their results projected onto one core orbital.

    The energy and the active-space blocks of a commutator are linear in the
    amplitudes, so projecting a core index of theirs onto each orbital of a
    complete set in turn splits them exactly. The kernels that build the
    intermediate operators are left alone, except to skip what is never read.
    """

    def __init__(self, dsrg_obj, x):
        """x holds the target in the cluster core orbitals, or None to keep the
        amplitudes without core indices."""
        super().__init__(dsrg_obj)
        self.x = x
        self.ccvv_ladder = True

    def H_T_C0(self, F, V, T1, T2, S2, cumulants, **kwargs):
        return super().H_T_C0(F, V, *self._targets(T1, T2, S2), cumulants, **kwargs)

    def H_T_C1_aa(self, C1, F, V, T1, T2, S2, cumulants, **kwargs):
        T1, T2, S2 = self._targets(T1, T2, S2)
        super().H_T_C1_aa(C1, F, V, T1, T2, S2, cumulants, **kwargs)

    def H_T_C2_aaaa(self, C2, F, V, T1, T2, S2, cumulants, **kwargs):
        T1, T2, S2 = self._targets(T1, T2, S2)
        super().H_T_C2_aaaa(C2, F, V, T1, T2, S2, cumulants, **kwargs)

    def H2_T2_C2_non_od_large(self, C2, *args, **kwargs):
        # The third-order commutators, which this kernel contributes to, are only
        # contracted with projected amplitudes, block by block. Leave out their
        # blocks that meet no such amplitudes.
        C2 = {blk: C for blk, C in C2.items() if self._is_target(blk)}
        super().H2_T2_C2_non_od_large(C2, *args, ccvv_ladder=self.ccvv_ladder, **kwargs)

    def _is_target(self, blk):
        """Whether the projected amplitudes have this block."""
        # the hole indices come first
        has_core = "c" in blk[: len(blk) // 2]
        return has_core == (self.x is not None)

    def _targets(self, *amplitudes):
        return [
            {blk: self._project(blk, t) for blk, t in T.items()} for T in amplitudes
        ]

    def _project(self, blk, t):
        if not self._is_target(blk):
            return np.zeros_like(t)
        if self.x is None:
            return t
        P = np.outer(self.x, self.x)
        first = np.tensordot(P, t, axes=(1, 0))
        if blk[: len(blk) // 2].count("c") == 1:
            return first
        # both core indices share the pair energy, which keeps the pair
        # symmetry T2[ijab] = T2[jiba] that the kernels assume
        return 0.5 * (first + np.einsum("jk,ikab->ijab", P, t, optimize=True))


def _separate_equivalent(Q, F, tol=1e-3):
    """
    The rotation that makes localized orbitals with the same atomic charges unique.

    The localization cannot tell orbitals with the same charges on every atom from their
    combinations, for example two lone pairs of an atom, so which ones it finds depends
    on rounding. This rotates each such set to diagonalize its Fock matrix.

    Parameters
    ----------
    Q : NDArray
        The charge matrices of the localized orbitals, shape (natom, norb, norb).
    F : NDArray
        The Fock matrix of the localized orbitals.
    tol : float, optional, default=1e-3
        How much the charges of any two combinations of equivalent orbitals may differ.

    Returns
    -------
    NDArray
        The orthogonal rotation, shape (norb, norb).
    """
    q = np.einsum("aii->ai", Q)
    # the difference of the eigenvalues of each 2 x 2 block of Q, which does not depend
    # on how the pair is rotated
    split = np.sqrt((q[:, :, None] - q[:, None, :]) ** 2 + 4.0 * Q**2).max(axis=0)
    np.fill_diagonal(split, 0.0)
    nsets, sets = connected_components(split < tol, directed=False)
    U = np.eye(len(F))
    for i in range(nsets):
        block = np.ix_(*[np.flatnonzero(sets == i)] * 2)
        U[block] = np.linalg.eigh(F[block])[1]
    return U


def _natural_orbitals(D, cutoff):
    """Eigenvectors of D by descending occupation, and the number to keep.

    A zero cutoff keeps them all, whatever the sign of the numerical noise.
    """
    occ, W = np.linalg.eigh(D)
    nkeep = len(occ) if cutoff == 0 else int(np.sum(occ >= cutoff))
    return W[:, ::-1], nkeep


def _reduce_pairs(W, T, cutoff):
    """
    Combine pairs P into few m with sum_P W[P] x T[P] = sum_m w[m] x t[m].

    The singular values s of the sum, a matrix over the elements of W[P] and T[P],
    are the weights of the combinations. The smallest ones are left out, as long as
    they add up to at most `cutoff`.

    Parameters
    ----------
    W, T : NDArray
        Matrices for each pair, shape (npairs, n, n).
    cutoff : float
        The largest sum of neglected singular values.

    Returns
    -------
    w, t : NDArray
        The combinations, shape (ncombinations, n, n).
    """

    def root(X):
        """R with R R^T = X X^T"""
        s2, U = np.linalg.eigh(X @ X.T)
        keep = s2 > np.max(s2, initial=0.0) * 1e-15
        return U[:, keep] * np.sqrt(s2[keep])

    shape = W.shape[1:]
    W, T = (X.reshape(len(X), shape[0] * shape[1]) for X in (W, T))
    R_W, R_T = root(W), root(T)
    if R_W.shape[1] == 0 or R_T.shape[1] == 0:
        return np.zeros((0, *shape)), np.zeros((0, *shape))
    U, s, Vt = np.linalg.svd(R_W.T @ R_T, full_matrices=False)
    n = int(np.sum(np.cumsum(s[::-1])[::-1] > cutoff))
    scale = 1.0 / np.sqrt(s[:n])
    t = (R_W @ U[:, :n] * scale).T @ T
    w = (R_T @ Vt[:n].T * scale).T @ W
    return w.reshape(n, *shape), t.reshape(n, *shape)


def _compress_auxiliary(B, cutoff):
    """
    Three-index integrals B[Q,p,q] in the basis of their natural auxiliary functions.

    Keeps the functions with an eigenvalue of at least `cutoff`, and at least one.
    """
    B_flat = B.reshape(B.shape[0], -1)
    W, nkeep = _natural_orbitals(B_flat @ B_flat.T, cutoff)
    nkeep = max(nkeep, 1)
    return (W[:, :nkeep].T @ B_flat).reshape(nkeep, *B.shape[1:])


def _lno_densities(pt2, T2, U):
    """
    Core and virtual densities of the first-order amplitudes of each target.

    The ccvv, cavv and ccav amplitudes are formed from the three-index integrals
    in slices of one index the target does not carry, so that at most
    max(nc * nv^2, nc^2 * nv) of them are held at a time.

    Parameters
    ----------
    pt2 : DSRG_MRPT2
        The DSRG-MRPT2 calculation, with its integrals.
    T2 : dict[str, NDArray]
        The first-order amplitudes of the blocks that DSRG-MRPT2 stores.
    U : NDArray
        The localized core orbitals in the semicanonical ones, shape (nc, nc).

    Returns
    -------
    D_core, D_virt : NDArray
        The densities in the semicanonical basis, shapes (nc + 1, nc, nc) and
        (nc + 1, nv, nv). The last ones are those of the amplitudes without core
        indices.
    """
    nc, na, nv = pt2.ncore, pt2.nact, pt2.nvirt
    B_cv, B_ca, B_va = (pt2.ints["B"][blk] for blk in ("cv", "ca", "va"))
    e_c, e_a, e_v = (pt2.ints["eps"][x] for x in "cav")
    D_core = np.zeros((nc + 1, nc, nc))
    D_virt = np.zeros((nc + 1, nv, nv))
    Dc, Dv = D_core[:nc], D_virt[:nc]  # views of the core targets

    def amplitudes(V, *eps):
        # the kernel writes in place and needs a contiguous four-index block
        V = np.ascontiguousarray(V)[..., None]
        compute_t2_block(V, *eps, pt2.flow_param)
        return V[..., 0]

    def localize(T):
        """T[m, ...] -> T[i, ...], with i a localized orbital"""
        return np.tensordot(U, T, axes=(0, 0))

    def add_outer(D, L, axis):
        """D[i,p,q] += 2 sum_r L[i,p,r] L[i,q,r], with p on `axis` of L"""
        L = np.moveaxis(L, axis, 1)
        L = L.reshape(*L.shape[:2], np.prod(L.shape[2:], dtype=int))
        D += 2.0 * L @ L.transpose(0, 2, 1)

    # The slice index has to come last for `amplitudes`, so its denominator is
    # passed with the opposite sign when it is a hole.
    if nc > 0 and nv > 0:
        for n in range(nc):
            # T[m,e,f] = T2[mnef]
            V = np.tensordot(B_cv, B_cv[n], axes=(2, 1))
            L = localize(amplitudes(V, e_c, -e_v, e_v, -e_c[n : n + 1]))
            add_outer(Dv, L, 1)
            add_outer(Dv, L, 2)
        for f in range(nv):
            # T[m,n,e] = T2[mnef]
            V = np.tensordot(B_cv, B_cv[:, f], axes=(2, 1)).transpose(0, 2, 1)
            L = localize(amplitudes(V, e_c, e_c, e_v, e_v[f : f + 1]))
            add_outer(Dc, L, 1)
        for u in range(na):
            # T[m,e,f] = T2[muef]
            V = np.tensordot(B_cv, B_va[:, u], axes=(2, 1))
            T = amplitudes(V, e_c, -e_v, e_v, -e_a[u : u + 1])
            add_outer(D_core[nc:], T[None], 1)
            L = localize(T)
            add_outer(Dv, L, 1)
            add_outer(Dv, L, 2)
        for u in range(na):
            # T[m,n,e] = T2[mnue]
            V = np.tensordot(B_ca[:, u], B_cv, axes=(1, 2))
            T = amplitudes(V, e_c, e_c, e_v, e_a[u : u + 1])
            for L in (localize(T), localize(T.transpose(1, 0, 2))):
                add_outer(Dc, L, 1)
                add_outer(Dv, L, 2)

    # The stored blocks. The two core indices of ccaa are equivalent.
    if nc > 0:
        add_outer(Dc, localize(T2["ccaa"]), 1)
        add_outer(Dv, localize(T2["caav"]), 3)
        add_outer(Dv, localize(T2["cava"]), 2)
        for blk in ("caaa", "caav", "cava"):
            add_outer(D_core[nc:], T2[blk][None], 1)
    add_outer(D_virt[nc:], T2["aavv"][None], 3)
    add_outer(D_virt[nc:], T2["aavv"][None], 4)
    add_outer(D_virt[nc:], T2["aaav"][None], 4)
    return D_core, D_virt
