from dataclasses import dataclass, field

import numpy as np

from forte2.helpers import logger, parallel
from forte2.jkbuilder import FockBuilderScreened
from forte2.lib import cpp_helpers
from forte2.state import MOSpace

from .dsrg_fno import DSRG_FNO, _TruncatedReference
from .dsrg_mrpt2 import DSRG_MRPT2
from .lno_cluster import _ClusterMRPT3, _SharedData
from .lno_domains import _LocalPT2
from .lno_orbitals import (
    _cluster_spaces,
    _full_space_densities,
    _localize_core,
    _localized_amplitudes,
    _virtual_factors,
)
from .utils import rotate_active_ints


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
    This class extends `DSRG_MRPT2`, which gives the second-order part. All equations and
    approximations are described in ``docs/technical_notes/lno_dsrg_mrpt3.tex``.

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
        self._domains = None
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
        if not isinstance(parent.system.fock_builder, FockBuilderScreened):
            for name, needed in (
                ("A nonzero fitting_cutoff", self.fitting_cutoff > 0),
                ("local_pt2=True", self.local_pt2 is True),
            ):
                if needed:
                    raise ValueError(f"{name} requires a System with df_screening_tol.")

        # the orbitals of the clusters, and the domains if there are any
        self._spaces = self._domains = None
        super()._startup()

    @property
    def uses_local_pt2(self):
        return self._domains is not None

    def _reference_densities(self):
        # kept for the clusters, which use the same reference
        self._densities = super()._reference_densities()
        return self._densities

    # Second order

    def _add_two_body_integrals(self, ints, cumulants):
        if self._spaces is None:
            self._C_loc = self._C_semican[:, self.core] @ _localize_core(
                self.system,
                self.mos,
                self.mo_space,
                self._C_semican[:, self.core],
                self.eps[self.core],
            )
            self._domains = self._choose_domains(ints["eps"], cumulants)
        elif self.uses_local_pt2:
            self._domains.set_reference(self, ints["eps"], cumulants)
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
        """The domains, or None to use the full orbital space."""
        if self.local_pt2 is False or min(self.ncore, self.nvirt) == 0:
            return None
        automatic = self.local_pt2 == "auto"
        builder = self.fock_builder
        if automatic and (
            min(self.core_cutoff, self.virtual_cutoff) == 0
            or not isinstance(builder, FockBuilderScreened)
            or not builder.can_fit_locally
        ):
            return None

        # A cluster takes its orbitals from the domain, which therefore needs all those
        # that the cutoffs of the cluster ask for.
        domains = _LocalPT2(
            self,
            eps,
            cumulants,
            self._C_loc,
            min(self.pt2_pair_cutoff, self.core_cutoff),
            min(self.pt2_virtual_cutoff, self.virtual_cutoff),
        )
        size = domains.mean_size()
        use = True
        if automatic:
            molecule = tuple(self.system.atomic_charges), self.ncore, self.nvirt
            if molecule != self._auto_choice[0]:
                self._auto_choice = molecule, size <= 0.5 * self.ncore
            use = self._auto_choice[1]
        logger.log_info1(
            f"\nLNO-DSRG-MRPT3: domains of {size:.0f} of {self.ncore} core orbitals on "
            f"average, DSRG-MRPT2 in the {'domains' if use else 'full space'}"
        )
        return domains if use else None

    def _compute_pt2_energy_large(self, form_hbar):
        if not self.uses_local_pt2:
            return super()._compute_pt2_energy_large(form_hbar)
        results = self._domains.results()
        if form_hbar:
            self.hbar1 += sum(r.hbar1 for r in results)
        return sum(r.energy for r in results)

    def _choose_cluster_spaces(self):
        """The orbitals of every cluster, the active one last."""
        S = self.system.ints_overlap()
        C_virt = self._C_semican[:, self.virt]
        V = {blk: self.ints["V"][blk] for blk in self.dsrg_helper.hp_2_small_labels}
        _, T2, _ = self._build_tamps(self.ints["F"], V)
        U = self._C_semican[:, self.core].T @ S @ self._C_loc
        T2 = _localized_amplitudes(T2, U)
        if self.uses_local_pt2:
            self._domains.refine(_virtual_factors(T2))
            densities = [r.densities for r in self._domains.results()]
        else:
            densities = _full_space_densities(self, U)
        return _cluster_spaces(
            densities,
            T2,
            self._C_loc,
            C_virt,
            S,
            self.core_cutoff,
            self.virtual_cutoff,
        )

    # Third order

    def solve_dsrg(self, form_hbar=False):
        if self._spaces is None:
            self._spaces = self._choose_cluster_spaces()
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
            shared=shared,
            C_target=None if space.target is None else space.C_core[:, 0],
            auxiliary_cutoff=self.auxiliary_cutoff,
            fitting_cutoff=self.fitting_cutoff,
            ladder_cutoff=self.ladder_cutoff,
        )(_TruncatedReference(self.system, mos, mo_space, self.parent_method.ci_solver))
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
