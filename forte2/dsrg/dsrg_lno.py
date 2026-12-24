from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field
from threading import Lock

import numpy as np
from numpy.typing import NDArray

try:
    from threadpoolctl import threadpool_limits
except ImportError:
    threadpool_limits = None

from forte2.base_classes import Method
from forte2.helpers import logger
from forte2.jkbuilder.jkbuilder import FockBuilderOTF
from forte2.lib import cpp_helpers
from forte2.orbitals.orbital_charges import IAO
from forte2.orbitals.pipek_mezey import pipek_mezey_rotation
from forte2.state import MOSpace

from .dsrg_base import DSRGBase
from .dsrg_common import _DSRGHelper
from .dsrg_fno import DSRG_FNO, _TruncatedReference
from .dsrg_mrpt2 import DSRG_MRPT2
from .dsrg_mrpt3 import DSRG_MRPT3
from .sa_dsrg_base import CumulantApproximation, _check_cumulant_approximation
from .utils import compute_t2_block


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
    e_pt2 : float
        The DSRG-MRPT2 energy of the target in the cluster.
    e_pt3 : float
        The sum of the third-order terms of the target in the cluster.
    """

    target: int | None
    ncore: int
    nvirt: int
    e_pt2: float
    e_pt3: float


@dataclass
class LNO_DSRG_MRPT3(Method):
    r"""
    Local natural orbital (LNO) DSRG-MRPT3 energies.

    The DSRG energy is linear in the amplitudes of the outermost commutator, so
    it splits exactly into one term per localized core orbital, plus one of the
    amplitudes without core indices. Each term is computed by the canonical
    DSRG-MRPT3 code in a cluster: the active orbitals, the target core orbital,
    and the natural orbitals that couple to it most strongly. The energy is

    .. math::
        E = E_\mathrm{PT2} + \sum_k E^{(3)}_k,

    where :math:`E_\mathrm{PT2}` is the DSRG-MRPT2 energy in the full orbital
    space and :math:`E^{(3)}_k` are the third-order terms of cluster :math:`k`.

    Parameters
    ----------
    flow_param : float, optional, default=0.5
        The flow parameter, for both DSRG-MRPT2 and DSRG-MRPT3.
    core_cutoff : float, optional, default=1e-5
        Keep the core natural orbitals with an occupation number (of holes) of at
        least this value.
    virtual_cutoff : float, optional, default=1e-6
        Keep the virtual natural orbitals with an occupation number of at least
        this value. Zero cutoffs reproduce DSRG-MRPT3.
    frozen_core_orbitals, frozen_virtual_orbitals : int | list[int], optional
        Orbitals left out of the correlation treatment, as for `DSRG_MRPT3`.
    cumulant_approximation : {"full", "1-qdsrg", "2-qdsrg", "2p-qdsrg"}, optional, default="full"
        The cumulants retained, as for `DSRG_MRPT3`.

    Attributes
    ----------
    E_dsrg : float
        The LNO-DSRG-MRPT3 total energy.
    E_pt2 : float
        The DSRG-MRPT2 total energy in the full orbital space.
    clusters : list[LNOCluster]
        The size and energies of each cluster.

    Notes
    -----
    The reference is not relaxed. The natural orbitals are eigenvectors of the
    spin-free densities :math:`D^i_{ab} = 2 \sum_{jc} (T_{ij}^{ac} T_{ij}^{bc} +
    T_{ij}^{ca} T_{ij}^{cb})` and :math:`D^i_{jk} = 2 \sum_{ab} T_{ij}^{ab}
    T_{ik}^{ab}` of the first-order amplitudes, with :math:`i` localized. They
    leave out the exchange terms and active-space cumulants of the
    DSRG-MRPT2 1-RDM, which keeps them positive semidefinite.

    With the optional package threadpoolctl, as many clusters run at the same time
    as Forte2 has threads, and BLAS threads share what is left. Every running
    cluster holds its own integrals and amplitudes, so fewer threads also need less
    memory. Without threadpoolctl, the clusters run one after another.
    """

    flow_param: float = 0.5
    core_cutoff: float = 1e-5
    virtual_cutoff: float = 1e-6
    frozen_core_orbitals: int | list[int] = None
    frozen_virtual_orbitals: int | list[int] = None
    cumulant_approximation: CumulantApproximation = "full"

    clusters: list[LNOCluster] = field(init=False, default_factory=list)

    def __post_init__(self):
        self.requires = {"system", "mos", "mo_space"}
        self.provides = {"system", "mos", "mo_space"}
        self.requires_attrs |= {"ci_solver": None, "two_component": False}
        for name in ("core_cutoff", "virtual_cutoff"):
            if getattr(self, name) < 0:
                raise ValueError(
                    f"{name} must be non-negative, got {getattr(self, name)}."
                )
        _check_cumulant_approximation(self.cumulant_approximation)

    def __call__(self, parent_method):
        if isinstance(parent_method, (DSRGBase, DSRG_FNO, LNO_DSRG_MRPT3)):
            raise TypeError(
                f"LNO_DSRG_MRPT3 cannot use {type(parent_method).__name__} as its "
                "reference. Use CI or MCOptimizer."
            )
        self._register_parent_method(parent_method)
        return self

    def run(self):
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
        self.system = parent.system
        self.mos = parent.mos.copy()

        logger.log_info1("\nLNO-DSRG-MRPT3: DSRG-MRPT2 in the full orbital space")
        pt2 = _AmplitudePT2(
            flow_param=self.flow_param,
            frozen_core_orbitals=self.frozen_core_orbitals,
            frozen_virtual_orbitals=self.frozen_virtual_orbitals,
            cumulant_approximation=self.cumulant_approximation,
        )(parent)
        pt2.run()
        self.mo_space = pt2.mo_space
        self.E_pt2 = pt2.E_dsrg

        spaces = self._cluster_spaces(pt2)
        # the clusters need none of the full-space integrals and amplitudes
        shared = _SharedData(pt2)
        pt2.ints = pt2.T2 = None

        nworkers, blas_limits = _parallel_setup(len(spaces))
        logger.log_info1(
            f"\nLNO-DSRG-MRPT3: {len(spaces)} clusters, {nworkers} at a time, core "
            f"cutoff {self.core_cutoff:.1e}, virtual cutoff {self.virtual_cutoff:.1e}"
        )
        logger.log_info1(
            f"{'target':>8} {'ncore':>6} {'nvirt':>6} {'E(PT2)':>18} {'E(PT3 terms)':>18}"
        )
        # Start the largest clusters first, so that none of them is left to run
        # alone at the end.
        by_cost = sorted(spaces, key=lambda c: c.cost(pt2.nact), reverse=True)
        self.clusters = []
        with blas_limits, ThreadPoolExecutor(nworkers) as pool:
            futures = {
                space.target: pool.submit(self._solve_cluster, pt2, shared, space)
                for space in by_cost
            }
            try:
                for space in spaces:
                    cluster = futures[space.target].result()
                    self.clusters.append(cluster)
                    label = "active" if cluster.target is None else cluster.target
                    logger.log_info1(
                        f"{label:>8} {cluster.ncore:>6d} {cluster.nvirt:>6d} "
                        f"{cluster.e_pt2:>18.12f} {cluster.e_pt3:>18.12f}"
                    )
            except BaseException:
                # don't solve the remaining clusters before raising
                pool.shutdown(wait=False, cancel_futures=True)
                raise

        self.E_dsrg = self.E_pt2 + sum(c.e_pt3 for c in self.clusters)
        self.E = self.E_dsrg
        logger.log_info1(f"\n  DSRG-MRPT2 energy     : {self.E_pt2:.12f}")
        logger.log_info1(f"  LNO-DSRG-MRPT3 energy : {self.E_dsrg:.12f}")
        self.executed = True
        return self

    @staticmethod
    def _localize_core(pt2):
        """The rotation from semicanonical to intrinsic bond core orbitals."""
        if pt2.ncore == 0:
            return np.eye(0)
        iao = IAO.from_mos(pt2.system, pt2.mos, pt2.mo_space)
        Q = iao.charge_matrices(pt2._C_semican[:, pt2.core])
        U, _, _ = pipek_mezey_rotation(Q, exponent=4, maxiter=200, g_tol=1e-7)
        return U

    def _cluster_spaces(self, pt2):
        """The natural orbitals of every cluster, the active one last."""
        U_loc = self._localize_core(pt2)
        spaces = []
        for k, (D_core, D_virt) in enumerate(zip(*_lno_densities(pt2, U_loc))):
            W_virt, nvirt = _natural_orbitals(D_virt, self.virtual_cutoff)
            # A cluster needs a virtual orbital, even if none is above the cutoff.
            nvirt = max(nvirt, min(1, pt2.nvirt))
            if k == pt2.ncore:
                target = None
                W_core, ncore = _natural_orbitals(D_core, self.core_cutoff)
            else:
                # natural orbitals of the core space orthogonal to the target
                target, u = k, U_loc[:, k]
                Q = np.linalg.qr(np.column_stack((u, np.eye(pt2.ncore))))[0][:, 1:]
                W, ncore = _natural_orbitals(Q.T @ D_core @ Q, self.core_cutoff)
                W_core = np.column_stack((u, Q @ W))
                ncore += 1
            spaces.append(_ClusterSpace(target, W_core, ncore, W_virt, nvirt))
        return spaces

    def _solve_cluster(self, pt2, shared, space):
        """
        The energies of one cluster.

        Clusters run at the same time, so this only reads ``pt2`` and ``shared``.
        """
        # the retained orbitals come first in both spaces
        ms = pt2.mo_space
        contig = pt2.mos.permute(ms.orig_to_contig)
        C = contig.C[0]
        C_semican = pt2._C_semican
        C[:, ms.core] = C_semican[:, pt2.core] @ space.W_core
        C[:, ms.virt] = C_semican[:, pt2.virt] @ space.W_virt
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
        )(_TruncatedReference(pt2.system, mos, mo_space, self.parent_method.ci_solver))
        solver.shared = shared
        if space.target is not None:
            solver.C_target = C_semican[:, pt2.core] @ space.W_core[:, 0]
        solver._startup()
        solver.solve_dsrg()
        return LNOCluster(
            target=space.target,
            ncore=space.ncore,
            nvirt=space.nvirt,
            e_pt2=float(solver.e_dsrg_mrpt2),
            e_pt3=float(
                solver.e_dsrg_mrpt3_1 + solver.e_dsrg_mrpt3_2 + solver.e_dsrg_mrpt3_3
            ),
        )


@dataclass
class _ClusterSpace:
    """
    The orbitals of a cluster in the full-space semicanonical basis.

    The first ncore columns of W_core and nvirt columns of W_virt are retained.
    The target, if any, is the first column of W_core.
    """

    target: int | None
    W_core: NDArray
    ncore: int
    W_virt: NDArray
    nvirt: int

    def cost(self, nact):
        """The scaling of the particle-particle ladder, up to a constant."""
        return (self.ncore + nact) ** 2 * self.nvirt**3


class _SharedData:
    """
    What every cluster would otherwise recompute for the unchanged reference.

    Computing it up front also keeps the CI solver and the AO integral engines
    out of the threads that solve the clusters.
    """

    def __init__(self, pt2):
        system, ms = pt2.system, pt2.mo_space
        self.densities = pt2._reference_densities()
        self.S = system.ints_overlap()
        self.fock_ao = system.fock_builder.build_generalized_fock(
            C_core=pt2._C[:, ms.docc], C_act=pt2._C[:, ms.actv], g1=self.densities[0]
        )
        # the on-the-fly builder transforms integrals through buffers it reuses
        otf = isinstance(system.fock_builder, FockBuilderOTF)
        self.b_lock = Lock() if otf else nullcontext()


def _parallel_setup(nclusters):
    """The number of clusters to run at a time, and a context that limits BLAS."""
    nthreads = cpp_helpers.get_num_threads()
    if threadpool_limits is None:
        if nthreads > 1:
            logger.log_warning(
                "LNO-DSRG-MRPT3 runs one cluster at a time. Install threadpoolctl to "
                "run them in parallel."
            )
        return 1, nullcontext()
    nworkers = min(nthreads, nclusters)
    if nworkers == 1:
        return 1, nullcontext()
    return nworkers, threadpool_limits(nthreads // nworkers, user_api="blas")


class _AmplitudePT2(DSRG_MRPT2):
    """DSRG-MRPT2 that keeps the amplitude blocks it stores."""

    T2 = None

    def _build_tamps(self, F, V):
        T1, T2, S2 = super()._build_tamps(F, V)
        self.T2 = T2
        return T1, T2, S2


class _ClusterMRPT3(DSRG_MRPT3):
    """DSRG-MRPT3 whose energies are those of one target of an LNO calculation."""

    C_target: NDArray | None = None
    shared: _SharedData | None = None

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
        with self.shared.b_lock:
            return super()._b_blocks(pairs)


class _ProjectedDSRGHelper(_DSRGHelper):
    """
    Contraction kernels whose energy is projected onto one core orbital.

    H_T_C0 is linear in the amplitudes, so projecting a core index of theirs
    onto each orbital of a complete set in turn splits the energy exactly.
    The other kernels, which build the operators, are left alone.
    """

    def __init__(self, dsrg_obj, x):
        """x holds the target in the cluster core orbitals, or None to keep the
        amplitudes without core indices."""
        super().__init__(dsrg_obj)
        self.x = x

    def H_T_C0(self, F, V, T1, T2, S2, cumulants, scale=1.0, store_large=True):
        T1, T2, S2 = (
            {blk: self._project(blk, t) for blk, t in T.items()} for T in (T1, T2, S2)
        )
        return super().H_T_C0(
            F, V, T1, T2, S2, cumulants, scale=scale, store_large=store_large
        )

    def _project(self, blk, t):
        # the hole indices come first
        ncore = blk[: len(blk) // 2].count("c")
        if self.x is None:
            return t if ncore == 0 else np.zeros_like(t)
        if ncore == 0:
            return np.zeros_like(t)
        P = np.outer(self.x, self.x)
        first = np.tensordot(P, t, axes=(1, 0))
        if ncore == 1:
            return first
        # both core indices share the pair energy, which keeps the pair
        # symmetry T2[ijab] = T2[jiba] that the kernels assume
        return 0.5 * (first + np.einsum("jk,ikab->ijab", P, t, optimize=True))


def _natural_orbitals(D, cutoff):
    """Natural orbitals by descending occupation, and the number to keep.

    A zero cutoff keeps them all, whatever the sign of the numerical noise.
    """
    occ, W = np.linalg.eigh(D)
    nkeep = len(occ) if cutoff == 0 else int(np.sum(occ >= cutoff))
    return W[:, ::-1], nkeep


def _lno_densities(pt2, U):
    """
    Core and virtual densities of the first-order amplitudes of each target.

    The ccvv, cavv and ccav amplitudes are formed from the three-index integrals
    in slices of one index the target does not carry, so that at most
    max(nc * nv^2, nc^2 * nv) of them are held at a time.

    Parameters
    ----------
    pt2 : _AmplitudePT2
        The DSRG-MRPT2 calculation, after run().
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
    T2 = pt2.T2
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
        L = np.moveaxis(L, axis, 1).reshape(L.shape[0], L.shape[axis], -1)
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
