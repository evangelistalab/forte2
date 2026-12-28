"""The localized core orbitals and the cluster orbitals of LNO calculations."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse.csgraph import connected_components

from forte2.orbitals.orbital_charges import IAO
from forte2.orbitals.pipek_mezey import pipek_mezey_rotation

from .utils import compute_t2_block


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
        """The number of hole pairs times nvirt^3, which orders clusters by their time."""
        if self.target is None:
            pairs = nact**2
        else:
            pairs = self.ncore * (self.ncore + 2 * nact)
        return pairs * self.nvirt**3


@dataclass
class _TargetDensities:
    r"""
    Densities of the first-order amplitudes of one localized core orbital, the target.

    With the target :math:`i` they are :math:`D_{jk} = 2 \sum_{ab} T_{ij}^{ab}
    T_{ik}^{ab}` and :math:`D_{ab} = 2 \sum_{jc} (T_{ij}^{ac} T_{ij}^{bc} + T_{ij}^{ca}
    T_{ij}^{cb})`, from the ccvv, cavv, and ccav amplitudes. `_cluster_spaces` adds the
    other blocks, which DSRG-MRPT2 stores.

    Attributes
    ----------
    partners : NDArray
        The indices of the localized core orbitals of `D_core`, the target first.
    C_virt : NDArray
        The virtual orbitals of `D_virt`.
    D_core, D_virt : NDArray
        The densities of the target.
    D_active_row : NDArray
        :math:`2 \sum_{uab} T_{iu}^{ab} T_{ju}^{ab}` for each partner :math:`j`, the row
        of the target in the core density of the active cluster.
    """

    partners: NDArray
    C_virt: NDArray
    D_core: NDArray
    D_virt: NDArray
    D_active_row: NDArray


def _localize_core(system, mos, mo_space, C, eps):
    """
    Intrinsic bond orbitals of the core.

    Parameters
    ----------
    system : System
        The system.
    mos : MOs
        The orbitals that span the intrinsic atomic orbitals.
    mo_space : MOSpace
        The orbital spaces of `mos`.
    C : NDArray
        The semicanonical core orbitals.
    eps : NDArray
        Their energies.

    Returns
    -------
    NDArray
        The rotation from the semicanonical to the localized orbitals.
    """
    if C.shape[1] == 0:
        return np.eye(0)
    Q = IAO.from_mos(system, mos, mo_space).charge_matrices(C)
    U, Q, _ = pipek_mezey_rotation(Q, exponent=4, maxiter=200, g_tol=1e-7)
    return U @ _separate_equivalent(Q, U.T @ (eps[:, None] * U))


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


def _natural_orbitals(D, cutoff, minimum=0):
    """
    The eigenvectors of D with an eigenvalue of at least `cutoff`, in descending order.

    There are at least `minimum`, if D is large enough. A zero cutoff keeps all of them,
    whatever the sign of the numerical noise.
    """
    occ, W = np.linalg.eigh(D)
    nkeep = len(occ) if cutoff == 0 else max(minimum, int(np.sum(occ >= cutoff)))
    return W[:, ::-1][:, :nkeep]


def _full_space_densities(pt2, U):
    """
    The densities of every target, with the orbitals of the whole molecule.

    The amplitudes are formed from the three-index integrals in slices of one index the
    target does not carry, so that at most max(nc * nv^2, nc^2 * nv) of them are held at
    a time.

    Parameters
    ----------
    pt2 : DSRG_MRPT2
        The DSRG-MRPT2 calculation, with its integrals.
    U : NDArray
        The localized core orbitals in the semicanonical ones, shape (nc, nc).

    Returns
    -------
    list[_TargetDensities]
        The densities. The virtual orbitals are the semicanonical ones.
    """
    nc, na, nv = pt2.ncore, pt2.nact, pt2.nvirt
    B_cv, B_ca, B_va = (pt2.ints["B"][blk] for blk in ("cv", "ca", "va"))
    e_c, e_a, e_v = (pt2.ints["eps"][x] for x in "cav")
    D_core, D_virt = np.zeros((nc, nc, nc)), np.zeros((nc, nv, nv))
    D_active = np.zeros((nc, nc))

    def amplitudes(V, *eps):
        # the kernel writes in place and needs a contiguous four-index block
        V = np.ascontiguousarray(V)[..., None]
        compute_t2_block(V, *eps, pt2.flow_param)
        return V[..., 0]

    def localize(T):
        """T[m, ...] -> T[i, ...], with i a localized orbital"""
        return np.tensordot(U, T, axes=(0, 0))

    def add_outer(D, L):
        """D[i,p,q] += 2 sum_r L[i,p,r] L[i,q,r]"""
        D += 2.0 * L @ L.transpose(0, 2, 1)

    # The slice index has to come last for `amplitudes`, so its denominator is
    # passed with the opposite sign when it is a hole.
    if nv > 0:
        for n in range(nc):
            # T[m,e,f] = T2[mnef]
            V = np.tensordot(B_cv, B_cv[n], axes=(2, 1))
            T = localize(amplitudes(V, e_c, -e_v, e_v, -e_c[n : n + 1]))
            add_outer(D_virt, T)
            add_outer(D_virt, T.transpose(0, 2, 1))
        for f in range(nv):
            # T[m,n,e] = T2[mnef]
            V = np.tensordot(B_cv, B_cv[:, f], axes=(2, 1)).transpose(0, 2, 1)
            add_outer(D_core, localize(amplitudes(V, e_c, e_c, e_v, e_v[f : f + 1])))
        for u in range(na):
            # T[m,e,f] = T2[muef]
            V = np.tensordot(B_cv, B_va[:, u], axes=(2, 1))
            T = localize(amplitudes(V, e_c, -e_v, e_v, -e_a[u : u + 1]))
            add_outer(D_virt, T)
            add_outer(D_virt, T.transpose(0, 2, 1))
            T = T.reshape(nc, nv**2)
            D_active += 2.0 * T @ T.T
        for u in range(na):
            # T[m,n,e] = T2[mnue]
            V = np.tensordot(B_ca[:, u], B_cv, axes=(1, 2))
            T = amplitudes(V, e_c, e_c, e_v, e_a[u : u + 1])
            for X in (localize(T), localize(T.transpose(1, 0, 2))):
                add_outer(D_core, X)
                add_outer(D_virt, X.transpose(0, 2, 1))

    densities = []
    C_virt = pt2._C_semican[:, pt2.virt]
    for i in range(nc):
        partners = np.r_[i, np.delete(np.arange(nc), i)]
        X = U[:, partners]
        densities.append(
            _TargetDensities(
                partners, C_virt, X.T @ D_core[i] @ X, D_virt[i], D_active[i, partners]
            )
        )
    return densities


def _localized_amplitudes(T2, U):
    """The blocks of amplitudes with their core indices rotated by U."""
    localized = dict()
    for blk, T in T2.items():
        for axis, x in enumerate(blk):
            if x == "c":
                T = np.moveaxis(np.tensordot(U, T, axes=(0, axis)), 0, axis)
        localized[blk] = T
    return localized


def _virtual_factors(T2):
    """
    L[i,a,x] with sum_x L[i,a,x] L[i,b,x] the virtual density of the amplitudes that have
    the target i and one virtual index, up to the factor of two of `_TargetDensities`.
    """
    caav, cava = T2["caav"], T2["cava"]
    nc, na, _, nv = caav.shape
    return np.concatenate(
        (
            caav.transpose(0, 3, 1, 2).reshape(nc, nv, na**2),
            cava.transpose(0, 2, 1, 3).reshape(nc, nv, na**2),
        ),
        axis=2,
    )


def _cluster_spaces(densities, T2, C_loc, C_virt, S, core_cutoff, virtual_cutoff):
    """
    The natural orbitals of every cluster, with the active cluster last.

    Parameters
    ----------
    densities : list[_TargetDensities]
        The densities of each target.
    T2 : dict[str, NDArray]
        The first-order amplitudes of the blocks that DSRG-MRPT2 stores, with localized
        core orbitals.
    C_loc, C_virt : NDArray
        The localized core orbitals and the semicanonical virtual ones.
    S : NDArray
        The overlap matrix of the basis functions.
    core_cutoff, virtual_cutoff : float
        The smallest occupation numbers to keep.

    Returns
    -------
    list[_ClusterSpace]
        The orbitals of the clusters. Each has a virtual orbital, if there is any.
    """
    nc, na, nv = C_loc.shape[1], T2["aavv"].shape[0], C_virt.shape[1]
    D_active = np.zeros((nc, nc))
    spaces = []
    for i, (target, L) in enumerate(zip(densities, _virtual_factors(T2))):
        partners = target.partners
        D_active[i, partners] = target.D_active_row

        # The target stays as it is, and its partners become natural orbitals.
        T = T2["ccaa"][i, partners[1:]].reshape(len(partners) - 1, na**2)
        W = _natural_orbitals(target.D_core[1:, 1:] + 2.0 * T @ T.T, core_cutoff)
        C_core = np.column_stack((C_loc[:, i], C_loc[:, partners[1:]] @ W))

        L = (target.C_virt.T @ S @ C_virt) @ L
        W = _natural_orbitals(target.D_virt + 2.0 * L @ L.T, virtual_cutoff, minimum=1)
        spaces.append(_ClusterSpace(i, C_core, target.C_virt @ W))

    # The cluster of the amplitudes without core indices. The rows of its core density
    # come from different domains, so they are symmetric only up to the cutoffs.
    D_active = 0.5 * (D_active + D_active.T)
    for blk in ("caaa", "caav", "cava"):
        T = T2[blk].reshape(nc, na**2 * (na if blk == "caaa" else nv))
        D_active += 2.0 * T @ T.T
    D_virt = np.zeros((nv, nv))
    for blk, axis in (("aavv", 2), ("aavv", 3), ("aaav", 3)):
        T = np.moveaxis(T2[blk], axis, 0)
        T = T.reshape(nv, np.prod(T.shape[1:], dtype=int))
        D_virt += 2.0 * T @ T.T
    spaces.append(
        _ClusterSpace(
            None,
            C_loc @ _natural_orbitals(D_active, core_cutoff),
            C_virt @ _natural_orbitals(D_virt, virtual_cutoff, minimum=1),
        )
    )
    return spaces
