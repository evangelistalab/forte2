"""DSRG-MRPT3 of a single cluster of an LNO calculation."""

from contextlib import nullcontext
from dataclasses import dataclass
from threading import Lock

import numpy as np
from numpy.typing import NDArray

from forte2.helpers.matrix_functions import invsqrt_matrix
from forte2.jkbuilder import FockBuilderOTF

from .dsrg_common import _DSRGHelper
from .dsrg_mrpt3 import DSRG_MRPT3
from .lno_orbitals import _natural_orbitals
from .utils import compute_t2_block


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


@dataclass
class _ClusterMRPT3(DSRG_MRPT3):
    """
    DSRG-MRPT3 for one target of an LNO calculation.

    Parameters
    ----------
    shared : _SharedData
        What the clusters have in common.
    C_target : NDArray | None
        The target, or None for the amplitudes without core indices.
    auxiliary_cutoff, fitting_cutoff, ladder_cutoff : float
        As for `LNO_DSRG_MRPT3`.

    Attributes
    ----------
    naux : int
        The number of natural auxiliary functions.
    """

    shared: _SharedData | None = None
    C_target: NDArray | None = None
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

        start = dict(c=0, a=self.ncore, v=self.ncore + self.nact)
        sl = {x: slice(start[x], start[x] + C[x].shape[1]) for x in C}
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
    W = _natural_orbitals(B_flat @ B_flat.T, cutoff, minimum=1)
    return (W.T @ B_flat).reshape(-1, *B.shape[1:])
