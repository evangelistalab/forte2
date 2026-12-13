from dataclasses import dataclass
from itertools import product

import numpy as np

from .rel_dsrg_base import RelDSRGBase
from .utils import (
    hermitize_one_body,
    hermitize_and_antisymmetrize_two_body,
    compute_t1_block,
    compute_t2_block,
    renormalize_V_block,
)


class _HermitianBlocks(dict):
    """Two-body integral blocks holding one of each conjugate pair.

    The Hamiltonian is Hermitian, so <pq||rs>* = <rs||pq>: the block whose
    spaces read in reverse holds the same numbers, conjugated, with the two
    index pairs swapped. Storing one of the two and deriving the other on
    access trades resident memory for a copy that lives only as long as the
    contraction it feeds -- and that contraction would have copied the block
    anyway to lay it out for BLAS. Blocks are read a handful of times per run,
    so the derivation is not on any hot path.

    Self-reverse blocks ("avav", "cccc", ...) have no partner and are always
    stored.
    """

    def __missing__(self, blk):
        return dict.__getitem__(self, blk[2:] + blk[:2]).transpose(2, 3, 0, 1).conj()


@dataclass
class RelDSRG_MRPT3(RelDSRGBase):
    """
    Two-component relativistic driven similarity renormalization group
    third-order multireference perturbation theory (2C-DSRG-MRPT3).

    Parameters
    ----------
    flow_param : float, optional, default=0.5
        The flow parameter (in atomic units) that controls the renormalization.
    relax_reference : int | str | bool, optional, default=False
        Relax the CI reference in response to dynamical correlation.
        If an integer is given, it specifies the maximum number of relaxation iterations.
        If a string is given, it must be one of 'once', 'twice', or 'iterate':
            'once' : diagonalize the CI Hamiltonian once after computing the DSRG energy
            'twice': after the first diagonalization, recompute the DSRG energy
            'iterate': keep relaxing until convergence or reaching relax_maxiter.
        If a boolean is given, True is equivalent to relax_maxiter and False means no relaxation.
    relax_maxiter : int, optional, default=10
        The maximum number of reference relaxation iterations.
    relax_tol : float, optional, default=1e-6
        The convergence tolerance for reference relaxation (in Hartree).
    save_hbar : bool, optional, default=False
        Build ``hbar`` even without reference relaxation.
    cumulant_approximation : {"full", "2p-qdsrg"}, optional
        Selects the active-space cumulants retained.

        - ``"full"`` (default) retains all cumulants through three-body order.
        - ``"2p-qdsrg"`` (2'-QDSRG) retains the full one- and two-body cumulants
          and drops the three-body one, so the 3-RDM is never built. The
          three-body cumulant enters only the energy, so the relaxed
          eigenvalues shift uniformly and every splitting is unchanged.

    Attributes
    ----------
    E_dsrg : float
        The DSRG-MRPT3 total energy evaluated with the current reference.
    e_dsrg_mrpt2 : float
        The second-order correlation energy.
    e_dsrg_mrpt3_1, e_dsrg_mrpt3_2, e_dsrg_mrpt3_3 : float
        The three third-order correlation energy terms.
    E_relaxed_ref : float
        The DSRG-MRPT3 total energy after reference relaxation.
    relax_energies : NDArray
        The history of DSRG-MRPT3 total energies during reference relaxation.
        Given as [[Edsrg(fixed_reference), Edsrg(relaxed_reference), Eref], ...].
    relax_eigvals : np.ndarray
        The eigenvalues of the relaxed CI Hamiltonian.
    relax_eigvals_history : NDArray
        The history of eigenvalues of the relaxed CI Hamiltonian during relaxation.
    hbar : DSRGHbar | None
        The energy and active-space effective Hamiltonian, set after reference
        relaxation or with ``save_hbar``.
        The two-body term is halved, as the two-component CI solver expects.

    References
    ----------
    .. [1] F. A. Evangelista, "A driven similarity renormalization group approach to quantum many-body problems",
           J. Chem. Phys. 2014, 141, 054109.
    .. [2] C. Li and F. A. Evangelista, "Multireference driven similarity renormalization group: A second-order perturbative analysis",
           J. Chem. Theory Comput. 2015, 11, 2097-2108.
    .. [3] K. P. Hannon, C. Li, and F. A. Evangelista, "An integral-factorized implementation of the driven similarity renormalization group second-order multireference perturbation theory",
              J. Chem. Phys. 2016, 144, 204111.
    .. [4] C. Li and F. A. Evangelista, "Driven similarity renormalization group for excited states: A state-averaged perturbation theory",
           J. Chem. Phys. 2018, 148, 124106.
    .. [5] C. Li and F. A. Evangelista, "Driven similarity renormalization group: Third-order multireference perturbation theory",
           J. Chem. Phys. 2017, 146, 124132.
    .. [6] Z. Zhao and F. A. Evangelista, "One-step relativistic driven similarity renormalization group multireference perturbation theory",
           J. Chem. Theory Comput. 2026, 22, 7230-7248.
    """

    def get_integrals(self):
        ints, cumulants = super().get_integrals()

        _sl = {"c": self.core, "a": self.actv, "v": self.virt}
        # F and V hold the conjugated integrals, which is the convention of the
        # amplitudes they become
        F_temp = np.conj(self.fock - np.diag(np.diag(self.fock)))  # remove diagonal
        ints["F"] = {
            blk: F_temp[_sl[blk[0]], _sl[blk[1]]].copy()
            for blk in self.dsrg_helper.all_1_labels
        }
        # Build each V block directly from the 3-index B tensors, as in RelDSRG_MRPT2,
        # instead of forming the dense spinor V and slicing it: the dense tensor is
        # nspinor**4 and is unaffordable beyond the smallest systems.
        # <pq||rs> = (pr|qs) - (ps|qr), and (pr|qs) = sum_P B[P,p,r] B[P,q,s], so a block
        # only ever needs the B blocks for the space pairs (p,r), (q,s), (p,s) and (q,r).
        # The coefficients are conjugated, which conjugates every block.
        B_so = self._b_blocks(product("cav", repeat=2), conj=True)

        # built block by block rather than into a zeroed tensor: every block is
        # overwritten below, so pre-allocating the whole set only doubles the
        # largest block and wastes a pass over all of it
        ints["V"] = _HermitianBlocks()
        for blk in self.dsrg_helper.all_2_labels:
            # a block and its reverse are conjugate transposes of one another,
            # so building either one covers both
            if blk[2:] + blk[:2] in ints["V"]:
                continue
            p, q, r, s = blk
            V_blk = np.einsum("Ppr,Pqs->pqrs", B_so[p + r], B_so[q + s], optimize=True)
            # The exchange term (ps|qr) is a transpose of the direct term whenever the
            # swapped pair shares a space, which holds for 40 of the 76 blocks: with
            # D[abcd] = sum_P B[P,a,c] B[P,b,d], the exchange is D[pqsr] if r and s share
            # a space, and D[qprs] if p and q do (the two B factors commute). Only the
            # remaining blocks need a second contraction.
            if r == s:
                V_blk -= V_blk.swapaxes(2, 3)
            elif p == q:
                V_blk -= V_blk.swapaxes(0, 1)
            else:
                V_blk -= np.einsum(
                    "Pps,Pqr->pqrs", B_so[p + s], B_so[q + r], optimize=True
                )
            ints["V"][blk] = V_blk

        # the diagonal of the Fock matrix, for the T1 denominators
        ints["eps"]["h"] = self.eps[self.hole].copy()
        ints["eps"]["p"] = self.eps[self.part].copy()
        ints["F0"] = {
            "cc": np.diag(ints["eps"]["c"]),
            "aa": np.diag(ints["eps"]["a"]),
            "vv": np.diag(ints["eps"]["v"]),
        }
        ints["denom_act"] = self.eps[self.actv][:, None] - self.eps[self.actv][None, :]
        ints["d1_exp"] = np.exp(
            -self.flow_param
            * (ints["eps"]["h"][:, None] - ints["eps"]["p"][None, :]) ** 2
        )

        # what the streamed kernels contract the many-virtual blocks from
        B = self._b_blocks(["vv", "av", "cv"])
        ints["B"] = {blk: B[blk] for blk in ("vv", "av", "cv", "vc", "va")}

        return ints, cumulants

    def solve_dsrg(self, form_hbar=False):
        if form_hbar:
            self.hbar1 = np.zeros((self.nact,) * 2, dtype=complex)
            self.hbar2 = np.zeros((self.nact,) * 4, dtype=complex)
        self.e_dsrg_mrpt3_1 = self._compute_energy_pt3_1(form_hbar)
        self.e_dsrg_mrpt2 = self._compute_energy_pt2(form_hbar)
        self.e_dsrg_mrpt3_2 = self._compute_energy_pt3_2(form_hbar)
        self.e_dsrg_mrpt3_3 = self._compute_energy_pt3_3(form_hbar)
        # last read of the amplitudes and of the stages' intermediates
        self.T1_1 = self.T2_1 = self.T1_2 = self.T2_2 = None
        self.F_1_tilde = self.V_1_tilde = None
        self.Htilde1A1_1b = self.Htilde1A1_2b = None
        return (
            self.ints["E"]
            + self.e_dsrg_mrpt3_1
            + self.e_dsrg_mrpt2
            + self.e_dsrg_mrpt3_2
            + self.e_dsrg_mrpt3_3
        )

    def _v_aaaa(self):
        # ints["V"] holds the conjugated integrals
        return self.ints["V"]["aaaa"].conj()

    def _build_tamps(self, h1, h2, conj, factor=1.0):
        t2 = self.dsrg_helper.make_tensor(self.dsrg_helper.hp_2_labels)
        for block in t2.keys():
            if conj:
                t2[block] = factor * h2[block].conj()
            else:
                t2[block] = factor * h2[block].copy()
            compute_t2_block(
                t2[block],
                self.ints["eps"][block[0]],
                self.ints["eps"][block[1]],
                self.ints["eps"][block[2]],
                self.ints["eps"][block[3]],
                self.flow_param,
            )
        _hsl = {"c": self.hc, "a": self.ha}
        _psl = {"a": self.pa, "v": self.pv}
        t1_temp = np.zeros((self.nhole, self.npart), dtype=complex)
        for block in self.dsrg_helper.hp_1_labels:
            t1_temp[_hsl[block[0]], _psl[block[1]]] = h1[block].copy()
        if conj:
            t1_temp = np.conj(t1_temp, out=t1_temp)
        t1_temp *= factor
        t2_hapa = np.zeros(
            (self.nhole, self.nact, self.npart, self.nact), dtype=complex
        )
        t2_hapa[self.hc, :, self.pa, :] = t2["caaa"].copy()
        t2_hapa[self.hc, :, self.pv, :] = -t2["caav"].swapaxes(2, 3).copy()
        t2_hapa[self.ha, :, self.pv, :] = -t2["aaav"].swapaxes(2, 3).copy()
        t1_temp += np.einsum(
            "xu,iuax,xu->ia",
            self.ints["denom_act"],
            t2_hapa,
            self.cumulants["gamma1"],
        )
        compute_t1_block(
            t1_temp,
            self.ints["eps"]["h"],
            self.ints["eps"]["p"],
            self.flow_param,
        )
        t1_temp[self.ha, self.pa] = 0.0

        t1 = self.dsrg_helper.make_tensor(self.dsrg_helper.hp_1_labels)
        for block in t1.keys():
            t1[block] = t1_temp[_hsl[block[0]], _psl[block[1]]].copy()

        return t1, t2

    def _compute_energy_pt3_1(self, form_hbar):
        self.T1_1, self.T2_1 = self._build_tamps(
            self.ints["F"], self.ints["V"], conj=False
        )

        self.H0A1_1b = self.dsrg_helper.make_tensor(self.dsrg_helper.od_1_labels)
        self.H0A1_2b = self.dsrg_helper.make_tensor(self.dsrg_helper.od_2_labels)
        self.dsrg_helper.H1_T2_C2_non_od(
            self.H0A1_2b, self.ints["F0"], self.T2_1, self.cumulants
        )
        self.dsrg_helper.H1_T1_C1_non_od(
            self.H0A1_1b, self.ints["F0"], self.T1_1, self.cumulants
        )
        self.dsrg_helper.H1_T2_C1_non_od(
            self.H0A1_1b, self.ints["F0"], self.T2_1, self.cumulants
        )
        hermitize_and_antisymmetrize_two_body(self.H0A1_2b)
        hermitize_one_body(self.H0A1_1b)

        H0A1A1_1b = self.dsrg_helper.make_tensor(self.dsrg_helper.od_1_labels)
        H0A1A1_2b = self.dsrg_helper.make_tensor(self.dsrg_helper.od_2_labels)

        self.dsrg_helper.H1_T1_C1(H0A1A1_1b, self.H0A1_1b, self.T1_1, self.cumulants)
        self.dsrg_helper.H1_T2_C1(H0A1A1_1b, self.H0A1_1b, self.T2_1, self.cumulants)
        self.dsrg_helper.H2_T1_C1(H0A1A1_1b, self.H0A1_2b, self.T1_1, self.cumulants)
        self.dsrg_helper.H2_T2_C1(H0A1A1_1b, self.H0A1_2b, self.T2_1, self.cumulants)
        self.dsrg_helper.H1_T2_C2(H0A1A1_2b, self.H0A1_1b, self.T2_1, self.cumulants)
        self.dsrg_helper.H2_T1_C2(H0A1A1_2b, self.H0A1_2b, self.T1_1, self.cumulants)
        self.dsrg_helper.H2_T2_C2(H0A1A1_2b, self.H0A1_2b, self.T2_1, self.cumulants)
        hermitize_and_antisymmetrize_two_body(H0A1A1_2b)
        hermitize_one_body(H0A1A1_1b)

        E = self.dsrg_helper.H_T_C0(
            H0A1A1_1b, H0A1A1_2b, self.T1_1, self.T2_1, self.cumulants, scale=-1.0 / 6
        )
        if form_hbar:
            self.dsrg_helper.H_T_C1_aa(
                self.hbar1,
                H0A1A1_1b,
                H0A1A1_2b,
                self.T1_1,
                self.T2_1,
                self.cumulants,
                scale=-1.0 / 12,
            )
            self.dsrg_helper.H_T_C2_aaaa(
                self.hbar2,
                H0A1A1_1b,
                H0A1A1_2b,
                self.T1_1,
                self.T2_1,
                self.cumulants,
                scale=-1.0 / 12,
            )
        return E

    def _compute_energy_pt2(self, form_hbar):
        F_1_tilde_tmp = np.zeros((self.nhole, self.npart), dtype=complex)
        _hsl = {"c": self.hc, "a": self.ha}
        _psl = {"a": self.pa, "v": self.pv}
        for blk in self.dsrg_helper.hp_1_labels:
            F_1_tilde_tmp[_hsl[blk[0]], _psl[blk[1]]] = self.ints["F"][blk].copy()

        F_1_tilde_tmp += F_1_tilde_tmp * self.ints["d1_exp"]
        t2_hapa = np.zeros(
            (self.nhole, self.nact, self.npart, self.nact), dtype=complex
        )
        t2_hapa[self.hc, :, self.pa, :] = self.T2_1["caaa"].copy()
        t2_hapa[self.hc, :, self.pv, :] = -self.T2_1["caav"].swapaxes(2, 3).copy()
        t2_hapa[self.ha, :, self.pv, :] = -self.T2_1["aaav"].swapaxes(2, 3).copy()
        F_1_tilde_tmp += np.multiply(
            self.ints["d1_exp"],
            np.einsum(
                "xu,iuax,xu->ia",
                self.ints["denom_act"],
                t2_hapa,
                self.cumulants["gamma1"],
            ),
        )
        np.conj(F_1_tilde_tmp, out=F_1_tilde_tmp)
        self.F_1_tilde = self.dsrg_helper.make_tensor(self.dsrg_helper.hp_1_labels)
        for blk in self.F_1_tilde.keys():
            self.F_1_tilde[blk] = F_1_tilde_tmp[_hsl[blk[0]], _psl[blk[1]]].copy()

        self.V_1_tilde = self.dsrg_helper.make_tensor(self.dsrg_helper.hp_2_labels)
        for blk in self.V_1_tilde.keys():
            self.V_1_tilde[blk] = self.ints["V"][blk].conj()
            renormalize_V_block(
                self.V_1_tilde[blk],
                self.ints["eps"][blk[0]],
                self.ints["eps"][blk[1]],
                self.ints["eps"][blk[2]],
                self.ints["eps"][blk[3]],
                self.flow_param,
            )

        E = self.dsrg_helper.H_T_C0(
            self.F_1_tilde,
            self.V_1_tilde,
            self.T1_1,
            self.T2_1,
            self.cumulants,
        )
        if form_hbar:
            self.dsrg_helper.H_T_C1_aa(
                self.hbar1,
                self.F_1_tilde,
                self.V_1_tilde,
                self.T1_1,
                self.T2_1,
                self.cumulants,
                scale=0.5,
            )
            self.dsrg_helper.H_T_C2_aaaa(
                self.hbar2,
                self.F_1_tilde,
                self.V_1_tilde,
                self.T1_1,
                self.T2_1,
                self.cumulants,
                scale=0.5,
            )
        return E

    def _compute_energy_pt3_2(self, form_hbar):
        self.Htilde1A1_1b = self.dsrg_helper.make_tensor(self.dsrg_helper.od_1_labels)
        self.Htilde1A1_2b = self.dsrg_helper.make_tensor(self.dsrg_helper.od_2_labels)

        for blk in self.H0A1_1b.keys():
            self.H0A1_1b[blk] += 2 * self.ints["F"][blk].conj()
        for blk in self.H0A1_2b.keys():
            self.H0A1_2b[blk] += 2 * self.ints["V"][blk].conj()

        self.dsrg_helper.H1_T1_C1(
            self.Htilde1A1_1b, self.H0A1_1b, self.T1_1, self.cumulants
        )
        self.dsrg_helper.H1_T2_C1(
            self.Htilde1A1_1b, self.H0A1_1b, self.T2_1, self.cumulants
        )
        self.dsrg_helper.H2_T1_C1(
            self.Htilde1A1_1b, self.H0A1_2b, self.T1_1, self.cumulants
        )
        self.dsrg_helper.H2_T2_C1(
            self.Htilde1A1_1b, self.H0A1_2b, self.T2_1, self.cumulants
        )
        self.dsrg_helper.H1_T2_C2(
            self.Htilde1A1_2b, self.H0A1_1b, self.T2_1, self.cumulants
        )
        self.dsrg_helper.H2_T1_C2(
            self.Htilde1A1_2b, self.H0A1_2b, self.T1_1, self.cumulants
        )
        self.dsrg_helper.H2_T2_C2(
            self.Htilde1A1_2b, self.H0A1_2b, self.T2_1, self.cumulants
        )

        _temp_1b = {
            blk: 2 * self.ints["F"][blk].conj()
            for blk in self.dsrg_helper.non_od_1_labels
        }
        # The conjugate of a two-body block is already stored: the Hamiltonian
        # is Hermitian, so <pq||rs>* = <rs||pq> and conj(V[pqrs]) is V[rspq]
        # with its index pairs swapped -- a view, not a copy. The factor of two
        # rides along in the kernels' `scale`, so the doubled conjugate of the
        # whole non-off-diagonal set costs nothing.
        _temp_2b = {
            blk: self.ints["V"][blk[2:] + blk[:2]].transpose(2, 3, 0, 1)
            for blk in self.dsrg_helper.non_od_2_labels
        }

        self.dsrg_helper.H1_T1_C1_non_od(
            self.Htilde1A1_1b, _temp_1b, self.T1_1, self.cumulants
        )
        self.dsrg_helper.H1_T2_C1_non_od(
            self.Htilde1A1_1b, _temp_1b, self.T2_1, self.cumulants
        )
        self.dsrg_helper.H2_T1_C1_non_od(
            self.Htilde1A1_1b, _temp_2b, self.T1_1, self.cumulants, scale=2.0
        )
        self.dsrg_helper.H2_T2_C1_non_od(
            self.Htilde1A1_1b, _temp_2b, self.T2_1, self.cumulants, scale=2.0
        )
        self.dsrg_helper.H1_T2_C2_non_od(
            self.Htilde1A1_2b, _temp_1b, self.T2_1, self.cumulants
        )
        self.dsrg_helper.H2_T1_C2_non_od(
            self.Htilde1A1_2b, _temp_2b, self.T1_1, self.cumulants, scale=2.0
        )
        self.dsrg_helper.H2_T2_C2_non_od(
            self.Htilde1A1_2b, _temp_2b, self.T2_1, self.cumulants, scale=2.0
        )
        # last read of the doubled one-body integrals
        del _temp_1b, _temp_2b

        self.dsrg_helper.H2_T2_C1_non_od_large(
            self.Htilde1A1_1b, self.ints["B"], self.T2_1, self.cumulants, scale=2.0
        )
        self.dsrg_helper.H2_T1_C2_non_od_large(
            self.Htilde1A1_2b, self.ints["B"], self.T1_1, self.cumulants, scale=2.0
        )
        self.dsrg_helper.H2_T2_C2_non_od_large(
            self.Htilde1A1_2b, self.ints["B"], self.T2_1, self.cumulants, scale=2.0
        )
        hermitize_and_antisymmetrize_two_body(self.Htilde1A1_2b)
        hermitize_one_body(self.Htilde1A1_1b)
        self.T1_2, self.T2_2 = self._build_tamps(
            self.Htilde1A1_1b, self.Htilde1A1_2b, conj=True, factor=0.5
        )
        E = self.dsrg_helper.H_T_C0(
            self.H0A1_1b, self.H0A1_2b, self.T1_2, self.T2_2, self.cumulants
        )
        if form_hbar:
            self.dsrg_helper.H_T_C1_aa(
                self.hbar1,
                self.H0A1_1b,
                self.H0A1_2b,
                self.T1_2,
                self.T2_2,
                self.cumulants,
                scale=0.5,
            )
            self.dsrg_helper.H_T_C2_aaaa(
                self.hbar2,
                self.H0A1_1b,
                self.H0A1_2b,
                self.T1_2,
                self.T2_2,
                self.cumulants,
                scale=0.5,
            )
        # last read of the first-order commutator: the third stage works from
        # Htilde1A1 and the first-order amplitudes
        self.H0A1_1b = self.H0A1_2b = None
        return E

    def _compute_energy_pt3_3(self, form_hbar):
        H0A2_1b = self.dsrg_helper.make_tensor(self.dsrg_helper.od_1_labels)
        H0A2_2b = self.dsrg_helper.make_tensor(self.dsrg_helper.od_2_labels)
        self.dsrg_helper.H1_T2_C2_non_od(
            H0A2_2b, self.ints["F0"], self.T2_2, self.cumulants
        )
        self.dsrg_helper.H1_T1_C1_non_od(
            H0A2_1b, self.ints["F0"], self.T1_2, self.cumulants
        )
        self.dsrg_helper.H1_T2_C1_non_od(
            H0A2_1b, self.ints["F0"], self.T2_2, self.cumulants
        )
        hermitize_and_antisymmetrize_two_body(H0A2_2b)
        hermitize_one_body(H0A2_1b)

        for blk, T in self.Htilde1A1_1b.items():
            T *= 0.5
            T += H0A2_1b[blk]
        for blk, T in self.Htilde1A1_2b.items():
            T *= 0.5
            T += H0A2_2b[blk]

        E = self.dsrg_helper.H_T_C0(
            self.Htilde1A1_1b,
            self.Htilde1A1_2b,
            self.T1_1,
            self.T2_1,
            self.cumulants,
        )
        if form_hbar:
            self.dsrg_helper.H_T_C1_aa(
                self.hbar1,
                self.Htilde1A1_1b,
                self.Htilde1A1_2b,
                self.T1_1,
                self.T2_1,
                self.cumulants,
                scale=0.5,
            )
            self.dsrg_helper.H_T_C2_aaaa(
                self.hbar2,
                self.Htilde1A1_1b,
                self.Htilde1A1_2b,
                self.T1_1,
                self.T2_1,
                self.cumulants,
                scale=0.5,
            )
        return E
