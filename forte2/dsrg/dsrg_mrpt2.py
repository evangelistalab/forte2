from dataclasses import dataclass, field

import numpy as np

from .sa_dsrg_base import SADSRGBase
from .utils import compute_t2_block, renormalize_3index


@dataclass
class DSRG_MRPT2(SADSRGBase):
    """
    Spin-adapted driven similarity renormalization group
    second-order multireference perturbation theory (DSRG-MRPT2).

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

    cumulant_approximation : {"full", "1-qdsrg", "2-qdsrg", "2p-qdsrg"}, optional
        Selects the active-space cumulants retained before semicanonicalization.

        - ``"full"`` (default) retains all cumulants through three-body order.
        - ``"1-qdsrg"`` (1-QDSRG) retains only the diagonal one-body density.
        - ``"2-qdsrg"`` (2-QDSRG) retains the full one-body density and pair-diagonal
          spin-orbital two-body cumulant elements with their exchange partners.
        - ``"2p-qdsrg"`` (2'-QDSRG) retains the full one- and two-body cumulants
          (equivalent to λ₂-DSRG-MRPT2 [6]_).

    Attributes
    ----------
    E_dsrg : float
        The DSRG-MRPT2 total energy evaluated with the current reference.
    E_relaxed_ref : float
        The DSRG-MRPT2 total energy after reference relaxation.
    relax_energies : NDArray
        The history of DSRG-MRPT2 total energies during reference relaxation.
        Given as [[Edsrg(fixed_reference), Edsrg(relaxed_reference), Eref], ...].
    relax_eigvals : np.ndarray
        The eigenvalues of the relaxed CI Hamiltonian.
    relax_eigvals_history : NDArray
        The history of eigenvalues of the relaxed CI Hamiltonian during relaxation.
    hbar : DSRGHbar | None
        The energy and active-space effective Hamiltonian, set after reference
        relaxation or with ``save_hbar``.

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
    .. [5] R. Huang, C. Li, and F. A. Evangelista, "Leveraging small-scale quantum computers with unitarily downfolded Hamiltonians",
           PRX Quantum 2023, 4, 020313.
    .. [6] S. Li, J. P. Misiewicz, and F. A. Evangelista, "Intruder-free cumulant-truncated driven similarity renormalization group second-order multireference perturbation theory",
           J. Chem. Phys. 2023, 159, 114106.
    """

    # Keep the amplitudes of the last solve for compute_unrelaxed_gamma_vv
    _keep_amplitudes: bool = field(init=False, default=False)

    def get_integrals(self):
        ints, cumulants = super().get_integrals()
        B = self._b_blocks(["ca", "cv", "aa", "av"])
        ints["V"] = self._v_blocks(B, self.dsrg_helper.hp_2_small_labels + ["aaaa"])
        # The streamed blocks are contracted from these one first index at a
        # time, so each is stored as [p, q, Q].
        ints["B"] = {
            "ca": B["ca"].transpose(1, 2, 0).copy(),
            "cv": B["cv"].transpose(1, 2, 0).copy(),
            "va": B["av"].transpose(2, 1, 0).copy(),
        }
        return ints, cumulants

    def solve_dsrg(self, form_hbar=False):
        h = self.dsrg_helper
        F = self.ints["F"]
        V = {blk: self.ints["V"][blk] for blk in h.hp_2_small_labels}
        T1, T2, S2 = self._build_tamps(F, V)
        if self._keep_amplitudes:
            self.T1, self.T2, self.S2 = T1, T2, S2
        # F and V become H1st + Hbar1st in place; V["aaaa"] stays bare
        self._renormalize(F, V, S2, add=True)

        E = h.H_T_C0(F, V, T1, T2, S2, self.cumulants, store_large=False)
        if form_hbar:
            self.hbar1 = np.zeros((self.nact,) * 2)
            self.hbar2 = np.zeros((self.nact,) * 4)
            self._accumulate_hbar(F, V, T1, T2, S2, 0.5, store_large=False)
        E += self._compute_pt2_energy_ccvv()
        E += self._compute_pt2_energy_cavv(form_hbar)
        E += self._compute_pt2_energy_ccav(form_hbar)
        return self.ints["E"] + E

    def _compute_pt2_energy_ccvv(self):
        # E += einsum("mnef,mnef->", V["ccvv"], S2["ccvv"]), one m at a time
        E = 0.0
        cvB = self.ints["B"]["cv"]
        eps = self.ints["eps"]
        V_m = np.empty((self.ncore, self.nvirt, self.nvirt))
        S_m = np.empty((self.ncore, self.nvirt, self.nvirt))

        for m in range(self.ncore):
            # V_m[n,f,e] = V[m,n,e,f]
            np.einsum("eB,nfB->nfe", cvB[m], cvB, optimize=True, out=V_m)
            np.multiply(V_m, 2.0, out=S_m)
            S_m -= V_m.swapaxes(1, 2)

            renormalize_3index(
                V_m, S_m, eps["c"][m], eps["c"], eps["v"], eps["v"], self.flow_param
            )

            E += np.einsum("nfe,nfe->", V_m, S_m, optimize=True)
        return E

    def _compute_pt2_energy_cavv(self, form_hbar=False):
        # E += einsum("muef,mvef,uv->", V["cavv"], S2["cavv"], gamma1), one m at
        # a time. V and S2 carry the denominators of their own active index.
        E = 0.0
        vaB = self.ints["B"]["va"]
        cvB = self.ints["B"]["cv"]
        eps = self.ints["eps"]
        # so that the denominator of V_m[e,f,u] is e_m - e_e - e_f + e_u
        e_efu = (-eps["v"], eps["v"], -eps["a"])
        V_m = np.empty((self.nvirt, self.nvirt, self.nact))
        S_m = np.empty((self.nvirt, self.nvirt, self.nact))

        for m in range(self.ncore):
            # V_m[e,f,u] = V[m,u,e,f]
            np.einsum("eB,fuB->efu", cvB[m], vaB, optimize=True, out=V_m)
            np.multiply(V_m, 2.0, out=S_m)
            S_m -= V_m.swapaxes(0, 1)

            renormalize_3index(V_m, S_m, eps["c"][m], *e_efu, self.flow_param)

            E += np.einsum(
                "efu,efv,uv->", V_m, S_m, self.cumulants["gamma1"], optimize=True
            )
            if form_hbar:
                self.hbar1 += 0.5 * np.einsum("efu,efv->vu", V_m, S_m, optimize=True)

        return E

    def _compute_pt2_energy_ccav(self, form_hbar=False):
        # E += einsum("mnve,mnue,uv->", V["ccav"], S2["ccav"], eta1), one m at a
        # time. V and S2 carry the denominators of their own active index.
        E = 0.0
        cvB = self.ints["B"]["cv"]
        caB = self.ints["B"]["ca"]
        eps = self.ints["eps"]
        V_m = np.empty((self.ncore, self.nact, self.nvirt))
        S_m = np.empty((self.ncore, self.nact, self.nvirt))

        for m in range(self.ncore):
            # V_m[n,u,e] = V[m,n,u,e] and S_m[n,u,e] = V[n,m,u,e]
            np.einsum("uB,neB->nue", caB[m], cvB, optimize=True, out=V_m)
            np.einsum("eB,nuB->nue", cvB[m], caB, optimize=True, out=S_m)
            S_m *= -1.0
            S_m += V_m
            S_m += V_m

            renormalize_3index(
                V_m, S_m, eps["c"][m], eps["c"], eps["a"], eps["v"], self.flow_param
            )

            E += np.einsum(
                "nve,nue,uv->", V_m, S_m, self.cumulants["eta1"], optimize=True
            )
            if form_hbar:
                self.hbar1 -= 0.5 * np.einsum("nue,nve->uv", V_m, S_m, optimize=True)

        return E

    def compute_unrelaxed_gamma_vv(self):
        """The virtual-virtual block of the unrelaxed spin-summed 1-RDM.

        Returns
        -------
        NDArray
            The (nvirt, nvirt) block, in the semicanonical virtual basis.

        References
        ----------
        .. [1] C. Li, S. Mao, R. Huang, and F. A. Evangelista, "Frozen Natural Orbitals for the State-Averaged Driven Similarity Renormalization Group",
               J. Chem. Theory Comput. 2024, 20, 4170-4181.
        """
        if not self._keep_amplitudes:
            raise RuntimeError(
                "compute_unrelaxed_gamma_vv needs the amplitudes, which "
                "DSRG_MRPT2 keeps only when DSRG_FNO builds it."
            )
        g1 = self.cumulants["gamma1"]
        e1 = self.cumulants["eta1"]
        l2 = self.cumulants["lambda2"]
        l3 = self.cumulants["lambda3"]
        T1, T2, S2 = self.T1, self.T2, self.S2
        # T2[xyev] and T2[uxie] blocks, from the pair symmetry T2[ijab] = T2[jiba]
        t_aava = T2["aaav"].transpose(1, 0, 3, 2)
        s_aava = S2["aaav"].transpose(1, 0, 3, 2)
        t_acav = T2["cava"].transpose(1, 0, 3, 2)
        s_acav = S2["cava"].transpose(1, 0, 3, 2)
        t_caav, s_caav = T2["caav"], S2["caav"]
        t_aavv = T2["aavv"]

        def c(subscripts, *operands):
            return np.einsum(subscripts, *operands, optimize=True)

        G = 2.0 * c("me,mf->ef", T1["cv"], T1["cv"])
        G += c("ue,vf,uv->ef", T1["av"], T1["av"], g1)
        G += c("ue,xyfv,uvxy->ef", T1["av"], t_aava, l2)
        G += c("xf,uvey,uvxy->ef", T1["av"], t_aava, l2)

        g1g1 = l2 + c("ux,vy->uvxy", g1, g1) - 0.5 * c("vx,uy->uvxy", g1, g1)
        G += c("uvac,xybc,uvxy->ab", t_aavv, t_aavv, g1g1)

        G += 0.5 * c("uvez,xyfw,wz,uvxy->ef", t_aava, t_aava, e1, l2)
        G += 0.5 * c("umxe,vmyf,uv,yx->ef", t_acav, s_acav, g1, e1)
        G += 0.5 * c("muxe,mvyf,uv,yx->ef", t_caav, s_caav, g1, e1)
        G += 0.25 * c("uxez,vyfw,uv,xy,wz->ef", t_aava, s_aava, g1, g1, e1)
        G += c("vmye,xmuf,uvxy->ef", t_acav, s_acav, l2)
        G -= c("mvye,xmuf,uvxy->ef", t_caav, t_acav, l2)
        G -= c("mvye,mxuf,uvyx->ef", t_caav, t_caav, l2)
        G += 0.5 * c("wvey,zxfu,wz,uvxy->ef", t_aava, s_aava, g1, l2)
        G -= 0.5 * c("vwey,zxfu,wz,uvxy->ef", t_aava, t_aava, g1, l2)
        G -= 0.5 * c("vwey,xzfu,wz,uvyx->ef", t_aava, t_aava, g1, l2)
        G += c("uvez,xyfw,xyzuwv->ef", t_aava, t_aava, l3)

        G += self._gamma_vv_ccvv()
        G += self._gamma_vv_cavv()
        G += self._gamma_vv_ccav()

        # symmetric up to numerical noise
        return 0.5 * (G + G.T)

    def _gamma_vv_ccvv(self):
        # 2 T2[mnac] S2[mnbc], one m at a time
        G = np.zeros((self.nvirt,) * 2)
        cvB = self.ints["B"]["cv"]
        eps = self.ints["eps"]
        T_m = np.empty((self.ncore, self.nvirt, self.nvirt))
        for m in range(self.ncore):
            # T_m[n,e,f] = T2[m,n,e,f]
            np.einsum("eB,nfB->nef", cvB[m], cvB, optimize=True, out=T_m)
            compute_t2_block(
                T_m[None],
                eps["c"][m : m + 1],
                eps["c"],
                eps["v"],
                eps["v"],
                self.flow_param,
            )
            S_m = 2.0 * T_m - T_m.swapaxes(1, 2)
            G += 2.0 * np.einsum("nac,nbc->ab", T_m, S_m, optimize=True)
        return G

    def _gamma_vv_cavv(self):
        # (T2[muac] S2[mvbc] + T2[muca] S2[mvcb]) gamma1[uv], one m at a time
        G = np.zeros((self.nvirt,) * 2)
        cvB = self.ints["B"]["cv"]
        vaB = self.ints["B"]["va"]
        eps = self.ints["eps"]
        g1 = self.cumulants["gamma1"]
        T_m = np.empty((self.nact, self.nvirt, self.nvirt))
        for m in range(self.ncore):
            # T_m[u,e,f] = T2[m,u,e,f]
            np.einsum("eB,fuB->uef", cvB[m], vaB, optimize=True, out=T_m)
            compute_t2_block(
                T_m[None],
                eps["c"][m : m + 1],
                eps["a"],
                eps["v"],
                eps["v"],
                self.flow_param,
            )
            S_m = 2.0 * T_m - T_m.swapaxes(1, 2)
            G += np.einsum("uac,vbc,uv->ab", T_m, S_m, g1, optimize=True)
            G += np.einsum("uca,vcb,uv->ab", T_m, S_m, g1, optimize=True)
        return G

    def _gamma_vv_ccav(self):
        # T2[mnva] S2[mnub] eta1[uv], one m at a time
        G = np.zeros((self.nvirt,) * 2)
        cvB = self.ints["B"]["cv"]
        caB = self.ints["B"]["ca"]
        eps = self.ints["eps"]
        e1 = self.cumulants["eta1"]
        T_m = np.empty((self.ncore, self.nact, self.nvirt))
        X_m = np.empty((self.ncore, self.nact, self.nvirt))
        for m in range(self.ncore):
            # T_m[n,u,e] = T2[m,n,u,e] and X_m[n,u,e] = T2[n,m,u,e]
            np.einsum("uB,neB->nue", caB[m], cvB, optimize=True, out=T_m)
            np.einsum("eB,nuB->nue", cvB[m], caB, optimize=True, out=X_m)
            for t in (T_m, X_m):
                compute_t2_block(
                    t[None],
                    eps["c"][m : m + 1],
                    eps["c"],
                    eps["a"],
                    eps["v"],
                    self.flow_param,
                )
            S_m = 2.0 * T_m - X_m
            G += np.einsum("nva,nub,uv->ab", T_m, S_m, e1, optimize=True)
        return G
