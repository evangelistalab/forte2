from dataclasses import dataclass, field

import numpy as np

from .dsrg_common import ZeroTensor
from .rel_dsrg_base import RelDSRGBase
from .utils import (
    compute_t1_block,
    compute_t2_block,
    renormalize_V_block,
    renormalize_3index,
)


@dataclass
class RelDSRG_MRPT2(RelDSRGBase):
    """
    Two-component relativistic driven similarity renormalization group
    second-order multireference perturbation theory (2C-DSRG-MRPT2).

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
          and drops the three-body one, so the 3-RDM is never built.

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
    .. [5] Z. Zhao and F. A. Evangelista, "One-step relativistic driven similarity renormalization group multireference perturbation theory",
           J. Chem. Theory Comput. 2026, 22, 7230-7248.
    """

    # Keep the amplitudes of the last solve for compute_unrelaxed_gamma_vv
    _keep_amplitudes: bool = field(init=False, default=False)

    def get_integrals(self):
        ints, cumulants = super().get_integrals()
        ints["F"] = self.fock - np.diag(np.diag(self.fock))  # remove diagonal

        B = self._b_blocks(["ca", "cv", "aa", "av"])
        V = dict()
        V["aaaa"] = np.einsum("Bux,Bvy->uvxy", B["aa"], B["aa"], optimize=True)
        V["aaaa"] -= V["aaaa"].swapaxes(2, 3)
        V["caaa"] = np.einsum("Biu,Bvw->ivuw", B["ca"], B["aa"], optimize=True)
        V["caaa"] -= V["caaa"].swapaxes(2, 3)
        V["aaav"] = np.einsum("Buv,Bwa->uwva", B["aa"], B["av"], optimize=True)
        V["aaav"] -= V["aaav"].swapaxes(0, 1)
        V["ccaa"] = np.einsum("Biu,Bjv->ijuv", B["ca"], B["ca"], optimize=True)
        V["ccaa"] -= V["ccaa"].swapaxes(2, 3)
        V["caav"] = np.einsum("Biu,Bva->ivua", B["ca"], B["av"], optimize=True)
        V["caav"] -= np.einsum("Bia,Bvu->ivua", B["cv"], B["aa"], optimize=True)
        V["aavv"] = np.einsum("Bua,Bvb->uvab", B["av"], B["av"], optimize=True)
        V["aavv"] -= V["aavv"].swapaxes(2, 3)
        ints["V"] = V

        # These are used in on-the-fly energy/Hbar computations
        ints["B"] = {
            blk: B[blk].transpose(1, 2, 0).copy() for blk in ("ca", "cv", "av")
        }
        return ints, cumulants

    def solve_dsrg(self, form_hbar=False):
        self.T1, self.T2 = self._build_tamps()
        self.F_tilde = self._renormalize_F()
        # self.ints["V"] gets renormalized to V_tilde in place for the following blocks:
        # caaa, aaav, ccaa, caav, aavv
        # The aaaa block remains untouched, and can be safely used in reference relaxation
        self._renormalize_V_in_place()
        E = self._compute_pt2_energy(form_hbar=form_hbar)
        self.F_tilde = None
        if not self._keep_amplitudes:
            self.T1 = self.T2 = None
        return E + self.ints["E"]

    def _compute_pt2_energy(self, form_hbar=False):
        h = self.dsrg_helper
        if form_hbar:
            self.hbar1 = np.zeros((self.nact,) * 2, dtype=complex)
            self.hbar2 = np.zeros((self.nact,) * 4, dtype=complex)

        V = self.ints["V"]
        E = h.H_T_C0(
            self.F_tilde, V, self.T1, self.T2, self.cumulants, store_large=False
        )
        E += self._compute_pt2_energy_ccvv()
        E += self._compute_pt2_energy_cavv(form_hbar=form_hbar)
        E += self._compute_pt2_energy_ccav(form_hbar=form_hbar)

        if form_hbar:
            # the streamed terms above are whole; every contribution enters as
            # half of its Hermitian completion, which _build_hbar closes
            self.hbar1 *= 0.5
            h.H_T_C1_aa(
                self.hbar1,
                self.F_tilde,
                V,
                self.T1,
                self.T2,
                self.cumulants,
                scale=0.5,
                store_large=False,
            )
            h.H_T_C2_aaaa(
                self.hbar2, self.F_tilde, V, self.T1, self.T2, self.cumulants, scale=0.5
            )
        return E

    def _build_tamps(self):
        t2 = dict()

        for key in ["caaa", "aaav", "ccaa", "caav", "aavv"]:
            t2[key] = self.ints["V"][key].conj()
            compute_t2_block(
                t2[key],
                *(self.ints["eps"][_] for _ in key),
                self.flow_param,
            )

        t1_tmp = self.ints["F"][self.hole, self.part].conj().copy()
        t2_hapa = np.zeros(
            (self.nhole, self.nact, self.npart, self.nact), dtype=complex
        )
        t2_hapa[self.hc, :, self.pa, :] = t2["caaa"].copy()
        t2_hapa[self.hc, :, self.pv, :] = -t2["caav"].swapaxes(2, 3).copy()
        t2_hapa[self.ha, :, self.pv, :] = -t2["aaav"].swapaxes(2, 3).copy()
        t1_tmp += np.einsum(
            "xu,iuax,xu->ia",
            self.delta_actv,
            t2_hapa,
            self.cumulants["gamma1"],
            optimize=True,
        )
        t1 = dict()
        t1["ca"] = t1_tmp[self.hc, self.pa].copy()
        t1["cv"] = t1_tmp[self.hc, self.pv].copy()
        t1["av"] = t1_tmp[self.ha, self.pv].copy()

        for key in ["ca", "cv", "av"]:
            compute_t1_block(
                t1[key],
                *(self.ints["eps"][_] for _ in key),
                self.flow_param,
            )

        return t1, t2

    def _renormalize_F(self):
        f_temp = np.conj(self.ints["F"][self.hole, self.part]).copy()
        delta_ia = self.eps[self.hole][:, None] - self.eps[self.part][None, :]
        exp_delta_1 = np.exp(-self.flow_param * delta_ia**2)
        t2_hapa = np.zeros(
            (self.nhole, self.nact, self.npart, self.nact), dtype=complex
        )
        t2_hapa[self.hc, :, self.pa, :] = self.T2["caaa"].copy()
        t2_hapa[self.hc, :, self.pv, :] = -self.T2["caav"].swapaxes(2, 3).copy()
        t2_hapa[self.ha, :, self.pv, :] = -self.T2["aaav"].swapaxes(2, 3).copy()
        f_temp += (
            f_temp * exp_delta_1
            + np.einsum(
                "xu,iuax,xu->ia",
                self.delta_actv,
                t2_hapa,
                self.cumulants["gamma1"],
                optimize=True,
            )
            * exp_delta_1
        )
        np.conj(f_temp, out=f_temp)
        F_tilde = dict()
        F_tilde["ca"] = f_temp[self.hc, self.pa].copy()
        F_tilde["cv"] = f_temp[self.hc, self.pv].copy()
        F_tilde["av"] = f_temp[self.ha, self.pv].copy()

        return F_tilde

    def _renormalize_V_in_place(self):
        V_tilde = self.ints["V"]
        for key in ["caaa", "aaav", "ccaa", "caav", "aavv"]:
            renormalize_V_block(
                V_tilde[key],
                *(self.ints["eps"][_] for _ in key),
                self.flow_param,
            )

    def _compute_pt2_energy_ccvv(self):
        # This computes the following contribution to the energy:
        # E += +0.250 * np.einsum("ijab,ijab->", T2["ccvv"], V["ccvv"], optimize=True)
        E = 0.0
        Vbare_i = np.empty((self.ncore, self.nvirt, self.nvirt), dtype=complex)
        Vtmp = np.empty((self.ncore, self.nvirt, self.nvirt), dtype=complex)
        Vr_i = np.empty((self.ncore, self.nvirt, self.nvirt), dtype=complex)
        B_cv = self.ints["B"]["cv"]
        for i in range(self.ncore):
            # T2 = conj(Vbare * renorm) and V = Vbare * (1 + exp), so we compute
            # conj(Vbare_i) * Vr_i with Vbare_i = Vbare * renorm, Vr_i = Vbare * (1 + exp)
            # this path is optimal because it is basically B_cv @ B_cv[i].T
            np.einsum("aB,jbB->jba", B_cv[i, :, :], B_cv, optimize=True, out=Vbare_i)
            np.copyto(Vtmp, Vbare_i.swapaxes(1, 2))
            Vbare_i -= Vtmp
            # copy to Vr_i
            Vr_i[:] = Vbare_i
            renormalize_3index(
                Vr_i,
                Vbare_i,
                self.ints["eps"]["c"][i],
                self.ints["eps"]["c"],
                self.ints["eps"]["v"],
                self.ints["eps"]["v"],
                self.flow_param,
            )
            # equivalent to E += 0.250 * np.einsum("jba,jba->", Vbare_i.conj(), Vr_i, optimize=True)
            E += 0.250 * np.sum(Vbare_i.conj() * Vr_i)

        return E

    def _compute_pt2_energy_cavv(self, form_hbar=False):
        # This computes the following contribution to the energy:
        # E += +0.500 * np.einsum(
        #     "iuab,ivab,vu->",
        #     T2["cavv"],
        #     V["cavv"],
        #     gamma1,
        #     optimize=True,
        # )
        # If relaxing the reference, also compute the cavv contribution to Hbar_aa
        # _F += +0.500 * np.einsum(
        #     "iuab,ivab->uv",
        #     T2["cavv"],
        #     V["cavv"],
        #     optimize=True,
        # )
        E = 0.0
        Vbare_i = np.empty((self.nact, self.nvirt, self.nvirt), dtype=complex)
        Vtmp = np.empty((self.nact, self.nvirt, self.nvirt), dtype=complex)
        Vr_i = np.empty((self.nact, self.nvirt, self.nvirt), dtype=complex)
        B_av = self.ints["B"]["av"]
        B_cv = self.ints["B"]["cv"]
        for i in range(self.ncore):
            # T2 = conj(Vbare * renorm) and V = Vbare * (1 + exp), each with the
            # denominator of its own active index, so we compute
            # conj(Vbare_i) * Vr_i with Vbare_i = Vbare * renorm, Vr_i = Vbare * (1 + exp)
            # again, this path is optimal because it is basically B_av @ B_cv[i].T
            np.einsum("aB,ubB->uba", B_cv[i, :, :], B_av, optimize=True, out=Vbare_i)
            np.copyto(Vtmp, Vbare_i.swapaxes(1, 2))
            Vbare_i -= Vtmp
            # copy to Vr_i
            Vr_i[:] = Vbare_i
            renormalize_3index(
                Vr_i,
                Vbare_i,
                self.ints["eps"]["c"][i],
                self.ints["eps"]["a"],
                self.ints["eps"]["v"],
                self.ints["eps"]["v"],
                self.flow_param,
            )
            E += 0.500 * np.einsum(
                "uba,vba,vu->",
                Vbare_i.conj(),
                Vr_i,
                self.cumulants["gamma1"],
                optimize=True,
            )
            if form_hbar:
                # optimal path, fastest varying indices contracted away
                # self.hbar1 += 0.500 * np.einsum(
                #     "uba,vba->uv",
                #     Vbare_i.conj(),
                #     Vr_i,
                #     optimize=True,
                # )
                self.hbar1 += 0.500 * np.tensordot(
                    Vbare_i.conj(), Vr_i, axes=([1, 2], [1, 2])
                )

        return E

    def _compute_pt2_energy_ccav(self, form_hbar=False):
        # This computes the following contribution to the energy:
        # E += +0.500 * np.einsum(
        #     "ijua,ijva,uv->",
        #     T2["ccav"],
        #     V["ccav"],
        #     eta1,
        #     optimize=True,
        # )
        # If relaxing the reference, also compute the ccav contribution to Hbar_aa
        # _F += -0.500 * np.einsum(
        #     "ijua,ijva->vu",
        #     T2["ccav"],
        #     V["ccav"],
        #     optimize=True,
        # )

        E = 0.0
        Vbare_i = np.empty((self.ncore, self.nvirt, self.nact), dtype=complex)
        Vtmp = np.empty((self.ncore, self.nvirt, self.nact), dtype=complex)
        Vr_i = np.empty((self.ncore, self.nvirt, self.nact), dtype=complex)
        B_cv = self.ints["B"]["cv"]
        B_ca = self.ints["B"]["ca"]
        for i in range(self.ncore):
            # T2 = conj(Vbare * renorm) and V = Vbare * (1 + exp), each with the
            # denominator of its own active index, so we compute
            # conj(Vbare_i) * Vr_i with Vbare_i = Vbare * renorm, Vr_i = Vbare * (1 + exp)
            np.einsum("uB,jaB->jau", B_ca[i, :, :], B_cv, optimize=True, out=Vbare_i)
            np.einsum("aB,juB->jau", B_cv[i, :, :], B_ca, optimize=True, out=Vtmp)
            Vbare_i -= Vtmp
            # copy to Vr_i
            Vr_i[:] = Vbare_i
            renormalize_3index(
                Vr_i,
                Vbare_i,
                self.ints["eps"]["c"][i],
                self.ints["eps"]["c"],
                self.ints["eps"]["v"],
                self.ints["eps"]["a"],
                self.flow_param,
            )
            E += 0.500 * np.einsum(
                "jau,jav,uv->",
                Vbare_i.conj(),
                Vr_i,
                self.cumulants["eta1"],
                optimize=True,
            )
            if form_hbar:
                self.hbar1 += -0.500 * np.einsum(
                    "jau,jav->vu",
                    Vbare_i.conj(),
                    Vr_i,
                    optimize=True,
                )

        return E

    def compute_unrelaxed_gamma_vv(self):
        """The virtual-virtual block of the unrelaxed second-order 1-RDM.

        This is Gamma_ef = (1/2) <Phi0| [[a+_e a_f, A], A] |Phi0>, eqs. 8-9 of
        ref. [1], an expectation value without orbital or amplitude response.
        The reference contributes nothing, since no reference determinant
        occupies a virtual spinor. The ccvv, cavv and ccav terms are streamed
        from the three-index integrals, like the energy's.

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
                "RelDSRG_MRPT2 keeps only when RelDSRG_FNO builds it."
            )
        gamma1 = self.cumulants["gamma1"]
        eta1 = self.cumulants["eta1"]
        lambda2 = self.cumulants["lambda2"]
        lambda3 = self.cumulants["lambda3"]
        T1 = self.T1
        T2 = self.T2

        Gamma = np.zeros((self.nvirt, self.nvirt), dtype=complex)
        Gamma += +1.000 * np.einsum(
            "ia,ib->ab", T1["cv"], T1["cv"].conj(), optimize=True
        )
        Gamma += +1.000 * np.einsum(
            "uv,va,ub->ab", gamma1, T1["av"], T1["av"].conj(), optimize=True
        )
        Gamma += -0.500 * np.einsum(
            "uvwx,ub,wxva->ab", lambda2, T1["av"].conj(), T2["aaav"], optimize=True
        )
        Gamma += -0.500 * np.einsum(
            "uvwx,wa,uvxb->ab", lambda2, T1["av"], T2["aaav"].conj(), optimize=True
        )
        Gamma += +1.000 * np.einsum(
            "uv,wx,ixua,iwvb->ab",
            eta1,
            gamma1,
            T2["caav"],
            T2["caav"].conj(),
            optimize=True,
        )
        Gamma += -1.000 * np.einsum(
            "uvwx,iwva,iuxb->ab", lambda2, T2["caav"], T2["caav"].conj(), optimize=True
        )
        Gamma += +0.500 * np.einsum(
            "uv,wx,yz,xzua,wyvb->ab",
            eta1,
            gamma1,
            gamma1,
            T2["aaav"],
            T2["aaav"].conj(),
            optimize=True,
        )
        Gamma += +0.250 * np.einsum(
            "uv,wxyz,yzua,wxvb->ab",
            eta1,
            lambda2,
            T2["aaav"],
            T2["aaav"].conj(),
            optimize=True,
        )
        Gamma += -1.000 * np.einsum(
            "uv,wxyz,vyxa,uwzb->ab",
            gamma1,
            lambda2,
            T2["aaav"],
            T2["aaav"].conj(),
            optimize=True,
        )
        Gamma += +0.500 * np.einsum(
            "uv,wx,vxac,uwbc->ab",
            gamma1,
            gamma1,
            T2["aavv"],
            T2["aavv"].conj(),
            optimize=True,
        )
        Gamma += +0.250 * np.einsum(
            "uvwx,wxac,uvbc->ab", lambda2, T2["aavv"], T2["aavv"].conj(), optimize=True
        )
        if not isinstance(lambda3, ZeroTensor):
            Gamma += -0.250000 * np.einsum(
                "uvwxyz,xywa,uvzb->ab",
                lambda3,
                T2["aaav"],
                T2["aaav"].conj(),
                optimize=True,
            )

        Gamma += self._compute_gamma_vv_ccvv()
        Gamma += self._compute_gamma_vv_cavv()
        Gamma += self._compute_gamma_vv_ccav()

        # defensive Hermitization - Gamma should already be hermitian, this removes numerical noise
        Gamma = 0.5 * (Gamma + Gamma.conj().T)
        return Gamma

    def _compute_gamma_vv_ccvv(self):
        # Gamma["vv"] += 0.500 * einsum("ijac,ijbc->ab", T2["ccvv"], T2["ccvv"].conj())
        Gamma = np.zeros((self.nvirt, self.nvirt), dtype=complex)
        Vbare_i = np.empty((self.ncore, self.nvirt, self.nvirt), dtype=complex)
        Vtmp = np.empty((self.ncore, self.nvirt, self.nvirt), dtype=complex)
        B_cv = self.ints["B"]["cv"]
        for i in range(self.ncore):
            np.einsum("aB,jbB->jba", B_cv[i, :, :], B_cv, optimize=True, out=Vbare_i)
            np.copyto(Vtmp, Vbare_i.swapaxes(1, 2))
            Vbare_i -= Vtmp
            T2_i = Vbare_i.conj()
            compute_t2_block(
                T2_i[None, :, :, :],
                self.ints["eps"]["c"][i : i + 1],
                self.ints["eps"]["c"],
                self.ints["eps"]["v"],
                self.ints["eps"]["v"],
                self.flow_param,
            )
            Gamma += 0.500 * np.einsum("jec,jfc->ef", T2_i, T2_i.conj(), optimize=True)
        return Gamma

    def _compute_gamma_vv_cavv(self):
        # Gamma["vv"] += 1.000 * einsum("uv,ivac,iubc->ab", gamma1, T2["cavv"], T2["cavv"].conj())
        Gamma = np.zeros((self.nvirt, self.nvirt), dtype=complex)
        Vbare_i = np.empty((self.nact, self.nvirt, self.nvirt), dtype=complex)
        Vtmp = np.empty((self.nact, self.nvirt, self.nvirt), dtype=complex)
        B_av = self.ints["B"]["av"]
        B_cv = self.ints["B"]["cv"]
        gamma1 = self.cumulants["gamma1"]
        for i in range(self.ncore):
            np.einsum("aB,ubB->uba", B_cv[i, :, :], B_av, optimize=True, out=Vbare_i)
            np.copyto(Vtmp, Vbare_i.swapaxes(1, 2))
            Vbare_i -= Vtmp
            T2_i = Vbare_i.conj()
            compute_t2_block(
                T2_i[None, :, :, :],
                self.ints["eps"]["c"][i : i + 1],
                self.ints["eps"]["a"],
                self.ints["eps"]["v"],
                self.ints["eps"]["v"],
                self.flow_param,
            )
            Gamma += np.einsum(
                "uv,vec,ufc->ef", gamma1, T2_i, T2_i.conj(), optimize=True
            )
        return Gamma

    def _compute_gamma_vv_ccav(self):
        # Gamma["vv"] += 0.500 * einsum("uv,ijua,ijvb->ab", eta1, T2["ccav"], T2["ccav"].conj())
        Gamma = np.zeros((self.nvirt, self.nvirt), dtype=complex)
        Vbare_i = np.empty((self.ncore, self.nvirt, self.nact), dtype=complex)
        Vtmp = np.empty((self.ncore, self.nvirt, self.nact), dtype=complex)
        B_cv = self.ints["B"]["cv"]
        B_ca = self.ints["B"]["ca"]
        eta1 = self.cumulants["eta1"]
        for i in range(self.ncore):
            np.einsum("uB,jaB->jau", B_ca[i, :, :], B_cv, optimize=True, out=Vbare_i)
            np.einsum("aB,juB->jau", B_cv[i, :, :], B_ca, optimize=True, out=Vtmp)
            Vbare_i -= Vtmp
            T2_i = Vbare_i.conj()
            compute_t2_block(
                T2_i[None, :, :, :],
                self.ints["eps"]["c"][i : i + 1],
                self.ints["eps"]["c"],
                self.ints["eps"]["v"],
                self.ints["eps"]["a"],
                self.flow_param,
            )
            Gamma += 0.500 * np.einsum(
                "uv,jeu,jfv->ef", eta1, T2_i, T2_i.conj(), optimize=True
            )
        return Gamma
