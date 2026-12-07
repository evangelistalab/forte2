from dataclasses import dataclass

import numpy as np

from .mp2_base import MP2Base
from forte2.scf import RHF


@dataclass
class RMP2(MP2Base):
    """Density-fitted MP2 for an RHF reference.

    Bind the method to an RHF object, call :meth:`run`, and then request
    optional density matrices with :meth:`make_rdm` or :meth:`make_cumulant`.

    Returns
    -------
    float
        MP2 total energy (E_HF + E_corr).
    """

    def __call__(self, parent_method):
        if not isinstance(parent_method, RHF):
            raise TypeError("RMP2 requires an RHF reference.")
        self._register_parent_method(parent_method)
        return self

    def _reference_label(self) -> str:
        return "RHF"

    def _startup(self):
        super()._startup()
        self.eps = self.parent_method.eps[0].copy()
        self.nocc = self.parent_method.na
        self.nvir = self.parent_method.nuocc

    def _build_df_iaQ(self):
        nocc = self.nocc
        C_occ = self.C[0][:, :nocc]
        C_vir = self.C[0][:, nocc:]

        B_Qia = self.fock_builder.B_tensor_gen_block(C_occ, C_vir)
        assert B_Qia.shape[1] == nocc, f"B occ mismatch: {B_Qia.shape[1]} vs {nocc}"
        assert (
            B_Qia.shape[2] == self.nvir
        ), f"B vir mismatch: {B_Qia.shape[2]} vs {self.nvir}"

        return B_Qia.transpose(1, 2, 0).copy()

    def _build_t2_all(self, B, store_t2=None):
        """
        Compute the MP2 energy and optionally retain the amplitudes t_{ij}^{ab}.

        Shapes
        ------
        B: (nocc, nvir, naux)
        t2: (nocc, nocc, nvir, nvir), or None

        Energy
        ------
        E_corr = Σ_{ijab} (2(ia|jb) - (ib|ja)) * (ia|jb) / Δ_{ij}^{ab}
            = Σ_{ijab} (2 g_{ij}^{ab} - g_{ij}^{ba}) * t_{ij}^{ab}
        """
        eps_i = self.eps[: self.nocc]
        eps_a = self.eps[self.nocc :]

        if store_t2 is None:
            store_t2 = self.store_t2

        nocc, nvir = self.nocc, self.nvir
        t2 = np.empty((nocc, nocc, nvir, nvir)) if store_t2 else None

        E_corr = 0.0
        gijab = np.empty((nvir, nvir))
        tijab = np.empty((nvir, nvir))

        eps_vir = np.ascontiguousarray(eps_a[:, None] + eps_a[None, :])

        for i in range(nocc):
            Bi = B[i]  # (nvir, naux)
            for j in range(nocc):
                Bj = B[j]
                np.dot(Bi, Bj.T, out=gijab)
                denom = eps_i[i] + eps_i[j] - eps_vir
                self._safe_divide(gijab, denom, out=tijab)
                if store_t2:
                    t2[i, j] = tijab

                # energy contribution
                E_corr += np.sum((2.0 * gijab - gijab.T) * tijab)

        return t2, E_corr

    def _make_mp2_sf_1rdm_intermediates(self, B):
        """
        Fast unrelaxed spin-summed MP2 1-RDM using DF factors B[i,a,Q].
        No full t2 tensor is formed.

        Returns gamma with:
        gamma1_oo = 2I - (dm1occ + dm1occ.T)
        gamma1_vv =      (dm1vir + dm1vir.T)
        """
        eps_o = self.eps[: self.nocc]
        eps_v = self.eps[self.nocc :]
        nocc, nvir = self.nocc, self.nvir
        nmo = nocc + nvir

        gamma1occ = np.zeros((nocc, nocc))
        gamma1vir = np.zeros((nvir, nvir))

        ea_ab = eps_v[:, None] + eps_v[None, :]  # (a,b)

        for i in range(nocc):
            # g_jab = (ia|jb) for all j,a,b via DF
            # B[i]: (a,Q), B: (j,b,Q)
            g_jab = np.einsum("aQ,jbQ->jab", B[i], B, optimize=True)  # (j,a,b)

            denom = (eps_o[i] + eps_o[:, None, None]) - ea_ab[None, :, :]  # (j,a,b)
            t2i = self._safe_divide(g_jab, denom)

            l2i = t2i  # real case; for complex use t2i.conj()

            # gamma1vir += 2*einsum('jca,jcb->ba', l2i, t2i) - einsum('jca,jbc->ba', l2i, t2i)
            gamma1vir += 2.0 * np.einsum(
                "jca,jcb->ba", l2i, t2i, optimize=True
            ) - np.einsum("jca,jbc->ba", l2i, t2i, optimize=True)

            # gamma1occ += 2*einsum('iab,jab->ij', l2i, t2i) - einsum('iab,jba->ij', l2i, t2i)
            gamma1occ += 2.0 * np.einsum(
                "iab,jab->ij", l2i, t2i, optimize=True
            ) - np.einsum("iab,jba->ij", l2i, t2i, optimize=True)

        gamma1 = np.zeros((nmo, nmo))
        gamma1[:nocc, :nocc] = 2.0 * np.eye(nocc)
        gamma1[:nocc, :nocc] += -(gamma1occ + gamma1occ.T)
        gamma1[nocc:, nocc:] += gamma1vir + gamma1vir.T
        return gamma1

    def _make_mp2_sf_2rdm(self, t2, gamma1):
        """Build Γ[p,q,r,s] = Σστ ⟨pσ† qτ† sτ rσ⟩ in the MO basis."""
        nocc = self.nocc
        nmo = nocc + self.nvir
        gamma2 = np.zeros((nmo,) * 4, dtype=t2.dtype)

        doubles = 2.0 * (2.0 * t2 - t2.swapaxes(2, 3))
        gamma2[:nocc, :nocc, nocc:, nocc:] = doubles
        gamma2[nocc:, nocc:, :nocc, :nocc] = doubles.conj().transpose(2, 3, 0, 1)

        # Products of the reference density with the one-body correction.
        delta = gamma1.copy()
        delta[np.diag_indices(nocc)] -= 2.0
        for i in range(nocc):
            gamma2[i, :, i, :] += 2.0 * delta
            gamma2[:, i, :, i] += 2.0 * delta
            gamma2[:, i, i, :] -= delta
            gamma2[i, :, :, i] -= delta

        # Direct and exchange terms of the reference determinant.
        i, j = np.ogrid[:nocc, :nocc]
        gamma2[i, j, i, j] += 4.0
        gamma2[i, j, j, i] -= 2.0
        return gamma2

    def make_1rdm(self, *, ao_repr=False):
        gamma1 = self._make_mp2_sf_1rdm_intermediates(self.B_iaQ)
        return self._transform_1rdm_mo_to_ao(gamma1, self.C[0]) if ao_repr else gamma1

    def _get_t2_for_rdms(self):
        if self.t2 is not None:
            return self.t2

        # Rebuild amplitudes locally without retaining them on the MP2 object.
        return self._build_t2_all(self.B_iaQ, store_t2=True)[0]

    def make_2rdm(self, gamma1=None, *, ao_repr=False):
        """Build the 2-RDM from the optional MO-basis 1-RDM."""
        if gamma1 is None:
            gamma1 = self.make_1rdm()
        gamma2 = self._make_mp2_sf_2rdm(self._get_t2_for_rdms(), gamma1)
        return self._transform_2rdm_mo_to_ao(gamma2, self.C[0]) if ao_repr else gamma2

    def make_2cumulant(self, gamma1=None, gamma2=None, *, ao_repr=False):
        """Build the 2-cumulant from the optional MO-basis RDMs."""
        if gamma1 is None:
            gamma1 = self.make_1rdm()
        if gamma2 is None:
            gamma2 = self.make_2rdm(gamma1)
        cumulant = self._make_mp2_sf_2cumulants(gamma1, gamma2)
        return self._transform_2rdm_mo_to_ao(cumulant, self.C[0]) if ao_repr else cumulant

    make_1rdm_sf = make_1rdm
    make_2rdm_sf = make_2rdm
    make_2cumulant_sf = make_2cumulant

    def make_cumulants(self):
        gamma1 = self.make_1rdm()
        gamma2 = self.make_2rdm(gamma1)
        lambda2 = self.make_2cumulant(gamma1, gamma2)
        return gamma1, gamma2, lambda2

    def energy_given_rdms(self, Ecore, H, V, gamma1, gamma2):
        """Contract the spin-free RDMs with integrals in the same orbital basis."""
        e1 = np.einsum("pq,pq->", H, gamma1, optimize=True)
        e2 = 0.5 * np.einsum("pqrs,pqrs->", V, gamma2, optimize=True)
        return Ecore + e1 + e2
