from dataclasses import dataclass
import time

import numpy as np

from .mp2_base import MP2Base
from forte2.ci.ci_utils import make_2cumulant_so
from forte2.scf import UHF


@dataclass
class UMP2(MP2Base):
    """Density-fitted MP2 for a UHF reference.

    Bind the method to a UHF object, call :meth:`run`, and then request
    density matrices with :meth:`make_rdm` or :meth:`make_cumulant`.
    Spin-summed densities are formed after transforming
    each spin block to the AO basis.

    Returns
    -------
    float
        MP2 total energy (E_HF + E_corr).
    """

    _spin_free_in_ao = True

    def __call__(self, parent_method):
        if not isinstance(parent_method, UHF):
            raise TypeError("UMP2 requires a UHF reference.")
        self._register_parent_method(parent_method)
        return self

    def _reference_label(self) -> str:
        return "UHF"

    def _t2_norm(self):
        if any(getattr(self, attr, None) is None for attr in ("t2_a", "t2_b", "t2_ab")):
            return None
        return (
            np.linalg.norm(self.t2_a)
            + np.linalg.norm(self.t2_b)
            + np.linalg.norm(self.t2_ab)
        )

    def _startup(self, reference=None):
        if reference is None:
            reference = self.parent_method
        super()._startup(reference)
        self.Ca = self.C[0]
        self.Cb = self.C[1]
        self.eps_a = reference.eps[0].copy()
        self.eps_b = reference.eps[1].copy()

        # occupations
        self.naocc = reference.na
        self.nbocc = reference.nb

        # total MOs
        self.nmo = reference.nmo

        # virtuals
        self.navir = self.nmo - self.naocc
        self.nbvir = self.nmo - self.nbocc

    def run(self):
        t0 = time.monotonic()

        self._startup()

        self.B_iaQ = self._build_df_iaQ()

        (self.t2_a, self.t2_b, self.t2_ab, self.E_corr) = self._build_t2_all(self.B_iaQ)

        self.E_total = self.parent_method.E + self.E_corr
        self.E = self.E_total

        self.executed = True
        self._log_completion(time.monotonic() - t0, self._t2_norm())
        return self.E_total

    def _build_df_iaQ(self):
        """
        Build spin-resolved 3-index integrals (ia|Q) using density fitting.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Alpha and beta DF tensors with shapes
            ``(naocc, navir, naux)`` and ``(nbocc, nbvir, naux)``.
        """
        Ca_occ = self.Ca[:, : self.naocc]
        Ca_vir = self.Ca[:, self.naocc :]
        Cb_occ = self.Cb[:, : self.nbocc]
        Cb_vir = self.Cb[:, self.nbocc :]

        Ba_Qia = self.fock_builder.B_tensor_gen_block(Ca_occ, Ca_vir)
        Bb_Qia = self.fock_builder.B_tensor_gen_block(Cb_occ, Cb_vir)

        assert Ba_Qia.shape[1] == self.naocc
        assert Ba_Qia.shape[2] == self.navir
        assert Bb_Qia.shape[1] == self.nbocc
        assert Bb_Qia.shape[2] == self.nbvir

        return (
            Ba_Qia.transpose(1, 2, 0).copy(),
            Bb_Qia.transpose(1, 2, 0).copy(),
        )

    def _build_t2_all(self, B, store_t2=None):
        Ba, Bb = B

        if store_t2 is None:
            store_t2 = self.store_t2

        eps_a_i = self.eps_a[: self.naocc]
        eps_a_a = self.eps_a[self.naocc :]
        eps_b_i = self.eps_b[: self.nbocc]
        eps_b_a = self.eps_b[self.nbocc :]

        naocc, navir = self.naocc, self.navir
        nbocc, nbvir = self.nbocc, self.nbvir

        # allocate
        t2_a = np.zeros((naocc, naocc, navir, navir)) if store_t2 else None
        t2_b = np.zeros((nbocc, nbocc, nbvir, nbvir)) if store_t2 else None
        t2_ab = np.zeros((naocc, nbocc, navir, nbvir)) if store_t2 else None

        E_corr = 0.0
        gijab_aa = np.empty((navir, navir))
        tijab_aa = np.empty((navir, navir))
        gijab_bb = np.empty((nbvir, nbvir))
        tijab_bb = np.empty((nbvir, nbvir))
        gijab_ab = np.empty((navir, nbvir))
        tijab_ab = np.empty((navir, nbvir))
        eps_aa_vv = np.ascontiguousarray(eps_a_a[:, None] + eps_a_a[None, :])
        eps_bb_vv = np.ascontiguousarray(eps_b_a[:, None] + eps_b_a[None, :])
        eps_ab_vv = np.ascontiguousarray(eps_a_a[:, None] + eps_b_a[None, :])

        # =========================
        # ALPHA-ALPHA
        # =========================
        for i in range(naocc):
            Bi = Ba[i]  # (navir, naux)
            for j in range(naocc):
                Bj = Ba[j]

                np.dot(Bi, Bj.T, out=gijab_aa)
                g_as = gijab_aa - gijab_aa.T
                denom = eps_a_i[i] + eps_a_i[j] - eps_aa_vv
                self._safe_divide(g_as, denom, out=tijab_aa)

                if store_t2:
                    t2_a[i, j] = tijab_aa

                # energy (same-spin → 1/4 factor)
                E_corr += 0.25 * np.sum(g_as * tijab_aa)

        # =========================
        # BETA-BETA
        # =========================
        for i in range(nbocc):
            Bi = Bb[i]
            for j in range(nbocc):
                Bj = Bb[j]

                np.dot(Bi, Bj.T, out=gijab_bb)
                g_as = gijab_bb - gijab_bb.T
                denom = eps_b_i[i] + eps_b_i[j] - eps_bb_vv
                self._safe_divide(g_as, denom, out=tijab_bb)

                if store_t2:
                    t2_b[i, j] = tijab_bb

                E_corr += 0.25 * np.sum(g_as * tijab_bb)

        # =========================
        # ALPHA-BETA
        # =========================
        for i in range(naocc):
            Bi = Ba[i]
            for j in range(nbocc):
                Bj = Bb[j]

                np.dot(Bi, Bj.T, out=gijab_ab)
                denom = eps_a_i[i] + eps_b_i[j] - eps_ab_vv
                self._safe_divide(gijab_ab, denom, out=tijab_ab)

                if store_t2:
                    t2_ab[i, j] = tijab_ab

                # opposite-spin → no 1/4 factor
                E_corr += np.sum(gijab_ab * tijab_ab)

        return t2_a, t2_b, t2_ab, E_corr

    def _get_t2_for_rdms(self):
        if all(
            getattr(self, attr, None) is not None for attr in ("t2_a", "t2_b", "t2_ab")
        ):
            return self.t2_a, self.t2_b, self.t2_ab

        # Rebuild amplitudes locally without retaining them on the MP2 object.
        return self._build_t2_all(self.B_iaQ, store_t2=True)[:3]

    def _make_mp2_1rdm_intermediates(self, t2=None):
        if t2 is None:
            t2 = (self.t2_a, self.t2_b, self.t2_ab)
        t2_aa, t2_bb, t2_ab = t2
        # For a beta partner and an alpha density, read the same mixed-spin
        # amplitudes with the two occupied and two virtual indices exchanged.
        t2_ba = None if t2_ab is None else t2_ab.transpose(1, 0, 3, 2)
        gamma_a = self._one_spin_1rdm(0, (t2_aa, t2_ba))
        gamma_b = self._one_spin_1rdm(1, (t2_ab, t2_bb))
        return gamma_a, gamma_b

    def _one_spin_1rdm(self, spin, stored_amplitudes):
        """Accumulate one spin density with one partner occupied orbital at a time."""
        occupations = (self.naocc, self.nbocc)
        eps = (self.eps_a, self.eps_b)
        nocc = occupations[spin]
        gamma = np.zeros((self.nmo, self.nmo), dtype=self.B_iaQ[spin].dtype)
        gamma[:nocc, :nocc] = np.eye(nocc)
        occupied = gamma[:nocc, :nocc]
        virtual = gamma[nocc:, nocc:]

        for partner, stored in enumerate(stored_amplitudes):
            n_partner = occupations[partner]
            weight = 0.5 if partner == spin else 1.0
            if stored is None:
                # The denominator still needs the energy of the fixed partner
                # orbital i. Axes are (j_spin, a_partner, b_spin).
                e_jab = (
                    eps[spin][:nocc, None, None]
                    - eps[partner][None, n_partner:, None]
                    - eps[spin][None, None, nocc:]
                )

            for i in range(n_partner):
                if stored is None:
                    g = np.einsum(
                        "aQ,jbQ->jab",
                        self.B_iaQ[partner][i],
                        self.B_iaQ[spin],
                        optimize=True,
                    )
                    if partner == spin:
                        g -= g.swapaxes(1, 2)
                    t = self._safe_divide(g, eps[partner][i] + e_jab, out=g)
                else:
                    t = stored[i]

                occupied -= weight * np.einsum("jab,kab->jk", t, t, optimize=True)
                virtual += weight * np.einsum("jab,jac->bc", t, t, optimize=True)

        return gamma

    def _make_mp2_sf_1rdm(self, gamma1_a, gamma1_b):
        return gamma1_a + gamma1_b

    def _make_mp2_2rdm(self, gamma1_a, gamma1_b, t2=None):
        if t2 is None:
            t2 = self._get_t2_for_rdms()
        t2_a, t2_b, t2_ab = t2

        nmo = self.nmo
        naocc = self.naocc
        nbocc = self.nbocc

        # Γ[p,q,r,s] = ⟨p† q† s r⟩. In the ab block, p,r are alpha and q,s beta.
        dtype = np.result_type(t2_a, t2_b, t2_ab)
        dm2_aa = np.zeros((nmo,) * 4, dtype=dtype)
        dm2_ab = np.zeros_like(dm2_aa)
        dm2_bb = np.zeros_like(dm2_aa)

        dm2_aa[:naocc, :naocc, naocc:, naocc:] = t2_a
        dm2_aa[naocc:, naocc:, :naocc, :naocc] = t2_a.conj().transpose(2, 3, 0, 1)
        dm2_bb[:nbocc, :nbocc, nbocc:, nbocc:] = t2_b
        dm2_bb[nbocc:, nbocc:, :nbocc, :nbocc] = t2_b.conj().transpose(2, 3, 0, 1)
        dm2_ab[:naocc, :nbocc, naocc:, nbocc:] = t2_ab
        dm2_ab[naocc:, nbocc:, :naocc, :nbocc] = t2_ab.conj().transpose(2, 3, 0, 1)

        # One-body corrections crossed with the reference spin densities.
        da = gamma1_a.copy()
        db = gamma1_b.copy()
        da[np.diag_indices(naocc)] -= 1.0
        db[np.diag_indices(nbocc)] -= 1.0
        for block, delta, nocc in ((dm2_aa, da, naocc), (dm2_bb, db, nbocc)):
            for i in range(nocc):
                block[i, :, i, :] += delta
                block[:, i, :, i] += delta
                block[:, i, i, :] -= delta
                block[i, :, :, i] -= delta
            i, j = np.ogrid[:nocc, :nocc]
            block[i, j, i, j] += 1.0
            block[i, j, j, i] -= 1.0
        for i in range(naocc):
            dm2_ab[i, :, i, :] += db
        for j in range(nbocc):
            dm2_ab[:, j, :, j] += da
        i, j = np.ogrid[:naocc, :nbocc]
        dm2_ab[i, j, i, j] += 1.0
        return dm2_aa, dm2_ab, dm2_bb

    def _make_mp2_sf_2rdm(self, gamma2_aa, gamma2_ab, gamma2_bb):
        # Exchange both particle labels to obtain the beta-alpha block.
        return gamma2_aa + gamma2_bb + gamma2_ab + gamma2_ab.transpose(1, 0, 3, 2)

    def energy_given_rdms(
        self, Ecore, H, V, gamma1_a, gamma1_b, gamma2_aa, gamma2_bb, gamma2_ab
    ):
        """Contract spin densities with physicists' integrals in matching bases.

        For spin-resolved MO densities, pass ``H=(H_a, H_b)`` and
        ``V=(V_aa, V_ab, V_bb)``. In ``V_ab[p,q,r,s]``, indices p,r
        use alpha orbitals and q,s use beta orbitals. For densities already
        transformed into one common basis (e.g. AO), pass its single H and V.
        Pass the two-body densities by name or in the argument order aa, bb, ab.
        """
        h_a, h_b = H if isinstance(H, (tuple, list)) else (H, H)
        v_aa, v_ab, v_bb = V if isinstance(V, (tuple, list)) else (V, V, V)
        e1 = np.einsum("pq,pq->", h_a, gamma1_a) + np.einsum("pq,pq->", h_b, gamma1_b)
        e2 = 0.5 * np.einsum("pqrs,pqrs->", v_aa, gamma2_aa)
        e2 += np.einsum("pqrs,pqrs->", v_ab, gamma2_ab)
        e2 += 0.5 * np.einsum("pqrs,pqrs->", v_bb, gamma2_bb)
        return Ecore + e1 + e2

    def make_1rdm_sd(self, ao_repr=False):
        """Return alpha and beta 1-RDMs in the MO or AO basis."""
        gamma1_a, gamma1_b = self._make_mp2_1rdm_intermediates()
        if ao_repr:
            gamma1_a = self._transform_1rdm_mo_to_ao(gamma1_a, self.Ca)
            gamma1_b = self._transform_1rdm_mo_to_ao(gamma1_b, self.Cb)
        return gamma1_a, gamma1_b

    def make_1rdm_sf(self):
        """Return the spin-summed 1-RDM in the AO basis."""
        gamma1_a, gamma1_b = self.make_1rdm_sd(ao_repr=True)
        return self._make_mp2_sf_1rdm(gamma1_a, gamma1_b)

    def make_2rdm_sd(self, gamma1=None, ao_repr=False):
        """Return aa, ab, and bb 2-RDM blocks in the MO or AO basis.

        When supplied, ``gamma1`` must contain the alpha and beta MO-basis
        1-RDMs used to construct the MO-basis 2-RDM before transformation.
        """
        t2 = self._get_t2_for_rdms()
        if gamma1 is None:
            gamma1_a, gamma1_b = self._make_mp2_1rdm_intermediates(t2)
        else:
            gamma1_a, gamma1_b = gamma1
        gamma2_aa, gamma2_ab, gamma2_bb = self._make_mp2_2rdm(
            gamma1_a, gamma1_b, t2
        )
        if ao_repr:
            gamma2_aa = self._transform_2rdm_mo_to_ao(gamma2_aa, self.Ca)
            gamma2_ab = self._transform_2rdm_mo_to_ao(
                gamma2_ab, self.Ca, self.Cb
            )
            gamma2_bb = self._transform_2rdm_mo_to_ao(gamma2_bb, self.Cb)
        return gamma2_aa, gamma2_ab, gamma2_bb

    def make_2rdm_sf(self, gamma1=None):
        """Return the spin-summed 2-RDM in the AO basis."""
        gamma2_aa, gamma2_ab, gamma2_bb = self.make_2rdm_sd(
            gamma1, ao_repr=True
        )
        return self._make_mp2_sf_2rdm(gamma2_aa, gamma2_ab, gamma2_bb)

    make_1rdm = make_1rdm_sd
    make_2rdm = make_2rdm_sd

    def make_2cumulant(self, gamma1_sf=None, gamma2_sf=None):
        """Return the spin-summed two-particle cumulant in the AO basis."""
        if gamma1_sf is None:
            gamma1_sf = self.make_1rdm_sf()
        if gamma2_sf is None:
            gamma2_sf = self.make_2rdm_sf()
        return self._make_mp2_sf_2cumulants(gamma1_sf, gamma2_sf)

    make_2cumulant_sf = make_2cumulant

    def make_cumulants(self):
        """Return spin-summed one- and two-particle AO-basis tensors."""
        t2 = self._get_t2_for_rdms()
        gamma1_a, gamma1_b = self._make_mp2_1rdm_intermediates(t2)
        gamma2_aa, gamma2_ab, gamma2_bb = self._make_mp2_2rdm(
            gamma1_a, gamma1_b, t2
        )
        gamma1_a = self._transform_1rdm_mo_to_ao(gamma1_a, self.Ca)
        gamma1_b = self._transform_1rdm_mo_to_ao(gamma1_b, self.Cb)
        gamma2_aa = self._transform_2rdm_mo_to_ao(gamma2_aa, self.Ca)
        gamma2_ab = self._transform_2rdm_mo_to_ao(gamma2_ab, self.Ca, self.Cb)
        gamma2_bb = self._transform_2rdm_mo_to_ao(gamma2_bb, self.Cb)
        gamma1_sf = self._make_mp2_sf_1rdm(gamma1_a, gamma1_b)
        gamma2_sf = self._make_mp2_sf_2rdm(gamma2_aa, gamma2_ab, gamma2_bb)
        lambda2_sf = self._make_mp2_sf_2cumulants(gamma1_sf, gamma2_sf)
        return gamma1_sf, gamma2_sf, lambda2_sf

    def make_2cumulant_sd(self, gamma1=None, gamma2=None, ao_repr=False):
        """
        Spin-resolved MP2 2-cumulants.

        Returns
        -------
        lambda2_aa, lambda2_ab, lambda2_bb
        """

        # build RDMs if not provided
        if gamma1 is None:
            gamma1_a, gamma1_b = self.make_1rdm_sd()
        else:
            gamma1_a, gamma1_b = gamma1

        if gamma2 is None:
            gamma2_aa, gamma2_ab, gamma2_bb = self._make_mp2_2rdm(gamma1_a, gamma1_b)
        else:
            gamma2_aa, gamma2_ab, gamma2_bb = gamma2

        lambda2_aa = make_2cumulant_so(gamma1_a, gamma2_aa)
        lambda2_bb = make_2cumulant_so(gamma1_b, gamma2_bb)
        lambda2_ab = gamma2_ab - np.einsum("pr,qs->pqrs", gamma1_a, gamma1_b)

        if ao_repr:
            lambda2_aa = self._transform_2rdm_mo_to_ao(lambda2_aa, self.Ca)
            lambda2_ab = self._transform_2rdm_mo_to_ao(
                lambda2_ab, self.Ca, self.Cb
            )
            lambda2_bb = self._transform_2rdm_mo_to_ao(lambda2_bb, self.Cb)

        return lambda2_aa, lambda2_ab, lambda2_bb
