from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np

from .dsrg_base import DSRGBase, DSRGHbar
from .dsrg_common import ZeroTensor
from .rel_dsrg_common import _RelDSRGHelper
from .utils import (
    cas_energy_given_RDMs,
    hermitize_and_antisymmetrize_two_body_dense,
    rotate_active_ints,
)

RelCumulantApproximation = Literal["full", "2p-qdsrg"]


@dataclass
class RelDSRGBase(DSRGBase):
    """
    Base class for the two-component DSRG perturbation theories.

    Operators are dicts of the orbital-space blocks that `_RelDSRGHelper`
    describes. Integrals and amplitudes use the conventions of those kernels:
    a one- or two-body operator H and its amplitudes T = conj(H) * R, with R
    the regularized denominator.

    Subclasses accumulate the active-space Hbar into ``hbar1`` and ``hbar2``
    as half of each contribution, in the conjugated convention the kernels
    return it in. `_build_hbar` takes the Hermitian part, conjugates it and
    de-normal-orders it.
    """

    cumulant_approximation: RelCumulantApproximation = "full"

    def __post_init__(self):
        super().__post_init__()
        self.requires_attrs |= {"two_component": True}
        if self.cumulant_approximation not in get_args(RelCumulantApproximation):
            raise ValueError(
                "cumulant_approximation must be one of "
                f"{', '.join(get_args(RelCumulantApproximation))} for the "
                "two-component DSRG methods."
            )

    def _reference_densities(self):
        """The 1- and 2-RDMs and the 2- and 3-body cumulants of the reference."""
        g1 = self.ci_solver.make_average_rdm(1)
        g2 = self.ci_solver.make_average_rdm(2)
        l2 = self.ci_solver.make_average_cumulant(2)
        if self.cumulant_approximation == "full":
            l3 = self.ci_solver.make_average_cumulant(3)
        else:  # 2p-qdsrg
            l3 = ZeroTensor()
        return g1, g2, l2, l3

    def get_integrals(self):
        """The reference energy, orbital energies and cumulants.

        Subclasses add the Fock and two-body integrals they need.
        """
        self.dsrg_helper = _RelDSRGHelper(self)

        g1, g2, l2, l3 = self._reference_densities()
        # self._C are the reference orbitals. The generalized Fock matrix is
        # always built from them.
        self.semicanonicalizer.semi_canonicalize(g1=g1, C_contig=self._C)
        # Freeze core orbitals by removing them from the semicanonicalized quantities
        # The energy contributions are accounted for in self.E_core_orig
        self._C_semican = self.semicanonicalizer.C_semican[:, self.corr].copy()
        self.fock = self.semicanonicalizer.fock_semican[self.corr, self.corr].copy()
        self.eps = self.semicanonicalizer.eps_semican[self.corr].copy()
        self.delta_actv = self.eps[self.actv][:, None] - self.eps[self.actv][None, :]
        self.Uactv = self.semicanonicalizer.Uactv.copy()

        U = self.Uactv
        cumulants = dict()
        cumulants["gamma1"] = np.einsum("ip,ij,jq->pq", U, g1, U.conj(), optimize=True)
        cumulants["eta1"] = (
            np.eye(cumulants["gamma1"].shape[0], dtype=complex) - cumulants["gamma1"]
        )
        cumulants["lambda2"] = np.einsum(
            "ip,jq,ijkl,kr,ls->pqrs", U, U, l2, U.conj(), U.conj(), optimize=True
        )
        # An omitted cumulant stays omitted under a change of basis.
        if not isinstance(l3, ZeroTensor):
            l3 = np.einsum(
                "ip,jq,kr,ijklmn,ls,mt,nu->pqrstu",
                U, U, U, l3, U.conj(), U.conj(), U.conj(), optimize=True
            )  # fmt: skip
        cumulants["lambda3"] = l3

        ints = dict()
        # <Psi_0 | bare H | Psi_0>, where Psi_0 is the current (possibly relaxed) reference
        ints["E"] = cas_energy_given_RDMs(
            self.E_core_orig, self.H_orig, self.V_orig, g1, g2
        )
        ints["eps"] = {
            "c": self.eps[self.core].copy(),
            "a": self.eps[self.actv].copy(),
            "v": self.eps[self.virt].copy(),
        }

        shift = self._hbar_shift
        if shift is not None:
            # The shift is an operator, so its energy follows the reference. It
            # equals shift.e_dsrg only for the reference the shift was built on.
            ints["E_shift"] = cas_energy_given_RDMs(
                shift.hbar0, shift.hbar1, shift.hbar2, g1, g2
            )

        return ints, cumulants

    def _b_blocks(self, pairs, conj=False):
        """B[Q,p,q] for each space pair xy, with B[yx] the conjugate transpose of B[xy].

        With ``conj``, the coefficients are conjugated first, which conjugates
        every block built from them.
        """
        C = {
            x: self._C_semican[:, sl].conj() if conj else self._C_semican[:, sl]
            for x, sl in (("c", self.core), ("a", self.actv), ("v", self.virt))
        }
        B = dict()
        for x, y in pairs:
            B[x + y] = self.fock_builder.B_tensor_gen_block_spinor(C[x], C[y])
            if y + x not in B:
                B[y + x] = B[x + y].transpose(0, 2, 1).conj()
        return B

    def _v_aaaa(self):
        """The bare antisymmetrized active integrals <uv||xy>."""
        return self.ints["V"]["aaaa"]

    def _build_hbar(self):
        # hbar1/hbar2 are left untouched so this can be called more than once
        _hbar1 = np.conj(self.hbar1 + self.hbar1.T.conj())
        _hbar1 += self.fock[self.actv, self.actv]
        _hbar2 = self.hbar2.copy()
        hermitize_and_antisymmetrize_two_body_dense(_hbar2)
        np.conj(_hbar2, out=_hbar2)
        _hbar2 += self._v_aaaa()

        g1 = self.cumulants["gamma1"]
        # see eq 29 of Ann. Rev. Phys. Chem.
        e_dsrg = self._E_dsrg_bare
        hbar0 = (
            e_dsrg
            - np.einsum("uv,uv->", _hbar1, g1)
            - 0.25 * np.einsum("uvxy,uvxy->", _hbar2, self.cumulants["lambda2"])
            + 0.5 * np.einsum("uvxy,ux,vy->", _hbar2, g1, g1)
        )
        _hbar1 -= np.einsum("uxvy,xy->uv", _hbar2, g1)

        hbar1, hbar2 = rotate_active_ints(_hbar1, _hbar2, self.Uactv)
        # hbar2 is already antisymmetric (<pq||rs>), and the CI solver
        # antisymmetrizes it again, doubling it, hence the 0.5
        hbar2 *= 0.5

        shift = self._hbar_shift
        if shift is not None:
            e_dsrg += self.ints["E_shift"]
            hbar0 += shift.hbar0
            hbar1 += shift.hbar1
            hbar2 += shift.hbar2
        self.hbar = DSRGHbar(e_dsrg, hbar0, hbar1, hbar2)

    def do_reference_relaxation(self):
        self._build_hbar()
        # The integrals are rebuilt for the relaxed reference, so release them
        # before the CI solve rather than holding both sets at once.
        for key in ("F", "F0", "V", "B"):
            self.ints.pop(key, None)

        self.ci_solver.set_ints(self.hbar.hbar0, self.hbar.hbar1, self.hbar.hbar2)
        self.ci_solver.run()
        e_relaxed = self.ci_solver.compute_average_energy()
        self.relax_eigvals = self.ci_solver.evals_flat.copy()
        return e_relaxed
