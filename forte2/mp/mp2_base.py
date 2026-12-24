from dataclasses import dataclass, field
from abc import ABC, abstractmethod
import time

import numpy as np

from forte2.base_classes import Method
from forte2.ci.ci_utils import make_2cumulant_sf, normalize_spin_type
from forte2.helpers import logger


@dataclass
class MP2Base(Method, ABC):
    """Base class for density-fitted MP2 methods. Not meant to be used directly.

    Attributes
    ----------
    parent_method : RHF, ROHF, or UHF
        Reference wavefunction object providing orbitals, orbital energies,
        occupation numbers, and Fock builder.
    C : list[ndarray]
        Molecular orbital coefficient matrices in the AO basis. Restricted
        references contain one matrix; unrestricted references contain one
        matrix per spin.
    nocc : int
        Number of correlated occupied orbitals.
    nvir : int
        Number of correlated virtual orbitals.
    B_iaQ : ndarray
        Density-fitted three-index integrals (ia|Q).
    t2 : ndarray
        MP2 double-excitation amplitudes.
    E_corr : float
        MP2 correlation energy.
    E_total : float
        Total energy (E_reference + E_corr).
    E : float
        Alias for ``E_total`` used by the standard :class:`Method` interface.
    executed : bool
        Whether the MP2 calculation has been executed.

    Notes
    -----
    RMP2 stores one set of density-fitting factors and, when requested, one
    doubles tensor. UMP2 and the ROHF doubles approximation use separate
    alpha and beta factors and three spin blocks for the doubles amplitudes.
    """

    store_t2: bool = False
    _spin_free_in_ao = False

    executed: bool = field(default=False, init=False)

    def __post_init__(self):
        self.requires = {"system", "mos", "eps"}
        self.requires_attrs.update({"two_component": False})
        # MP2 does not currently expose orbital energies in the standard
        # spin-blocked representation expected by downstream Method objects.
        self.provides = {"system", "mos"}

    @abstractmethod
    def __call__(self, parent_method): ...

    def make_rdm(self, order: int, spin_type: str, *, ao_repr: bool | None = None):
        """Return the unrelaxed one- or two-particle MP2 RDM after :meth:`run`.

        RMP2 supports spin-free (``"sf"``) tensors in the MO basis by default.
        ROMP2 and UMP2 support spin-dependent (``"sd"``) blocks in their own
        MO bases, ordered (a, b) or (aa, ab, bb). Pass ``ao_repr=True`` for AO
        blocks. Spin-free ROMP2 and UMP2 tensors use the common AO basis.
        """
        if order not in (1, 2):
            raise ValueError(f"MP2 RDM order must be 1 or 2, got {order}.")
        return self._request_density("1rdm" if order == 1 else "2rdm", spin_type, ao_repr)

    def make_cumulant(self, order: int, spin_type: str, *, ao_repr: bool | None = None):
        """Return the two-particle cumulant in the representation of :meth:`make_rdm`."""
        if order != 2:
            raise ValueError(f"MP2 cumulant order must be 2, got {order}.")
        return self._request_density("2cumulant", spin_type, ao_repr)

    def _request_density(self, quantity, spin_type, ao_repr):
        spin_type = normalize_spin_type(spin_type.lower())
        builder = getattr(self, f"make_{quantity}_{spin_type}", None)
        if spin_type not in ("sd", "sf") or builder is None:
            raise ValueError(f"{type(self).__name__} does not support spin_type={spin_type!r}.")
        if not self.executed:
            raise RuntimeError("Run MP2 before requesting density matrices or cumulants.")
        if spin_type == "sf" and self._spin_free_in_ao:
            if ao_repr is not None and not ao_repr:
                raise ValueError(
                    "Use the common AO basis for spin-free ROMP2 and UMP2 densities."
                )
            return builder()
        return builder(ao_repr=ao_repr)

    @abstractmethod
    def make_1rdm(self): ...

    @abstractmethod
    def make_2rdm(self, gamma1=None): ...

    @abstractmethod
    def make_2cumulant(self, gamma1=None, gamma2=None): ...

    @abstractmethod
    def make_cumulants(self): ...

    @abstractmethod
    def energy_given_rdms(self, Ecore, H, V, gamma1, gamma2): ...

    def run(self):
        t0 = time.monotonic()

        self._startup()

        self.B_iaQ = self._build_df_iaQ()

        self.t2, self.E_corr = self._build_t2_all(self.B_iaQ)

        self.E_total = self.parent_method.E + self.E_corr
        self.E = self.E_total

        self.executed = True
        self._log_completion(time.monotonic() - t0, self._t2_norm())
        return self.E_total

    def _log_completion(self, elapsed: float, t2_norm: float | None):
        logger.log_info1(f"{self._reference_label()}-MP2 calculation completed.")
        logger.log_info1(f"E(corr) = {self.E_corr:.13f} Eh")
        logger.log_info1(f"E(total) = {self.E_total:.13f} Eh")
        if t2_norm is None:
            logger.log_info1("||t2|| = not stored")
        else:
            logger.log_info1(f"||t2|| = {t2_norm}")
        logger.log_info1(f"Time = {elapsed:.3f} s")

    def _reference_label(self) -> str:
        return "MP2"

    def _t2_norm(self):
        if getattr(self, "t2", None) is None:
            return None
        return np.linalg.norm(self.t2)

    _make_mp2_sf_2cumulants = staticmethod(make_2cumulant_sf)

    @staticmethod
    def _transform_1rdm_mo_to_ao(gamma1, C):
        """Transform the creation and annihilation indices of ⟨p† q⟩."""
        return np.einsum("ij,pi,qj->pq", gamma1, C.conj(), C, optimize=True)

    @staticmethod
    def _transform_2rdm_mo_to_ao(gamma2, C_left, C_right=None):
        """Transform ⟨p† q† s r⟩, using each particle's own MO coefficients."""
        if C_right is None:
            C_right = C_left
        return np.einsum(
            "ijkl,pi,qj,rk,sl->pqrs",
            gamma2, C_left.conj(), C_right.conj(), C_left, C_right,
            optimize=True,
        )

    def _safe_divide(self, num, denom, out=None, tiny=1e-12, label="MP2 denom"):
        mask = np.abs(denom) < tiny
        n_bad = np.count_nonzero(mask)
        if n_bad:
            logger.log_warning(f"{label}: {n_bad} / {denom.size} elements < {tiny:g}")
        if out is None:
            return np.divide(num, np.where(mask, np.inf, denom))
        else:
            return np.divide(num, np.where(mask, np.inf, denom), out=out)

    @abstractmethod
    def _build_df_iaQ(self): ...

    @abstractmethod
    def _startup(self, reference=None):
        if reference is None:
            reference = self.parent_method
        if not reference.executed:
            reference.run()

        self.system = reference.system
        self.mos = reference.mos.copy()
        self.C = self.mos.C
        self.fock_builder = self.system.fock_builder

    @abstractmethod
    def _build_t2_all(self, B): ...
