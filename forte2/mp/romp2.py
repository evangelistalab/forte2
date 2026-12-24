from dataclasses import dataclass

from .ump2 import UMP2
from forte2.scf import ROHF, rohf_to_uhf


@dataclass
class ROMP2(UMP2):
    """Doubles-only density-fitted MP2 using canonical ROHF spatial orbitals.

    Both spin channels use the eigenvalues of the effective ROHF Fock
    operator. This approximation omits separate semicanonicalization of the
    alpha and beta Fock matrices and the corresponding singles energy.

    Bind the method to an ROHF object, call :meth:`run`, and then request
    optional density matrices with :meth:`make_rdm` or :meth:`make_cumulant`.

    Returns
    -------
    float
        MP2 total energy (E_HF + E_corr).
    """

    def __call__(self, parent_method):
        if not isinstance(parent_method, ROHF):
            raise TypeError("ROMP2 requires an ROHF reference.")
        self._register_parent_method(parent_method)
        return self

    def _reference_label(self) -> str:
        return "ROHF"

    def _startup(self):
        if not self.parent_method.executed:
            self.parent_method.run()

        self._working_reference = rohf_to_uhf(self.parent_method)
        super()._startup(self._working_reference)
