"""Selection must be repeated with coefficients from the current Hamiltonian."""

from types import SimpleNamespace

import numpy as np
import pytest

from forte2 import MOSpace, SelectedCIParams, State
from forte2.lib.det import Determinant
from forte2.sci.sci import _SelectedCISingleStateSolver


@pytest.mark.parametrize("algorithm", ["hbci", "hbci_ref"])
@pytest.mark.parametrize("pt2_every_cycle", [False, True])
@pytest.mark.parametrize("offset", [0.0, 0.3])
@pytest.mark.parametrize("restart", [False, True], ids=["vector", "new-integrals"])
def test_reselect_after_first_solve(algorithm, pt2_every_cycle, offset, restart):
    # With an offset of 0.3 the first two-determinant energy is zero. Shifting
    # the energy origin must leave the selected space unchanged.
    h = np.array([[0.0, -0.3, 0.0], [-0.3, 0.0, 0.5], [0.0, 0.5, 1.0]])
    ints = SimpleNamespace(E=offset, H=h, V=np.zeros((3,) * 4))
    first, second = Determinant("a"), Determinant("0a")
    worker = _SelectedCISingleStateSolver(
        mo_space=MOSpace(nmo=3, active_orbitals=[0, 1, 2]),
        state=State(nel=1, multiplicity=2, ms=0.5),
        ints=ints,
        ci_vector_guess=[(0, {first: 1.0, second: 0.01})],
        sci_params=SelectedCIParams(
            selection_algorithm=algorithm,
            ci_algorithm="exact",
            var_threshold=0.1,
            pt2_threshold=0.0,
            pt2_every_cycle=pt2_every_cycle,
        ),
        die_if_not_converged=True,
    )
    if restart:
        ints.H = np.diag([-1.0, 0.0, 1.0])
        worker.run()
        assert worker.evals[0] == pytest.approx(offset - 1.0)
        ints.H = h

    # The coupling to the third determinant starts below 0.1 and grows to
    # 0.5 / sqrt(2) after diagonalization in the initial two-determinant space.
    worker.run()
    assert worker.evals[0] == pytest.approx(
        offset + np.linalg.eigvalsh(h)[0], abs=1e-12
    )
    assert worker.ndet == worker.evecs.shape[0] == worker.sci_helper.ndets() == 3
