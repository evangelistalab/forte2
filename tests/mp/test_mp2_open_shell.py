import numpy as np
import pytest

from forte2.mp import UMP2


@pytest.mark.parametrize("na, nb", [(3, 2), (2, 0)])
def test_ump2_1rdm_streams_amplitudes(na, nb, monkeypatch):
    # Unequal spin spaces exercise both orientations of the mixed-spin amplitudes.
    rng = np.random.default_rng(42)
    nmo, naux = 6, 8
    mp2 = UMP2()
    mp2.nmo, mp2.naocc, mp2.nbocc = nmo, na, nb
    mp2.navir, mp2.nbvir = nmo - na, nmo - nb
    mp2.eps_a = np.arange(nmo) * 0.8
    mp2.eps_b = np.arange(nmo) * 1.2
    mp2.B_iaQ = tuple(rng.normal(size=(n, nmo - n, naux)) for n in (na, nb))
    aa, bb, ab, E_stored = mp2._build_t2_all(mp2.B_iaQ, store_t2=True)
    mp2.t2_a, mp2.t2_b, mp2.t2_ab, E_streamed = mp2._build_t2_all(mp2.B_iaQ)
    assert (mp2.t2_a, mp2.t2_b, mp2.t2_ab) == (None, None, None)
    assert E_streamed == pytest.approx(E_stored)

    def reject_full_amplitudes(*args, **kwargs):
        pytest.fail("An unstored 1-RDM requested the full amplitude tensors")

    monkeypatch.setattr(mp2, "_build_t2_all", reject_full_amplitudes)
    ga, gb = mp2.make_1rdm_sd()
    expected_a = np.zeros_like(ga)
    expected_b = np.zeros_like(gb)
    for g, n, same_spin in ((expected_a, na, aa), (expected_b, nb, bb)):
        g[:n, :n] = np.eye(n) - 0.5 * np.einsum("imef,jmef->ij", same_spin, same_spin)
        g[n:, n:] = 0.5 * np.einsum("mnae,mnbe->ab", same_spin, same_spin)
    expected_a[:na, :na] -= np.einsum("iMef,jMef->ij", ab, ab)
    expected_b[:nb, :nb] -= np.einsum("mIef,mJef->IJ", ab, ab)
    expected_a[na:, na:] += np.einsum("mNae,mNbe->ab", ab, ab)
    expected_b[nb:, nb:] += np.einsum("mNea,mNeb->ab", ab, ab)
    np.testing.assert_allclose(ga, expected_a, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(gb, expected_b, rtol=1e-13, atol=1e-13)
