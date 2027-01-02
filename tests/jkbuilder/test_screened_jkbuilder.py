import numpy as np
import pytest

from forte2 import RHF, System, integrals
from forte2.helpers.comparisons import approx_abs
from forte2.jkbuilder import FockBuilder, FockBuilderScreened

WATER = """
O 0.000  0.000 0.000
H 0.000  0.757 0.587
H 0.000 -0.757 0.587
"""
# The same molecule 10 angstrom away, close enough to interact, too far to overlap
DIMER = WATER + """
O 10.000  0.000 0.000
H 10.000  0.757 0.587
H 10.000 -0.757 0.587
"""


def _system(xyz=DIMER, **options):
    return System(
        xyz=xyz,
        basis_set="cc-pvdz",
        auxiliary_basis_set="cc-pvtz-jkfit",
        **options,
    )


def _random(shape, cmplx=False):
    rng = np.random.default_rng(0)
    C = rng.standard_normal(shape)
    return C + 1j * rng.standard_normal(shape) if cmplx else C


@pytest.mark.parametrize("backend", ["libint2", "libcint"])
@pytest.mark.parametrize("df_ortho_rtol", [None, 1e-8])
@pytest.mark.parametrize("cmplx", [False, True])
def test_screened_matches_dense(backend, df_ortho_rtol, cmplx):
    """Every method agrees with the dense builder, with and without dropped pairs."""
    if backend == "libcint":
        if not integrals.LIBCINT_AVAILABLE:
            pytest.skip("Libcint is not available")
    system = _system(df_ortho_rtol=df_ortho_rtol, integral_backend=backend)
    n = system.nbf
    dense = FockBuilder(system)
    C = _random((n, 9), cmplx)
    C1, C2 = C[:, :4], C[:, 2:]
    g1 = np.diag(np.linspace(0.1, 1.9, 9))

    def results(builder):
        yield from builder.build_JK([C.real, C2.real])
        yield builder.build_generalized_fock(C1.real, C.real, g1, hcore=np.eye(n))
        yield builder.B_tensor_gen_block(C1, C2)
        yield builder.B_tensor_gen_block(C2, C1)
        yield builder.two_electron_integrals_gen_block(C1, C2, C2, C1)
        yield builder.two_electron_integrals_block(C1)
        yield builder.build_metric_inverted_density_contraction(C @ C.conj().T)
        yield builder.build_metric_inverted_mo_block((C1, C1), (C2[:, :4], C1))

    expected = list(results(dense))
    for tol, all_pairs in ((0.0, True), (1e-10, False)):
        screened = FockBuilderScreened(system, tol)
        assert (screened.npairs == n * (n + 1) // 2) == all_pairs
        for actual, reference in zip(results(screened), expected, strict=True):
            for x, y in zip(actual, reference, strict=True):
                assert x == approx_abs(y, 1e-7)


def test_screened_matches_dense_two_component():
    system = _system()
    system.two_component = True
    n = system.nbf
    dense, screened = FockBuilder(system), FockBuilderScreened(system, 1e-10)
    C = _random((2 * n, 6), cmplx=True)
    for x, y in zip(screened.build_JK([C]), dense.build_JK([C]), strict=True):
        assert x[0] == approx_abs(y[0], 1e-7)
    C1, C2 = C[:, :2], C[:, 1:]
    assert screened.B_tensor_gen_block_spinor(C1, C2) == approx_abs(
        dense.B_tensor_gen_block_spinor(C1, C2), 1e-8
    )
    assert screened.two_electron_integrals_block_spinor(C1) == approx_abs(
        dense.two_electron_integrals_block_spinor(C1), 1e-7
    )


def test_exchange_in_batches(monkeypatch):
    """The exchange matrix does not depend on the size of its buffer."""
    system = _system()
    builder = FockBuilderScreened(system)
    C = _random((system.nbf, 7))
    expected = builder.build_K([C])[0]
    monkeypatch.setattr(
        "forte2.jkbuilder.screened_jkbuilder._JK_BUFFER",
        8 * system.nbf * system.naux * 3,
    )
    assert builder.build_K([C])[0] == approx_abs(expected, 1e-9)


def test_half_transform_in_parallel(monkeypatch):
    """The half transform gives the same result in several threads."""
    system = _system()
    builder = FockBuilderScreened(system)
    C = _random((system.nbf, 7))
    expected = builder.build_K([C])[0]
    monkeypatch.setenv("FORTE_NUM_THREADS_OVERRIDE", "4")
    monkeypatch.setattr("forte2.jkbuilder.screened_jkbuilder._PARALLEL_SIZE", 0)
    assert builder.build_K([C])[0] == approx_abs(expected, 1e-10)


def test_active_integrals_in_one_pass(monkeypatch):
    """Integrals with two equal orbital sets pass over the AO integrals once."""
    system = _system()
    builder = FockBuilderScreened(system)
    C, A = _random((system.nbf, 9)), _random((system.nbf, 2))
    expected = builder.two_electron_integrals_gen_block(C, A, A, A.copy())
    passes = []
    transform = builder._half_transform
    monkeypatch.setattr(
        builder, "_half_transform", lambda *x: passes.append(1) or transform(*x)
    )
    V = builder.two_electron_integrals_gen_block(C, A, A, A)
    assert V == approx_abs(expected, 1e-10)
    assert len(passes) == 1


def test_dropped_pairs():
    """A shell pair is stored exactly if one of its products reaches the cutoff."""
    system = _system()
    tol = 1e-3
    screened = FockBuilderScreened(system, tol)
    stored = np.zeros((system.nbf, system.nbf), dtype=bool)
    for m, (n, _) in enumerate(screened._partners if screened.npairs else []):
        stored[m, n] = True

    norm = np.linalg.norm(FockBuilder(system).B_Pmn, axis=0)
    off = system.basis.shell_offsets
    for i0, i1 in zip(off[:-1], off[1:]):
        for j0, j1 in zip(off[:-1], off[1:]):
            keep = norm[i0:i1, j0:j1].max() >= tol
            assert np.all(stored[i0:i1, j0:j1] == keep)


def test_local_fit():
    """Fitting with the atoms of one molecule gives the B tensor of that molecule."""
    dimer, monomer = _system(), _system(WATER)
    n = monomer.nbf
    C1, C2 = _random((n, 3)), _random((n, 5))[:, ::-1]
    builder = FockBuilderScreened(dimer)
    expected = FockBuilder(monomer).B_tensor_gen_block(C1, C2)

    for atoms, where in (([0, 1, 2], slice(0, n)), ([5, 3, 4], slice(n, None))):
        D1, D2 = np.zeros((2 * n, 3)), np.zeros((2 * n, 5))
        D1[where], D2[where] = C1, C2
        assert builder.B_tensor_local_fit(D1, D2, atoms) == approx_abs(expected, 1e-8)

    # with all atoms, this is the usual B tensor, also after changing the storage
    B = builder.B_tensor_gen_block(D1, D2)
    assert builder.B_tensor_local_fit(D1, D2, range(6)) == approx_abs(B, 1e-9)
    assert builder.B_tensor_gen_block(D1, D2) == approx_abs(B, 1e-9)

    with pytest.raises(ValueError, match="at least one atom"):
        builder.B_tensor_local_fit(D1, D2, [])


def test_contract_auxiliary():
    """The contraction of the B tensor over its auxiliary index."""
    system = _system()
    builder = FockBuilderScreened(system)
    C1, C2 = _random((system.nbf, 3)), _random((system.nbf, 4))[::-1]
    X = _random((system.naux, 2))
    expected = np.einsum("Qk,Qij->kij", X, builder.B_tensor_gen_block(C1, C2))
    assert builder.contract_auxiliary(X, C1, C2) == approx_abs(expected, 1e-8)


def test_interrupted_conversion(monkeypatch):
    """Integrals that were converted only in part are computed again."""
    builder = FockBuilderScreened(_system())
    C = _random((builder.nbf, 3))
    expected = builder.B_tensor_gen_block(C, C)
    monkeypatch.setattr(
        "forte2.jkbuilder.screened_jkbuilder._TRANSFORM_BUFFER",
        8 * builder.naux * (builder.npairs // 3),
    )
    unfit, calls = builder._unfit, []

    def interrupt(rows):
        if calls:
            raise KeyboardInterrupt
        calls.append(unfit(rows))

    monkeypatch.setattr(builder, "_unfit", interrupt)
    with pytest.raises(KeyboardInterrupt):
        builder.prepare(fitted=False)
    assert builder.B_tensor_gen_block(C, C) == approx_abs(expected, 1e-9)


def test_screened_rhf(tmp_path):
    """The screened RHF energy and gradient, and copies of the system."""
    dense = RHF(charge=0, e_tol=1e-10)(_system())
    dense.run()
    gradient = dense.gradient()
    system = _system(df_screening_tol=1e-6)
    system.save(tmp_path / "system")
    for copy in (
        system,
        System.load(tmp_path / "system"),
        system.with_geometry(system.atomic_positions),
    ):
        assert isinstance(copy.fock_builder, FockBuilderScreened)
        assert copy.fock_builder.screening_tol == 1e-6
        rhf = RHF(charge=0, e_tol=1e-10)(copy)
        rhf.run()
        assert rhf.E == approx_abs(dense.E, 1e-6)
        assert rhf.gradient() == approx_abs(gradient, 1e-5)
    n = system.nbf
    assert system.fock_builder.npairs < 0.6 * n * (n + 1) / 2


def test_screened_invalid_input():
    with pytest.raises(ValueError, match="non-negative"):
        _system(df_screening_tol=-1.0)
    with pytest.raises(ValueError, match="cannot be used together"):
        _system(df_screening_tol=1e-6, jk_mem_thres_mb=100)
    with pytest.raises(ValueError, match="auxiliary basis"):
        System(xyz=WATER, basis_set="cc-pvdz", df_screening_tol=1e-6)
    with pytest.raises(ValueError, match="auxiliary basis"):
        _system(df_screening_tol=1e-6, cholesky_tei=True)
    builder = _system(df_screening_tol=1e-6, df_ortho_rtol=1e-8).fock_builder
    with pytest.raises(NotImplementedError, match="df_ortho_rtol"):
        builder.B_tensor_local_fit(np.eye(48), np.eye(48), [0])
    with pytest.raises(AttributeError, match="full B tensor"):
        builder.B_Pmn
