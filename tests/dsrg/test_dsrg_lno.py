import numpy as np
import pytest

from forte2 import AVAS, CI, CISolver, MCOptimizer, RHF, State, System
from forte2.base_classes.rebuild import rebind_method_chain, rebuild_method_chain
from forte2.dsrg import DSRG_FNO, DSRG_MRPT2, DSRG_MRPT3, LNO_DSRG_MRPT3
from forte2.dsrg import lno_orbitals
from forte2.dsrg.lno_cluster import _compress_auxiliary, _reduce_pairs
from forte2.dsrg.lno_orbitals import _full_space_densities
from forte2.helpers import parallel
from forte2.helpers.comparisons import approx, approx_abs, approx_vtight
from forte2.jkbuilder.jkbuilder import FockBuilderOTF

N2_XYZ = "N 0.0 0.0 0.000\nN 0.0 0.0 2.074"

# CH2O with a stretched C=O bond
CH2O_XYZ = """
O  0.000  0.000  1.350
C  0.000  0.000  0.000
H  0.000  0.940 -0.590
H  0.000 -0.940 -0.590
"""

# these reproduce DSRG-MRPT3
NO_CUTOFFS = dict(
    core_cutoff=0,
    virtual_cutoff=0,
    auxiliary_cutoff=0,
    fitting_cutoff=0,
    ladder_cutoff=0,
)


def _n2_reference(symmetry=False, states=None, nroots=1):
    system = System(
        xyz=N2_XYZ,
        basis_set="cc-pVDZ",
        auxiliary_basis_set="cc-pVTZ-JKFIT",
        minao_basis_set="cc-pvtz-minao",
        unit="bohr",
        symmetry=symmetry,
    )
    rhf = RHF(charge=0, e_tol=1e-12)(system)
    ci_solver = CISolver(
        states=states or State(nel=14, multiplicity=1, ms=0.0),
        nroots=nroots,
        core_orbitals=4,
        active_orbitals=6,
    )
    return MCOptimizer(ci_solver, e_tol=1e-10, g_tol=1e-8)(rhf)


def _ch2o_reference(**system_options):
    system = System(
        xyz=CH2O_XYZ,
        basis_set="cc-pVDZ",
        auxiliary_basis_set="cc-pVTZ-JKFIT",
        minao_basis_set="cc-pvtz-minao",
        symmetry=False,
        **system_options,
    )
    rhf = RHF(charge=0, e_tol=1e-12)(system)
    ci_solver = CISolver(
        states=State(nel=16, multiplicity=1, ms=0.0),
        core_orbitals=6,
        active_orbitals=4,
    )
    return MCOptimizer(ci_solver, e_tol=1e-10, g_tol=1e-7)(rhf)


@pytest.mark.parametrize("cumulants", ["full", "2p-qdsrg", "1-qdsrg"])
def test_lno_mrpt3_untruncated(cumulants):
    """Zero cutoffs reproduce DSRG-MRPT3, state-averaged over spins."""
    states = [
        State(nel=14, multiplicity=1, ms=0.0),
        State(nel=14, multiplicity=3, ms=0.0),
    ]
    mc = _n2_reference(states=states, nroots=[1, 1])
    options = dict(
        flow_param=1.0, frozen_core_orbitals=2, cumulant_approximation=cumulants
    )
    pt3 = DSRG_MRPT3(**options)(mc)
    pt3.run()
    lno = LNO_DSRG_MRPT3(**NO_CUTOFFS, **options)(mc)
    lno.run()

    assert lno.E == approx(pt3.E)
    assert sum(c.e_pt2 for c in lno.clusters) == approx(pt3.e_dsrg_mrpt2)
    assert len(lno.clusters) == 3
    assert all((c.ncore, c.nvirt) == (2, 18) for c in lno.clusters)


def test_lno_mrpt3_truncation():
    """The error falls with the cutoffs, and the PT2 energy isn't truncated."""
    mc = _ch2o_reference()
    pt3 = DSRG_MRPT3(flow_param=0.5, frozen_core_orbitals=2)(mc)
    pt3.run()
    pt2 = DSRG_MRPT2(flow_param=0.5, frozen_core_orbitals=2)(mc)
    pt2.run()

    errors, sizes = [], []
    for core_cutoff, virtual_cutoff in ((1e-3, 1e-4), (1e-4, 1e-5), (1e-5, 1e-6)):
        lno = LNO_DSRG_MRPT3(
            flow_param=0.5,
            frozen_core_orbitals=2,
            core_cutoff=core_cutoff,
            virtual_cutoff=virtual_cutoff,
        )(mc)
        lno.run()
        assert lno.E_pt2 == approx(pt2.E)
        errors.append(abs(lno.E - pt3.E))
        sizes.append(sum(c.nvirt for c in lno.clusters))
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 1e-4
    assert sizes[0] < sizes[1] < sizes[2]


def _assert_same_relaxation(lno, pt3):
    assert lno.converged == pt3.converged
    assert lno.relax_energies == approx(pt3.relax_energies)
    assert lno.E_relaxed_ref == approx(pt3.E_relaxed_ref)
    assert lno.relax_eigvals == approx(pt3.relax_eigvals)
    # After the first relaxation, the CI convergence limits how well the references,
    # and with them the effective Hamiltonians, of two calculations agree.
    if lno.relax_reference == "once":
        assert lno.hbar.hbar0 == approx_abs(pt3.hbar.hbar0, 1e-10)
        assert lno.hbar.hbar1 == approx_abs(pt3.hbar.hbar1, 1e-10)
        assert lno.hbar.hbar2 == approx_abs(pt3.hbar.hbar2, 1e-10)


@pytest.mark.parametrize("relax", ["once", "twice", "iterate"])
def test_lno_relaxation_untruncated(relax):
    """Zero cutoffs reproduce every step of the DSRG-MRPT3 relaxation."""
    options = dict(flow_param=1.0, frozen_core_orbitals=2, relax_reference=relax)
    mc = _ch2o_reference()
    pt3 = DSRG_MRPT3(**options)(mc)
    pt3.run()
    lno = LNO_DSRG_MRPT3(**NO_CUTOFFS, **options)(mc)
    lno.run()
    _assert_same_relaxation(lno, pt3)


@pytest.mark.parametrize("relax", ["once", "twice"])
@pytest.mark.parametrize("cumulants", ["full", "2p-qdsrg", "2-qdsrg"])
def test_lno_relaxation_untruncated_sa(cumulants, relax):
    """The same, state-averaged over spins with degenerate active orbitals."""
    states = [
        State(nel=14, multiplicity=1, ms=0.0),
        State(nel=14, multiplicity=3, ms=0.0),
    ]
    mc = _n2_reference(states=states, nroots=[2, 1])
    options = dict(
        flow_param=1.0,
        frozen_core_orbitals=2,
        relax_reference=relax,
        cumulant_approximation=cumulants,
    )
    pt3 = DSRG_MRPT3(**options)(mc)
    pt3.run()
    lno = LNO_DSRG_MRPT3(**NO_CUTOFFS, **options)(mc)
    lno.run()
    _assert_same_relaxation(lno, pt3)


def test_lno_relaxation_truncated():
    """Truncated clusters keep their orbitals, so the relaxation converges."""
    options = dict(
        flow_param=0.5,
        frozen_core_orbitals=2,
        relax_reference="iterate",
        relax_maxiter=15,
        relax_tol=1e-9,
    )
    mc = _ch2o_reference()
    pt3 = DSRG_MRPT3(**options)(mc)
    pt3.run()

    errors = []
    for core_cutoff, virtual_cutoff in ((1e-4, 1e-5), (1e-5, 1e-6)):
        lno = LNO_DSRG_MRPT3(
            core_cutoff=core_cutoff, virtual_cutoff=virtual_cutoff, **options
        )(mc)
        lno.run()
        assert lno.converged
        assert lno.E_dsrg == approx_vtight(lno.E_relaxed_ref)
        hbar1, hbar2 = lno.hbar.hbar1, lno.hbar.hbar2
        assert hbar1 == approx_vtight(hbar1.T)
        assert hbar2 == approx_vtight(hbar2.transpose(2, 3, 0, 1))
        assert hbar2 == approx_vtight(hbar2.transpose(1, 0, 3, 2))
        errors.append(abs(lno.E_relaxed_ref - pt3.E_relaxed_ref))
    assert errors[0] > errors[1]
    assert errors[1] < 1e-4

    # a second run starts over from the unrelaxed reference
    energies, sizes = lno.relax_energies, [c.nvirt for c in lno.clusters]
    lno.run()
    assert lno.relax_energies == approx_vtight(energies)
    assert [c.nvirt for c in lno.clusters] == sizes


def test_lno_auxiliary_cutoff():
    """The default auxiliary cutoff drops many functions but changes little."""
    mc = _ch2o_reference()
    options = dict(frozen_core_orbitals=2, relax_reference="once")
    full = LNO_DSRG_MRPT3(auxiliary_cutoff=0, **options)(mc)
    full.run()
    lno = LNO_DSRG_MRPT3(**options)(mc)
    lno.run()
    assert all(c.naux == mc.system.naux for c in full.clusters)
    assert all(c.naux < 0.8 * mc.system.naux for c in lno.clusters)
    assert lno.E_dsrg == approx_abs(full.E_dsrg, 1e-5)
    assert lno.E_relaxed_ref == approx_abs(full.E_relaxed_ref, 1e-5)


def test_compress_auxiliary():
    """The kept functions give the best approximation of their rank."""
    rng = np.random.default_rng(0)
    n, naux = 9, 60
    B = rng.normal(size=(naux, n, n)) * 0.7 ** np.arange(naux)[:, None, None]
    B = np.tensordot(np.linalg.qr(rng.normal(size=(naux, naux)))[0], B, axes=1)
    B += B.transpose(0, 2, 1)
    eigs = np.linalg.eigvalsh(np.einsum("Ppq,Qpq->PQ", B, B))[::-1]
    V = np.einsum("Qpq,Qrs->pqrs", B, B)

    for nkeep in (10, 30):
        cutoff = np.sqrt(eigs[nkeep - 1] * eigs[nkeep])
        B_small = _compress_auxiliary(B, cutoff)
        assert B_small.shape == (nkeep, n, n)
        error = V - np.einsum("Qpq,Qrs->pqrs", B_small, B_small)
        assert np.linalg.norm(error) == approx(np.linalg.norm(eigs[nkeep:]))
    assert _compress_auxiliary(B, 1e10).shape == (1, n, n)


def test_full_space_densities():
    """The streamed densities match those of the full amplitude tensors."""
    mc = _ch2o_reference()
    mc.run()
    pt2 = DSRG_MRPT2(flow_param=0.5, frozen_core_orbitals=2)(mc)
    pt2._startup()
    nc, na, nv = pt2.ncore, pt2.nact, pt2.nvirt
    U = np.linalg.qr(np.random.default_rng(0).normal(size=(nc, nc)))[0]
    densities = _full_space_densities(pt2, U)

    # T2[ijab] with i, j in core + active and a, b in active + virtual
    C, eps = pt2._C_semican, pt2.eps
    hole, part = np.r_[0 : nc + na], np.r_[nc : nc + na + nv]
    B = pt2.fock_builder.B_tensor_gen_block(C[:, hole].copy(), C[:, part].copy())
    V = np.einsum("Qia,Qjb->ijab", B, B, optimize=True)
    d = (
        eps[hole][:, None, None, None]
        + eps[hole][:, None, None]
        - eps[part][:, None]
        - eps[part]
    )
    small = np.abs(d) < 1e-6
    T = V * np.where(small, 0.5 * d, -np.expm1(-0.5 * d**2) / np.where(small, 1, d))

    # both core indices localized, and only the ccvv, cavv, and ccav amplitudes
    U_hole = np.eye(nc + na)
    U_hole[:nc, :nc] = U
    T = np.einsum("mi,nj,mnab->ijab", U_hole, U_hole, T, optimize=True)[:nc]
    T[:, :, :na, :na] = 0
    T[:, nc:, :na] = 0
    T[:, nc:, :, :na] = 0

    # A target's virtual density counts both particle indices, its core density
    # only its partner's.
    T_v = T[:, :, :, na:]
    D_virt = 2 * np.einsum("ijca,ijcb->iab", T_v, T_v, optimize=True)
    T_v = T[:, :, na:, :]
    D_virt += 2 * np.einsum("ijac,ijbc->iab", T_v, T_v, optimize=True)
    T_c = T[:, :nc]
    D_core = 2 * np.einsum("ijab,ikab->ijk", T_c, T_c, optimize=True)
    T_a = T[:, nc:]
    D_active = 2 * np.einsum("iuab,juab->ij", T_a, T_a, optimize=True)

    assert len(densities) == nc
    for i, density in enumerate(densities):
        partners = density.partners
        assert partners[0] == i and sorted(partners) == list(range(nc))
        assert density.D_virt == approx_abs(D_virt[i], 1e-10)
        expected = D_core[i][np.ix_(partners, partners)]
        assert density.D_core == approx_abs(expected, 1e-10)
        assert density.D_active_row == approx_abs(D_active[i, partners], 1e-10)


def _needs_parallel_clusters():
    if not parallel.can_limit_blas():
        pytest.skip("The threads of BLAS cannot be limited")


@pytest.mark.parametrize("on_the_fly", [False, True])
def test_lno_parallel_clusters(monkeypatch, on_the_fly):
    """Clusters solved at the same time give the same energies as one by one."""
    _needs_parallel_clusters()
    # too little memory for the B tensor makes the builder reuse scratch buffers
    mc = _ch2o_reference(**({"jk_mem_thres_mb": 2} if on_the_fly else {}))
    mc.run()
    assert isinstance(mc.system.fock_builder, FockBuilderOTF) == on_the_fly

    energies = []
    for nthreads in (1, 4):
        monkeypatch.setenv("FORTE_NUM_THREADS_OVERRIDE", str(nthreads))
        assert parallel.num_workers(5) == nthreads
        lno = LNO_DSRG_MRPT3(
            frozen_core_orbitals=2, core_cutoff=1e-4, virtual_cutoff=1e-5
        )(mc)
        lno.run()
        assert [c.target for c in lno.clusters] == [0, 1, 2, 3, None]
        energies.append([(c.e_pt2, c.e_pt3) for c in lno.clusters])
    assert np.array(energies[1]) == approx_vtight(np.array(energies[0]))


def test_lno_restores_blas_threads(monkeypatch):
    """The clusters limit the threads of BLAS, but only while they run."""
    _needs_parallel_clusters()
    from threadpoolctl import threadpool_info, threadpool_limits

    def blas_threads():
        return [x["num_threads"] for x in threadpool_info() if x["user_api"] == "blas"]

    monkeypatch.setenv("FORTE_NUM_THREADS_OVERRIDE", "2")
    with threadpool_limits(2, user_api="blas"):
        before = blas_threads()
        LNO_DSRG_MRPT3(frozen_core_orbitals=2)(_n2_reference()).run()
        assert blas_threads() == before


def test_lno_cluster_failure(monkeypatch):
    """An error in one cluster reaches the caller."""
    _needs_parallel_clusters()
    monkeypatch.setenv("FORTE_NUM_THREADS_OVERRIDE", "4")
    solve = LNO_DSRG_MRPT3._solve_cluster

    def fail_for_one(self, shared, space, form_hbar):
        if space.target == 1:
            raise RuntimeError("cluster failed")
        return solve(self, shared, space, form_hbar)

    monkeypatch.setattr(LNO_DSRG_MRPT3, "_solve_cluster", fail_for_one)
    lno = LNO_DSRG_MRPT3(frozen_core_orbitals=2)(_n2_reference())
    with pytest.raises(RuntimeError, match="cluster failed"):
        lno.run()
    assert not lno.executed


def test_lno_local_fitting(monkeypatch):
    """Screened integrals, fitted with all atoms or with nearby ones."""
    options = dict(frozen_core_orbitals=2, relax_reference="twice")
    reference = LNO_DSRG_MRPT3(**options)(_ch2o_reference())
    reference.run()
    mc = _ch2o_reference(df_screening_tol=0.0)

    # a cutoff that keeps all atoms, on several threads
    monkeypatch.setenv("FORTE_NUM_THREADS_OVERRIDE", "4")
    lno = LNO_DSRG_MRPT3(fitting_cutoff=1e-14, **options)(mc)
    lno.run()
    assert np.array(lno.relax_energies) == approx(np.array(reference.relax_energies))

    # Leaving out atoms changes the clusters, but not the full-space DSRG-MRPT2.
    lno = LNO_DSRG_MRPT3(fitting_cutoff=0.9, frozen_core_orbitals=2)(mc)
    lno.run()
    first = LNO_DSRG_MRPT3(frozen_core_orbitals=2)(mc)
    first.run()
    assert lno.E_pt2 == approx(first.E_pt2)
    assert 1e-7 < abs(lno.E - first.E) < 1e-3


def test_reduce_pairs():
    """The combinations reproduce the sum over pairs within the cutoff."""
    rng = np.random.default_rng(0)
    # weights of three combinations of ten pairs, and small ones of all pairs
    W = np.tensordot(rng.normal(size=(10, 3)), rng.normal(size=(3, 6, 6)), axes=1)
    W += 1e-6 * rng.normal(size=W.shape)
    T = rng.normal(size=(10, 6, 6))
    expected = np.einsum("Pab,Pcd->abcd", W, T)

    w, t = _reduce_pairs(W, T, 1e-12)
    assert len(w) == len(t) == 10
    assert np.einsum("Pab,Pcd->abcd", w, t) == approx_abs(expected, 1e-8)

    w, t = _reduce_pairs(W, T, 1e-2)
    assert len(w) == len(t) == 3
    assert np.einsum("Pab,Pcd->abcd", w, t) == approx_abs(expected, 1e-2)

    assert len(_reduce_pairs(W, 0 * T, 1e-12)[0]) == 0


@pytest.mark.parametrize("cumulants", ["full", "1-qdsrg"])
def test_lno_reduced_ladder(cumulants):
    """The reduced ladder gives the energy and Hbar of the ladder of every pair."""
    options = dict(NO_CUTOFFS, relax_reference="once", cumulant_approximation=cumulants)
    mc = _ch2o_reference()

    def run(**changes):
        lno = LNO_DSRG_MRPT3(**{**options, **changes})(mc)
        lno.run()
        return lno

    expected = run()
    lno = run(ladder_cutoff=1e-12)
    assert [c.e_pt3 for c in lno.clusters] == approx_abs(
        [c.e_pt3 for c in expected.clusters], 1e-9
    )
    assert np.array(lno.relax_energies) == approx(np.array(expected.relax_energies))
    # the ladder does not enter these at all
    assert lno.hbar1 == approx_abs(expected.hbar1, 1e-12)
    assert lno.hbar2 == approx_abs(expected.hbar2, 1e-12)

    # the default, and a cutoff large enough to matter
    default = LNO_DSRG_MRPT3().ladder_cutoff
    errors = [abs(run(ladder_cutoff=x).E - expected.E) for x in (default, 1e-2)]
    # the cutoff applies to two sets of combinations per cluster
    assert errors[0] < 1e-7 < errors[1] < 2 * len(lno.clusters) * 1e-2


def test_lno_reduced_ladder_without_relaxation():
    """The reduced ladder without an effective Hamiltonian, on truncated clusters."""
    mc = _ch2o_reference()
    energies = []
    for cutoff in (0.0, 1e-7):
        lno = LNO_DSRG_MRPT3(ladder_cutoff=cutoff, frozen_core_orbitals=2)(mc)
        lno.run()
        energies.append(lno.E)
    assert energies[1] == approx_abs(energies[0], 1e-7)


def _distant_molecules(distance):
    """CH2O, and a water molecule on either side."""
    xyz = CH2O_XYZ.strip()
    for x in (-distance, distance):
        xyz += f"\nO {x} 0.000 0.000\nH {x} 0.757 0.587\nH {x} -0.757 0.587"
    return xyz


def _distant_molecules_reference(**system_options):
    """CH2O, with the active orbitals, and two water molecules 30 angstrom away."""
    xyz = _distant_molecules(30.0)
    system = System(
        xyz=xyz,
        basis_set="cc-pVDZ",
        auxiliary_basis_set="cc-pVTZ-JKFIT",
        minao_basis_set="cc-pvtz-minao",
        symmetry=False,
        **system_options,
    )
    rhf = RHF(charge=0, e_tol=1e-12)(system)
    avas = AVAS(subspace=["O1(2px)", "C1(2px)"], cas=(2, 2))(rhf)
    ci_solver = CISolver(states=State(system=system, multiplicity=1, ms=0.0))
    return MCOptimizer(ci_solver, e_tol=1e-10, g_tol=1e-7)(avas)


@pytest.mark.parametrize("cumulants", ["full", "1-qdsrg"])
def test_lno_local_pt2_untruncated(cumulants):
    """Domains with all orbitals give the full-space energies while relaxing."""
    options = dict(
        frozen_core_orbitals=2,
        relax_reference="twice",
        cumulant_approximation=cumulants,
    )
    mc = _ch2o_reference(df_screening_tol=0.0)
    full = LNO_DSRG_MRPT3(local_pt2=False, **options)(mc)
    full.run()
    lno = LNO_DSRG_MRPT3(
        local_pt2=True, pt2_pair_cutoff=0, pt2_virtual_cutoff=0, **options
    )(mc)
    lno.run()
    assert lno.uses_local_pt2 and not full.uses_local_pt2
    assert lno.E_pt2 == approx(full.E_pt2)
    assert np.array(lno.relax_energies) == approx(np.array(full.relax_energies))
    for a, b in zip(lno.clusters, full.clusters, strict=True):
        assert (a.target, a.ncore, a.nvirt) == (b.target, b.ncore, b.nvirt)
        assert a.e_pt3 == approx(b.e_pt3)


def test_lno_local_pt2_hbar():
    """Domains with all orbitals give the full-space effective Hamiltonian."""
    mc = _ch2o_reference(df_screening_tol=0.0)
    hbars = []
    for local_pt2 in (True, False):
        lno = LNO_DSRG_MRPT3(
            local_pt2=local_pt2,
            pt2_pair_cutoff=0,
            pt2_virtual_cutoff=0,
            save_hbar=True,
        )(mc)
        lno.run()
        hbars.append(lno.hbar)
    for name in ("hbar0", "hbar1", "hbar2"):
        x, y = (getattr(hbar, name) for hbar in hbars)
        assert x == approx_abs(y, 1e-10)


def test_lno_local_pt2_cutoffs():
    """The error of the domains decreases with the cutoffs."""
    mc = _ch2o_reference(df_screening_tol=0.0)
    options = dict(frozen_core_orbitals=2, core_cutoff=1e-4, virtual_cutoff=1e-4)
    full = LNO_DSRG_MRPT3(local_pt2=False, **options)(mc)
    full.run()
    errors = []
    for cutoff in (1e-4, 1e-7):
        lno = LNO_DSRG_MRPT3(
            local_pt2=True, pt2_pair_cutoff=cutoff, pt2_virtual_cutoff=cutoff, **options
        )(mc)
        lno.run()
        errors.append(abs(lno.E_pt2 - full.E_pt2))
    assert errors[1] < 1e-5 < errors[0] < 1e-2


def test_lno_local_pt2_follows_cluster_cutoffs():
    """Domains have the orbitals that tight cutoffs of the clusters ask for."""
    mc = _ch2o_reference(df_screening_tol=0.0)
    options = dict(frozen_core_orbitals=2, core_cutoff=1e-9, virtual_cutoff=1e-9)
    clusters = []
    for local_pt2 in (True, False):
        lno = LNO_DSRG_MRPT3(local_pt2=local_pt2, **options)(mc)
        lno.run()
        clusters.append([(c.ncore, c.nvirt) for c in lno.clusters])
    assert clusters[0] == clusters[1]


def test_lno_local_pt2_choice_is_kept(monkeypatch):
    """Displaced geometries use the domains, or not, as the first one did."""
    monkeypatch.setattr(LNO_DSRG_MRPT3, "_solve_clusters", lambda *args: iter(()))
    lno = LNO_DSRG_MRPT3(frozen_core_orbitals=4)(
        _distant_molecules_reference(df_screening_tol=1e-6)
    )
    lno.run()
    assert lno.uses_local_pt2

    # the molecules meet, and all orbitals interact
    system = lno.system
    positions = system.atomic_positions.copy()
    positions[4:7, 0] += 25.0 / 0.529177
    positions[7:, 0] -= 25.0 / 0.529177
    moved = system.with_geometry(positions)
    rebind_method_chain(lno, moved)
    lno.run()
    assert lno.uses_local_pt2
    fresh = rebuild_method_chain(lno, moved)
    fresh.run()
    assert not fresh.uses_local_pt2
    # another molecule gets a new choice
    lno(_ch2o_reference(df_screening_tol=1e-6)).run()
    assert not lno.uses_local_pt2


def test_lno_local_pt2_distant_molecules(monkeypatch):
    """Domains stay on one molecule, and the switch is automatic."""
    monkeypatch.setenv("FORTE_NUM_THREADS_OVERRIDE", "4")
    options = dict(frozen_core_orbitals=4)
    mc = _distant_molecules_reference(df_screening_tol=1e-10)
    lno = LNO_DSRG_MRPT3(**options)(mc)
    lno.run()
    assert lno.uses_local_pt2
    # five core orbitals of CH2O, which alone interact with the active ones, and four
    # of each water molecule
    assert lno.ncore == 13
    assert max(len(domain.partners) for domain in lno._domains.domains) == 5
    assert sum(domain.with_active for domain in lno._domains.domains) == 5

    full = LNO_DSRG_MRPT3(local_pt2=False, **options)(mc)
    full.run()
    assert not full.uses_local_pt2
    assert lno.E_pt2 == approx_abs(full.E_pt2, 1e-7)
    assert lno.E == approx_abs(full.E, 1e-6)

    # one molecule is too small
    lno = LNO_DSRG_MRPT3()(_ch2o_reference(df_screening_tol=1e-10))
    lno.run()
    assert not lno.uses_local_pt2


def test_lno_local_pt2_charge_transfer():
    """
    Domains with a core orbital that is spread over two distant water molecules, and
    with an active orbital that is empty.

    The highest occupied orbital of the two water molecules is a combination of both. It
    is active, so its partner stays in the core and cannot be localized. The other active
    orbital is the lowest unoccupied one of CH2O, between them.
    """
    system = System(
        xyz=_distant_molecules(14.0),
        basis_set="cc-pVDZ",
        auxiliary_basis_set="cc-pVTZ-JKFIT",
        minao_basis_set="cc-pvtz-minao",
        df_screening_tol=1e-8,
    )
    rhf = RHF(charge=0, e_tol=1e-10)(system)
    rhf.run()
    C = rhf.C[0]
    population = np.sum((C * (system.ints_overlap() @ C))[: system.nbf - 48], axis=0)
    homo = max(i for i in range(18) if population[i] < 0.1)
    lumo = min(i for i in range(18, system.nmo) if population[i] > 0.9)
    ci_solver = CISolver(
        State(nel=36, multiplicity=1, ms=0.0),
        core_orbitals=[i for i in range(18) if i != homo],
        active_orbitals=[homo, lumo],
    )
    ci = CI(ci_solver)(rhf)
    results = []
    for local_pt2 in ("auto", False):
        lno = LNO_DSRG_MRPT3(
            local_pt2=local_pt2, relax_reference="once", frozen_core_orbitals=4
        )(ci)
        lno.run()
        assert lno.uses_local_pt2 == (local_pt2 == "auto")
        results.append(lno)
    lno, full = results
    assert lno.E_pt2 == approx_abs(full.E_pt2, 1e-6)
    assert lno.E == approx_abs(full.E, 1e-5)
    assert lno.hbar.hbar1 == approx_abs(full.hbar.hbar1, 1e-5)


@pytest.mark.parametrize("ladder_cutoff", [0.0, 1e-7])
def test_lno_no_virtuals(ladder_cutoff):
    """Without virtual orbitals, there are only semi-internal amplitudes."""
    system = System(
        xyz=CH2O_XYZ, basis_set="sto-3g", auxiliary_basis_set="cc-pVTZ-JKFIT"
    )
    rhf = RHF(charge=0, e_tol=1e-10)(system)
    ci_solver = CISolver(
        State(nel=16, multiplicity=1, ms=0.0),
        core_orbitals=4,
        active_orbitals=8,
    )
    ci = CI(ci_solver)(rhf)
    pt3 = DSRG_MRPT3()(ci)
    pt3.run()
    lno = LNO_DSRG_MRPT3(**{**NO_CUTOFFS, "ladder_cutoff": ladder_cutoff})(ci)
    lno.run()
    assert lno.nvirt == 0
    assert lno.E == approx(pt3.E)


def test_lno_localization_is_unique(monkeypatch):
    """The lone pairs of water do not depend on where the localization starts."""
    mc = _distant_molecules_reference()
    lno = LNO_DSRG_MRPT3(frozen_core_orbitals=4)(mc)
    lno._startup()
    C_loc = lno._C_loc
    S = lno.system.ints_overlap()
    localize = lno_orbitals.pipek_mezey_rotation
    for seed in range(3):
        n = lno.ncore
        R = np.linalg.qr(np.random.default_rng(seed).normal(size=(n, n)))[0]

        def start_from_random(Q, **options):
            U, Q, nsweep = localize(R.T @ Q @ R, **options)
            return R @ U, Q, nsweep

        monkeypatch.setattr(lno_orbitals, "pipek_mezey_rotation", start_from_random)
        lno._startup()
        overlap = np.abs(C_loc.T @ S @ lno._C_loc)
        # the same orbitals, up to their order and signs
        assert np.sort(overlap, axis=1)[:, -1] == approx_abs(np.ones(n), 1e-6)


def test_lno_all_orbitals_discarded():
    """Cutoffs that discard every natural orbital still give a valid calculation."""
    mc = _n2_reference()
    lno = LNO_DSRG_MRPT3(frozen_core_orbitals=2, core_cutoff=10, virtual_cutoff=10)(mc)
    lno.run()
    assert [(c.ncore, c.nvirt) for c in lno.clusters] == [(1, 1), (1, 1), (0, 1)]
    assert np.isfinite(lno.E)


def test_lno_no_core():
    """Without correlated core orbitals, only the active cluster is left."""
    mc = _n2_reference()
    pt3 = DSRG_MRPT3(frozen_core_orbitals=4)(mc)
    pt3.run()
    lno = LNO_DSRG_MRPT3(frozen_core_orbitals=4, **NO_CUTOFFS)(mc)
    lno.run()
    assert len(lno.clusters) == 1
    assert lno.E == approx(pt3.E)


def test_lno_invalid_input():
    with pytest.raises(ValueError, match="virtual_cutoff"):
        LNO_DSRG_MRPT3(virtual_cutoff=-1e-6)
    with pytest.raises(ValueError, match="auxiliary_cutoff"):
        LNO_DSRG_MRPT3(auxiliary_cutoff=-1e-6)
    with pytest.raises(ValueError, match="fitting_cutoff"):
        LNO_DSRG_MRPT3(fitting_cutoff=-0.1)
    with pytest.raises(ValueError, match="ladder_cutoff"):
        LNO_DSRG_MRPT3(ladder_cutoff=-1e-7)
    with pytest.raises(ValueError, match="pt2_pair_cutoff"):
        LNO_DSRG_MRPT3(pt2_pair_cutoff=-1e-7)
    with pytest.raises(ValueError, match="local_pt2"):
        LNO_DSRG_MRPT3(local_pt2="yes")
    with pytest.raises(ValueError, match="local_pt2"):
        LNO_DSRG_MRPT3(local_pt2=1)
    assert LNO_DSRG_MRPT3(local_pt2=np.True_).local_pt2 is True
    with pytest.raises(ValueError, match="cumulant_approximation"):
        LNO_DSRG_MRPT3(cumulant_approximation="3-qdsrg")
    with pytest.raises(ValueError, match="1-RDM"):
        LNO_DSRG_MRPT3(do_compute_1rdm_vv=True)
    mc = _n2_reference()
    with pytest.raises(TypeError, match="DSRG_MRPT2"):
        LNO_DSRG_MRPT3()(DSRG_MRPT2()(mc))
    with pytest.raises(TypeError, match="DSRG_FNO"):
        LNO_DSRG_MRPT3()(DSRG_FNO(num_virtuals=5)(mc))
    with pytest.raises(ValueError, match="df_screening_tol"):
        LNO_DSRG_MRPT3(fitting_cutoff=0.1)(mc).run()
    with pytest.raises(ValueError, match="df_screening_tol"):
        LNO_DSRG_MRPT3(local_pt2=True)(mc).run()
    with pytest.raises(ValueError, match="symmetry=False"):
        LNO_DSRG_MRPT3()(_n2_reference(symmetry=True)).run()
