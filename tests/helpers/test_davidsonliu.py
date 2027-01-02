import numpy as np
import pytest

from forte2.helpers.davidsonliu import DavidsonLiuSolver
from forte2.helpers.comparisons import approx
from forte2 import DavidsonLiuParams


def test_initial_basis_orthonormal_for_tall_guesses():
    # Two large entries over a long tail of equal small ones bias a single
    # BLAS accumulation by about 4e-12 at this length.
    size = 1_000_000
    guesses = np.full((size, 3), 1e-7)
    guesses[:2, 0] = [0.8, 0.6]
    guesses[:2, 1] = [-0.6, 0.8]
    # A dependent guess is discarded and replaced with a random vector.
    guesses[:, 2] = guesses[:, 0]
    diagonal = np.arange(size, dtype=float)
    params = DavidsonLiuParams(maxiter=1, basis_per_root=2, collapse_per_root=1)
    solver = DavidsonLiuSolver(size=size, nroot=3, davidson_liu_params=params)
    solver.add_h_diag(diagonal)
    solver.add_guesses(guesses)
    initial_bases = []

    def sigma(basis, out):
        initial_bases.append(basis.copy())
        out[:] = diagonal[:, None] * basis

    solver.add_sigma_builder(sigma)
    solver.solve()

    def overlap(A, B):
        # Pairwise summation gives reference overlaps independent of BLAS.
        return np.array([[np.sum(a * b) for b in B.T] for a in A.T])

    basis = initial_bases[0]
    assert basis.shape[1] == 3
    np.testing.assert_allclose(overlap(basis, basis), np.eye(3), atol=1e-12, rtol=0)
    projected = basis[:, :2] @ overlap(basis[:, :2], guesses[:, :2])
    np.testing.assert_allclose(projected, guesses[:, :2], atol=1e-12, rtol=0)


def test_davidson_vs_numpy():
    # 1. Build a small random symmetric matrix H
    np.random.seed(0)
    size = 100
    nroot = 3
    H = np.random.randn(size, size)
    H = 0.5 * (H + H.T)

    # 2. σ-builder that handles multiple columns at once
    def sigma_builder(basis_block: np.ndarray, sigma_block: np.ndarray) -> None:
        sigma_block[:] = H @ basis_block

    # 3. Instantiate and configure solver
    solver = DavidsonLiuSolver(
        size=size,
        nroot=nroot,
        davidson_liu_params=DavidsonLiuParams(
            collapse_per_root=3, basis_per_root=6, r_tol=1e-10
        ),
    )
    solver.add_h_diag(np.diag(H))
    solver.add_sigma_builder(sigma_builder)
    # no guesses → solver will generate random initial vectors

    # 4. Run Davidson
    evals, evecs = solver.solve()
    assert solver.converged

    # 5. Reference solution via NumPy
    ref_vals, ref_vecs = np.linalg.eigh(H)
    ref_vals = ref_vals[:nroot]

    # 6. Compare eigenvalues (up to ordering)
    assert np.allclose(
        np.sort(evals), np.sort(ref_vals), atol=1e-12
    ), f"Eigenvalues mismatch: {evals} vs {ref_vals}"

    # 7. Compare eigenvector subspaces via projector difference
    P_solver = evecs @ evecs.T
    P_ref = ref_vecs[:, :3] @ ref_vecs[:, :3].T
    diff_norm = np.linalg.norm(P_solver - P_ref)
    assert diff_norm < 1e-5, f"Eigenvector subspaces differ (norm {diff_norm:.2e})"


def test_davidson_vs_numpy_complex():
    # 1. Build a small random Hermitian matrix H
    np.random.seed(123)
    size = 100
    nroot = 3
    H = np.random.randn(size, size) + 1j * np.random.randn(size, size)
    H = 0.5 * (H + H.conj().T)

    # 2. σ-builder that handles multiple columns at once
    def sigma_builder(basis_block: np.ndarray, sigma_block: np.ndarray) -> None:
        sigma_block[:] = H @ basis_block

    # 3. Instantiate and configure solver
    solver = DavidsonLiuSolver(
        size=size,
        nroot=nroot,
        davidson_liu_params=DavidsonLiuParams(
            collapse_per_root=3, basis_per_root=6, r_tol=1e-10
        ),
        dtype=np.complex128,
    )
    solver.add_h_diag(np.diag(H))
    solver.add_sigma_builder(sigma_builder)
    # no guesses → solver will generate random initial vectors

    # 4. Run Davidson
    evals, evecs = solver.solve()
    assert solver.converged

    # 5. Reference solution via NumPy
    ref_vals, ref_vecs = np.linalg.eigh(H)
    ref_vals = ref_vals[:nroot]

    # 6. Compare eigenvalues (up to ordering)
    assert np.allclose(
        np.sort(evals), np.sort(ref_vals), atol=1e-12
    ), f"Eigenvalues mismatch: {evals} vs {ref_vals}"

    # 7. Compare eigenvector subspaces via projector difference
    P_solver = evecs @ evecs.T.conj()
    P_ref = ref_vecs[:, :3] @ ref_vecs[:, :3].T.conj()
    diff_norm = np.linalg.norm(P_solver - P_ref)
    assert diff_norm < 1e-5, f"Eigenvector subspaces differ (norm {diff_norm:.2e})"


def test_dl_1():
    """Test the Davidson-Liu solver with a 4x4 matrix.
    Pass the standard basis vectors as initial guesses."""
    # 1. Define a 4x4 symmetric matrix and reference eigenvalues
    size = 4
    nroot = 1
    matrix = np.array([[-1, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]])
    ref_vals, _ = np.linalg.eigh(matrix)

    # 2. Build the sigma-builder function
    def sigma_builder(basis_block: np.ndarray, sigma_block: np.ndarray) -> None:
        sigma_block[:] = matrix @ basis_block

    # 3. Instantiate the solver and add diagonal elements
    solver = DavidsonLiuSolver(
        size=size,
        nroot=nroot,
        davidson_liu_params=DavidsonLiuParams(collapse_per_root=1, basis_per_root=5),
    )
    solver.add_h_diag(np.diag(matrix))

    # 4. Provide the standard basis vectors as guesses (each column is a guess vector)
    guesses = np.eye(size)
    solver.add_guesses(guesses)

    # 5. Set the sigma-builder
    solver.add_sigma_builder(sigma_builder)

    # 6. Run the solver
    evals, _ = solver.solve()

    # 7. Assert that the lowest computed eigenvalue is close to the reference value
    assert evals[0] == approx(ref_vals[0])


def test_dl_2():
    """Test the Davidson-Liu solver with a 4x4 matrix.
    Pass one guess only that is not normalized."""
    size = 4
    nroot = 1
    matrix = np.array([[-1, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]])
    ref_vals, _ = np.linalg.eigh(matrix)

    # Build the sigma-builder function
    def sigma_builder(basis_block: np.ndarray, sigma_block: np.ndarray) -> None:
        sigma_block[:] = matrix @ basis_block

    # Instantiate and configure the solver
    solver = DavidsonLiuSolver(
        size=size,
        nroot=nroot,
        davidson_liu_params=DavidsonLiuParams(collapse_per_root=1, basis_per_root=5),
    )
    solver.add_h_diag(np.diag(matrix))

    # Provide a single non-normalized guess vector (as a column vector)
    guess = np.array([[1.0], [0.0], [0.0], [0.0]])
    solver.add_guesses(guess)

    solver.add_sigma_builder(sigma_builder)

    # Run the solver
    evals, evecs = solver.solve()

    # Compare the computed lowest eigenvalue with the reference value
    assert evals[0] == approx(ref_vals[0])


def solve_dl(size, nroot):
    """Test the Davidson-Liu solver with a matrix of size x size"""
    # Build a symmetric matrix of the given size
    matrix = np.zeros((size, size))
    for i in range(size):
        matrix[i, i] = -1.0 + i * 0.1
        for j in range(i):
            matrix[i, j] = 0.05 / (1.0 + abs(i - j))
            matrix[j, i] = matrix[i, j]

    # Compute the reference eigenvalues and eigenvectors using NumPy
    ref_evals, _ = np.linalg.eigh(matrix)

    # Define sigma-builder function as in the tests above
    def sigma_builder(basis_block: np.ndarray, sigma_block: np.ndarray) -> None:
        sigma_block[:] = matrix @ basis_block

    # Instantiate and configure the DavidsonLiuSolver
    solver = DavidsonLiuSolver(
        size=size,
        nroot=nroot,
        davidson_liu_params=DavidsonLiuParams(collapse_per_root=1, basis_per_root=5),
    )
    # Add the diagonal of the matrix
    solver.add_h_diag(np.diag(matrix))

    # Provide initial guesses: standard basis vectors for the first nroot columns
    guesses = np.eye(size)[:, :nroot]
    solver.add_guesses(guesses)

    # Add the sigma-builder
    solver.add_sigma_builder(sigma_builder)

    # Run the solver
    evals, _ = solver.solve()

    # Compare the computed eigenvalues with the reference eigenvalues (first nroot)
    test_evals = ref_evals[:nroot]
    assert np.allclose(
        np.sort(evals), np.sort(test_evals), atol=1e-6
    ), f"Eigenvalue mismatch: computed {evals} vs reference {test_evals}"


def test_dl_3():
    """Test the Davidson-Liu solver with matrices of different sizes and different number of roots"""
    for nroot in range(1, 11):
        solve_dl(10, nroot)
        solve_dl(100, nroot)
        solve_dl(1000, nroot)


def test_dl_4():
    """Test the Davidson-Liu solver with matrices of different sizes from 1 to all roots"""
    for size in range(1, 40):
        for nroot in range(1, size + 1):
            solve_dl(size, nroot)


def test_dl_no_guess():
    """Test the DavidsonLiuSolver with no guesses.
    Random guesses will be generated."""
    size = 4
    nroot = 1
    matrix = np.array([[-1, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]])
    ref_evals, _ = np.linalg.eigh(matrix)

    def sigma_builder(basis_block: np.ndarray, sigma_block: np.ndarray) -> None:
        sigma_block[:] = matrix @ basis_block

    # Instantiate the solver without an explicit guess.
    solver = DavidsonLiuSolver(
        size=size,
        nroot=nroot,
        davidson_liu_params=DavidsonLiuParams(collapse_per_root=1, basis_per_root=5),
    )
    solver.add_h_diag(np.diag(matrix))
    solver.add_sigma_builder(sigma_builder)
    # Do not add any guesses so that the solver generates random ones.
    evals, _ = solver.solve()

    assert evals[0] == approx(ref_evals[0])


def test_project_out():
    """Test projecting out a vector.
    Random guesses will be generated."""
    size = 4
    nroot = 1
    matrix = np.array([[-1, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]])
    ref_evals, ref_evecs = np.linalg.eigh(matrix)
    # Project out the first eigenvector
    proj_out = ref_evecs[:, 0]  # .reshape(-1, 1)

    def sigma_builder(basis_block: np.ndarray, sigma_block: np.ndarray) -> None:
        sigma_block[:] = matrix @ basis_block

    solver = DavidsonLiuSolver(
        size=size,
        nroot=nroot,
        davidson_liu_params=DavidsonLiuParams(collapse_per_root=1, basis_per_root=5),
    )
    solver.add_h_diag(np.diag(matrix))
    solver.add_sigma_builder(sigma_builder)
    solver.add_project_out([proj_out])
    evals, _ = solver.solve()

    # Since the lowest eigenvector was projected out, the next eigenvalue should appear.
    assert evals[0] == approx(ref_evals[1])


def test_dl_restart_1():
    """Test restarting DavidsonLiuSolver.
    Calling solve() twice with the same matrix."""
    size = 4
    nroot = 1
    matrix = np.array([[-1, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]])
    ref_evals, _ = np.linalg.eigh(matrix)

    def sigma_builder(basis_block: np.ndarray, sigma_block: np.ndarray) -> None:
        sigma_block[:] = matrix @ basis_block

    solver = DavidsonLiuSolver(
        size=size,
        nroot=nroot,
        davidson_liu_params=DavidsonLiuParams(collapse_per_root=1, basis_per_root=5),
    )
    solver.add_h_diag(np.diag(matrix))
    solver.add_sigma_builder(sigma_builder)
    guesses = np.eye(size)[:, :nroot]
    solver.add_guesses(guesses)
    evals, _ = solver.solve()

    # Restart the solver by calling solve() again.
    evals_restart, _ = solver.solve()
    assert evals_restart[0] == approx(ref_evals[0])


def test_dl_restart_2():
    """Test restarting DavidsonLiuSolver with a changed matrix.
    Calling solve() twice with an updated sigma-builder and diagonal."""
    size = 4
    nroot = 1
    matrix = np.array([[-1, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]])
    ref_evals, _ = np.linalg.eigh(matrix)

    def sigma_builder(basis_block: np.ndarray, sigma_block: np.ndarray) -> None:
        sigma_block[:] = matrix @ basis_block

    solver = DavidsonLiuSolver(
        size=size,
        nroot=nroot,
        davidson_liu_params=DavidsonLiuParams(collapse_per_root=1, basis_per_root=5),
    )
    solver.add_h_diag(np.diag(matrix))
    solver.add_sigma_builder(sigma_builder)
    guesses = np.eye(size)[:, :nroot]
    solver.add_guesses(guesses)
    evals, _ = solver.solve()
    assert evals[0] == approx(ref_evals[0])

    # Update the matrix.
    matrix2 = np.array([[-2, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]])
    ref_evals2, _ = np.linalg.eigh(matrix2)

    def sigma_builder2(basis_block: np.ndarray, sigma_block: np.ndarray) -> None:
        sigma_block[:] = matrix2 @ basis_block

    solver.add_h_diag(np.diag(matrix2))
    solver.add_sigma_builder(sigma_builder2)
    evals2, _ = solver.solve()

    assert evals2[0] == approx(ref_evals2[0])
    assert evals[0] == approx(ref_evals[0])


def test_dl_restart_from_unconverged():
    """Test restarting DavidsonLiuSolver from an unconverged solution."""
    size = 500
    nroot = 10
    rng = np.random.default_rng(42)
    matrix = rng.random((size, size))
    matrix = 0.05 * (matrix + matrix.T) + np.diag(rng.uniform(2, 4, size))
    ref_evals, _ = np.linalg.eigh(matrix)

    def sigma_builder(basis_block: np.ndarray, sigma_block: np.ndarray) -> None:
        sigma_block[:] = matrix @ basis_block

    solver = DavidsonLiuSolver(
        size=size,
        nroot=nroot,
        davidson_liu_params=DavidsonLiuParams(
            collapse_per_root=2, basis_per_root=5, maxiter=10
        ),
    )
    solver.add_h_diag(np.diag(matrix))
    solver.add_sigma_builder(sigma_builder)
    guesses = np.eye(size)[:, :nroot]
    solver.add_guesses(guesses)
    evals, _ = solver.solve()

    while not solver.converged:
        evals, _ = solver.solve()

    assert evals[:nroot] == approx(ref_evals[:nroot])


def test_dl_shift():
    # 1. Build a small random symmetric matrix H
    np.random.seed(0)
    size = 100
    nroot = 5
    H = np.random.randn(size, size)
    H = 0.5 * (H + H.T)

    # 2. Reference solution via NumPy
    ref_vals, ref_vecs = np.linalg.eigh(H)
    # user-specified shift for target eigenvalue
    eta = ref_vals[20] + np.random.uniform(-1, 1)
    # reorder ref eigenpair by user-specified shift
    idx = np.argsort(np.abs(ref_vals - eta))
    ref_vals = ref_vals[idx]
    ref_vecs = ref_vecs[:, idx]
    ref_vals = ref_vals[:nroot]

    # 3. σ-builder that handles multiple columns at once
    def sigma_builder(basis_block: np.ndarray, sigma_block: np.ndarray) -> None:
        sigma_block[:] = H @ basis_block

    # 4. Instantiate and configure solver

    solver = DavidsonLiuSolver(
        size=size,
        nroot=nroot,
        davidson_liu_params=DavidsonLiuParams(collapse_per_root=5, basis_per_root=10),
        energy_shift=eta,
    )
    solver.add_h_diag(np.diag(H))
    solver.add_sigma_builder(sigma_builder)
    # no guesses → solver will generate random initial vectors

    # 5. Run Davidson
    evals, evecs = solver.solve()

    # 6. Compare eigenvalues
    assert np.allclose(
        evals, ref_vals, atol=1e-12
    ), f"Eigenvalues mismatch: {evals} vs {ref_vals}"

    # # 7. Compare eigenvector subspaces via projector difference
    P_solver = evecs @ evecs.T
    P_ref = ref_vecs[:, :nroot] @ ref_vecs[:, :nroot].T
    diff_norm = np.linalg.norm(P_solver - P_ref)
    assert diff_norm < 1e-5, f"Eigenvector subspaces differ (norm {diff_norm:.2e})"


def test_full_space_still_requires_small_residuals():
    # A large energy offset makes this absolute tolerance unattainable.
    H = 1e9 * np.eye(4) + np.array(
        [[1, 2, 3, 4], [2, 5, 6, 7], [3, 6, 8, 9], [4, 7, 9, 10]]
    )
    solver = DavidsonLiuSolver(4, 2, DavidsonLiuParams(r_tol=1e-11))
    solver.add_guesses(np.eye(4))
    solver.add_h_diag(H.diagonal())
    solver.add_sigma_builder(lambda b, s: np.matmul(H, b, out=s))
    values, vectors = solver.solve()

    residuals = np.linalg.norm(H @ vectors - vectors * values, axis=0)
    assert residuals.max() > solver.r_tol
    assert not solver.converged, residuals


def test_collapse_ignores_discarded_columns(monkeypatch):
    # Force a restart after three iterations. Unused workspace may contain anything.
    params = DavidsonLiuParams(basis_per_root=3, collapse_per_root=1, maxiter=4)
    solver = DavidsonLiuSolver(8, 1, params)
    H = np.diag(np.arange(8.0)) + np.eye(8, k=1) + np.eye(8, k=-1)
    solver.add_guesses(np.eye(8, 1))
    solver.add_h_diag(H.diagonal())
    solver.add_sigma_builder(lambda b, s: np.matmul(H, b, out=s))
    collapse = solver._collapse

    def poison_unused_columns(alpha):
        collapse(alpha)
        solver.b[:, solver.basis_size :] = np.nan

    monkeypatch.setattr(solver, "_collapse", poison_unused_columns)
    # A valid correction is available, so a random replacement signals its loss.
    monkeypatch.setattr(
        solver, "_add_random_vectors", lambda n: pytest.fail("lost correction")
    )
    solver.solve()
    assert np.isnan(solver.b[:, 2]).all()


def test_projection_preserves_guesses():
    solver = DavidsonLiuSolver(3, 1)
    guesses = np.array([[0.5], [1.0], [0.5]])
    original = guesses.copy()
    solver.add_guesses(guesses)
    solver.add_project_out([np.eye(3)[0]])
    H = np.diag([0.0, 1.0, 2.0])
    solver.add_h_diag(H.diagonal())
    solver.add_sigma_builder(lambda b, s: np.matmul(H, b, out=s))
    solver.solve()
    np.testing.assert_array_equal(guesses, original)


def test_projection_discards_dependent_directions():
    solver = DavidsonLiuSolver(4, 1)
    q = np.eye(4)[0]
    solver.add_project_out([q, q, np.zeros(4)])
    projected = np.eye(4)
    solver.do_project_out(projected)
    np.testing.assert_allclose(projected, np.diag([0, 1, 1, 1]), atol=1e-14)


def test_projection_pads_complex_vectors():
    solver = DavidsonLiuSolver(4, 1, dtype=complex)
    solver.add_project_out([np.array([1, 1j]), np.array([0, 0, 1, 0])])
    projected = np.eye(4, dtype=complex)
    solver.do_project_out(projected)
    Q = np.array([[1, 1j, 0, 0], [0, 0, np.sqrt(2), 0]]).T / np.sqrt(2)
    np.testing.assert_allclose(projected, np.eye(4) - Q @ Q.conj().T, atol=1e-14)


def test_orthonormality_enforces_absolute_tolerance():
    solver = DavidsonLiuSolver(2, 1)
    with pytest.raises(ValueError, match="Orthonormality check failed"):
        solver.orthonormality_check(np.array([[1 + 1e-7], [0.0]]))


def test_changed_projection_on_restart():
    # The excluded direction is not an eigenvector. Only the projected
    # residual vanishes, and the old root must be projected again.
    solver = DavidsonLiuSolver(2, 1)
    H = np.array([[1.0, 2.0], [2.0, 3.0]])
    solver.add_guesses(np.eye(2))
    solver.add_h_diag(H.diagonal())
    solver.add_sigma_builder(lambda b, s: np.matmul(H, b, out=s))
    original, _ = solver.solve()

    solver.add_project_out([np.array([1.0])])
    values, vectors = solver.solve()
    assert solver.converged
    assert values[0] == approx(3.0)
    np.testing.assert_allclose(abs(vectors[:, 0]), [0, 1], atol=1e-14)

    solver.add_project_out([])
    restored, _ = solver.solve()
    assert solver.converged
    assert restored[0] == approx(original[0])


def test_impossible_davidson_spaces():
    with pytest.raises(ValueError, match="dimension"):
        DavidsonLiuSolver(2, 3)
    with pytest.raises(ValueError, match="at least one iteration"):
        DavidsonLiuSolver(2, 1, DavidsonLiuParams(maxiter=0))
    solver = DavidsonLiuSolver(3, 2)
    with pytest.raises(ValueError, match="Too few independent"):
        solver.add_project_out(np.eye(3)[:2])
    with pytest.raises(ValueError, match="complex solver"):
        solver.add_project_out([np.array([1, 1j])])


def test_convergence_rechecks_cached_sigma(monkeypatch):
    # Simulate loss of a small component during a basis rotation. Both cached
    # convergence tests pass for e0, but its true residual is 1e-9.
    solver = DavidsonLiuSolver(2, 1, DavidsonLiuParams(maxiter=1, r_tol=1e-10))
    H = np.array([[0.0, 1e-9], [1e-9, 1.0]])
    solver.add_guesses(np.eye(2, 1))
    solver.add_h_diag(H.diagonal())
    solver.add_sigma_builder(lambda b, s: np.matmul(H, b, out=s))
    update = solver._update_subspace_hamiltonian

    def drop_component(start, end):
        update(start, end)
        solver.sigma[1, 0] = 0.0

    monkeypatch.setattr(solver, "_update_subspace_hamiltonian", drop_component)
    solver.solve()
    assert not solver.converged
