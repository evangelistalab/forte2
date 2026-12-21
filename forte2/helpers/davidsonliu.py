from dataclasses import dataclass, field
import time

import numpy as np
from numpy.linalg import eigh, norm, svd

from forte2.helpers import logger
from forte2.helpers.table import AsciiTable
from forte2.params import DavidsonLiuParams


@dataclass
class DavidsonLiuSolver:
    """
    Davidson-Liu solver for iterative diagonalization of Hermitian matrices.

    Parameters
    ----------
    size : int
        Dimension of the matrix / number of basis vectors.
    nroot : int
        Number of roots to find.
    davidson_liu_params : DavidsonLiuParams, optional
        Parameters for the Davidson-Liu solver.
    energy_shift : float, optional
        Target eigenvalue shift for sorting eigenpairs.
        If None, no shift is applied.
    log_level : int, optional, default=logger.VERBOSITY_DEBUG
        Severity the solver tags its own output with. The default keeps it
        silent unless it is asked for; the caller that owns it raises this.
    dtype : type, optional, default=np.float64
        Data type of the matrix to diagonalize. Must be float or complex.

    Attributes
    ----------
    iter : int
        Current iteration number.
    converged : bool
        Whether the solver has converged.
    """

    size: int
    nroot: int
    davidson_liu_params: DavidsonLiuParams = field(default_factory=DavidsonLiuParams)
    energy_shift: float = field(default=None)
    log_level: int = logger.VERBOSITY_DEBUG
    dtype: type = field(default=np.float64)

    def __post_init__(self):
        self.collapse_per_root = self.davidson_liu_params.collapse_per_root
        # basis size per root
        self.basis_per_root = self.davidson_liu_params.basis_per_root
        # maximum number of iterations
        self.maxiter = self.davidson_liu_params.maxiter
        # convergence tolerance for eigenvalues
        self.e_tol = self.davidson_liu_params.e_tol
        # convergence tolerance for residuals
        self.r_tol = self.davidson_liu_params.r_tol
        # sanity checks
        if self.size <= 0:
            raise ValueError(
                "Davidson-Liu solver called with space of dimension smaller than 1."
            )
        if self.nroot <= 0:
            raise ValueError("Davidson-Liu solver called with zero roots.")
        if self.nroot > self.size:
            raise ValueError("Number of roots exceeds the dimension of the space.")
        if self.maxiter < 1:
            raise ValueError("Davidson-Liu requires at least one iteration.")

        assert np.issubdtype(self.dtype, np.floating) or np.issubdtype(
            self.dtype, np.complexfloating
        ), "dtype must be a float or complex type"

        # fixed subspace and collapse dims
        self.collapse_size = min(self.collapse_per_root * self.nroot, self.size)
        self.max_subspace_size = min(self.basis_per_root * self.nroot, self.size)

        # allocate all arrays as (size, subspace_size) so each column is a vector
        self.b = np.zeros(
            (self.size, self.max_subspace_size), dtype=self.dtype
        )  # basis
        self.sigma = np.zeros(
            (self.size, self.max_subspace_size), dtype=self.dtype
        )  # H·basis
        self.h_diag = None  # matrix diagonal, shape (self.size,)

        ## subspace Hamiltonian and eigenpairs
        self.G = np.zeros(
            (self.max_subspace_size, self.max_subspace_size), dtype=self.dtype
        )
        # eigenpairs of G
        self.lam = np.zeros(self.max_subspace_size, dtype=self.dtype)
        self.lam_old = np.zeros_like(self.lam)

        ## configuration parameters
        # The threshold used to discard correction vectors
        self.schmidt_discard_threshold = 1e-8
        # The threshold used to guarantee orthogonality among the roots
        self.schmidt_orthogonality_threshold = 1e-12
        # The threshold used in the Davidson preconditioner denominator to avoid division by small numbers
        self.preconditioner_denom_threshold = 1e-8
        # Rows per block in basis inner products. Long BLAS accumulations
        # lose accuracy when a few large entries dominate a long vector.
        self.overlap_block_rows = 16384

        ## bookkeeping
        # size of the basis block
        self.basis_size = 0
        # size of the sigma block
        self.sigma_size = 0

        ## function to build sigma block
        self._build_sigma = None
        self._executed = False
        self._proj_out = np.empty((0, 0), dtype=self.dtype)

        ## random number generator
        self._rng = np.random.default_rng()

    def add_sigma_builder(self, sigma_builder):
        """
        Add the function that builds the matrix-vector product.

        Parameters
        ----------
        sigma_builder : callable
            This function should have signature ``sigma_builder(basis_block, sigma_block) -> None``,
            where ``basis_block.shape == (size, m)`` and ``sigma_block.shape == (size, m)``.
            and it modifies ``sigma_block`` in place, performing the operation
            ``sigma_block = matrix @ basis_block``.
        """
        self._build_sigma = sigma_builder

    def add_h_diag(self, h_diag):
        arr = np.asarray(h_diag, self.dtype)
        if arr.shape != (self.size,):
            raise ValueError("h_diag must be shape (size,)")
        self.h_diag = arr.copy()

    def add_guesses(self, guesses):
        """
        Add initial guesses for the eigenvectors.

        Parameters
        ----------
        guesses: NDArray
            ``guesses.shape == (size, n_guess)``, with n_guess between 1 and subspace_size.
            The solver discards linearly dependent guesses and adds random
            vectors until the basis has at least ``nroot`` vectors.
        """
        G = np.asarray(guesses, self.dtype)
        if G.ndim != 2 or G.shape[0] != self.size:
            raise ValueError("guesses must be shape (size, n_guess)")
        self._guesses = G

    def add_project_out(self, project_out):
        """
        Set the vectors to project out during the solve. An empty list clears the projection.

        Parameters
        ----------
        project_out: list of arrays
            Vectors to exclude, each of length at most ``size``. Shorter vectors
            are padded with zeros. Only independent directions are removed.
        """
        width = max(map(len, project_out), default=0)
        if width > self.size:
            raise ValueError(
                f"Each project_out vector must have length at most {self.size}, but got {width}"
            )
        # Keep only the supported prefix, even for a very large CI space.
        A = np.zeros((width, len(project_out)), dtype=self.dtype)
        for j, v in enumerate(project_out):
            if np.iscomplexobj(v) and not np.iscomplexobj(A):
                raise ValueError(
                    "Complex project_out vectors require a complex solver."
                )
            A[: len(v), j] = v

        # Reduced QR completes a dependent set with arbitrary extra directions.
        # Scale each column separately so its magnitude cannot determine rank.
        scales = np.max(np.abs(A), axis=0, initial=0)
        np.divide(A, scales, out=A, where=scales != 0)
        U, s, _ = svd(A, full_matrices=False)
        tol = s.max(initial=0) * max(A.shape) * np.finfo(s.dtype).eps
        rank = np.count_nonzero(s > tol)
        if self.size - rank < self.nroot:
            raise ValueError(
                "Too few independent directions remain for the requested roots."
            )
        self._proj_out = np.ascontiguousarray(U[:, :rank].T)
        if self._executed:
            # A previous Ritz vector need not belong to the new allowed space.
            self._guesses = self.b[:, : self.nroot].copy()
            self._executed = False

    def do_project_out(self, A):
        proj_size = self._proj_out.shape[1]
        for u in self._proj_out:
            # A -> (1 - u u.H) A
            v = self._overlap(u, A[:proj_size])
            A[:proj_size] -= u[:, np.newaxis] * v

    def _projected_sigma(self, basis, out):
        """Apply the Hamiltonian in the allowed subspace."""
        self._build_sigma(basis, out)
        self.do_project_out(out)

    def solve(self):
        """
        Return eigenvalues and column eigenvectors, reusing prior roots as guesses.

        Check ``converged`` before using the result. All roots must satisfy the
        absolute residual tolerance in the allowed space, even for a full basis.
        Later solves leave previously returned arrays unchanged.
        """

        self._print_information()

        # 0. sanity checks
        if self._build_sigma is None:
            raise ValueError("Sigma builder function is not set.")
        if self.h_diag is None:
            raise ValueError("Hamiltonian diagonal is not set.")

        if not self._executed:
            # 1. setup guesses, filling with random vectors up to nroot
            self.basis_size = 0
            if hasattr(self, "_guesses"):
                self.basis_size = self.add_rows_and_orthonormalize(
                    self.b[:, :0], self._guesses, self.b
                )
            if self.basis_size < self.nroot:
                self._add_random_vectors(self.nroot - self.basis_size)

            self.lam_old[:] = 0.0

        # check orthonormality of the initial basis
        self.orthonormality_check(self.b[:, : self.basis_size])

        self.iter = 0
        self.converged = False
        dimension = self.size - len(self._proj_out)

        table = AsciiTable(
            columns=["Iter", "⟨E⟩", "max(ΔE)", "max(r)", "basis", "time (s)", "note"],
            formats=[
                "{:>4}",
                "{:>20.12f}",
                "{:>+12.4e}",
                "{:>+12.4e}",
                "{:>4}",
                "{:>10.4f}",
                "{:>20}",
            ],
        )

        logger.log(table.header(), self.log_level)

        for self.iter in range(self.maxiter):
            t0 = time.perf_counter()
            # 2. compute the sigma vectors and subspace Hamiltonian entries of new basis vectors
            m_new = self.basis_size - self.sigma_size
            if m_new > 0:
                Bblock = self.b[:, self.sigma_size : self.basis_size]
                Sblock = self.sigma[:, self.sigma_size : self.basis_size]
                self._projected_sigma(Bblock, Sblock)
                self._update_subspace_hamiltonian(self.sigma_size, self.basis_size)
                self.sigma_size = self.basis_size

            # 3. diagonalize the subspace Hamiltonian
            Bblk = self.b[:, : self.basis_size]
            Sblk = self.sigma[:, : self.basis_size]
            lam, alpha = eigh(self.G[: self.basis_size, : self.basis_size])

            # sort eigenpair around user-specified shift
            if self.energy_shift is not None:
                idx = np.argsort(np.abs(lam - self.energy_shift))
                lam = lam[idx]
                alpha = alpha[:, idx]

            self.lam[: self.basis_size] = lam

            # 4. residuals for first nroot
            ar = alpha[:, : self.nroot]  # (basis_size, nroot)
            lamr = lam[: self.nroot]  # (nroot,)

            # build residual vectors
            Balpha = Bblk @ ar  # (size, nroot)
            Salpha = Sblk @ ar  # (size, nroot)
            R = Salpha - Balpha * lamr[np.newaxis, :]
            rnorms = norm(R, axis=0)
            if len(self._proj_out):
                rproj = R.copy()
                self.do_project_out(rproj)
                rproj_norms = norm(rproj, axis=0)
                r_delta = np.abs(rnorms - rproj_norms)
            else:
                r_delta = None

            # norms & convergence
            avg_e = lamr.mean()
            max_de = np.max(np.abs(lamr - self.lam_old[: self.nroot]))
            max_r = rnorms.max()

            # A full basis removes the need for an energy comparison. Always
            # check the returned vectors with a fresh H action, since rotating
            # stored sigma vectors through restarts can accumulate roundoff.
            full = self.basis_size == dimension
            if full or (max_de < self.e_tol and max_r < self.r_tol):
                self._projected_sigma(Balpha, Salpha)
                R = Salpha - Balpha * lamr
                max_r = norm(R, axis=0).max()
                self.converged = bool(max_r < self.r_tol)
                if not self.converged:
                    logger.log(
                        f"Recomputed maximum residual {max_r:.4e} exceeds tolerance {self.r_tol:.4e}.",
                        self.log_level,
                    )
                if self.converged or full:
                    break
            if self.iter == self.maxiter - 1:
                break
            self.lam_old[: self.nroot] = lamr

            # Precondition only the residuals needed for expansion.
            denom = lamr - self.h_diag[:, np.newaxis]
            mask = np.abs(denom) > self.preconditioner_denom_threshold
            R[~mask] = 0.0
            np.divide(R, denom, out=R, where=mask)

            # 5. collapse if we cannot add more vectors
            if self.basis_size + self.nroot > self.max_subspace_size:
                self._collapse(alpha)

            # 6. Orthogonalize only against the active basis after collapse.
            to_add = min(self.nroot, dimension - self.basis_size)
            added = self.add_rows_and_orthonormalize(
                self.b[:, : self.basis_size],
                R[:, :to_add],
                self.b[:, self.basis_size :],
            )
            self.basis_size += added
            # if we couldn't add enough, fill with random orthogonal vectors
            msg = ""
            if r_delta is not None:
                if r_delta.max() > 1e-9:
                    msg += f"r leakage {r_delta.max():.2e}"

            if added < to_add:
                added2 = self._add_random_vectors(to_add - added)
                sep = ", " if msg else ""
                msg += f"{sep}+{added2} rand"

            t1 = time.perf_counter()

            logger.log(
                table.row(
                    self.iter, avg_e, max_de, max_r, self.basis_size, t1 - t0, msg
                ),
                self.log_level,
            )

        logger.log(table.footer(), self.log_level)

        # Save a private restart basis. Later solves overwrite self.lam in place.
        self.basis_size = self.nroot
        self.b[:, : self.nroot] = Balpha
        self.sigma_size = 0
        self._executed = True
        return self.lam[: self.nroot].copy(), Balpha

    def _update_subspace_hamiltonian(self, start, end):
        """
        Fill the rows and columns start:end of the subspace Hamiltonian G.
        """
        C = self._overlap(self.b[:, :end], self.sigma[:, start:end])
        self.G[:end, start:end] = C
        self.G[start:end, :start] = C[:start].T.conj()
        new = self.G[start:end, start:end]
        self.G[start:end, start:end] = 0.5 * (new + new.T.conj())

    def _collapse(self, alpha):
        """
        collapse both b and sigma down to collapse_size using alpha:
            new_b = b[:, :basis_size] @ alpha[:, :collapse_size]
        The collapsed vectors are Ritz vectors, so the subspace Hamiltonian
        becomes the diagonal matrix of their Ritz values.
        """
        k = min(self.collapse_size, self.basis_size)
        Bblk = self.b[:, : self.basis_size]
        self.orthonormality_check(
            Bblk,
            f"\nBefore collapse: Checking orthonormality of Bblk with size {Bblk.shape[1]}",
        )
        Sblk = self.sigma[:, : self.basis_size]
        newB = Bblk @ alpha[:, :k]
        newS = Sblk @ alpha[:, :k]
        # overwrite
        self.b[:, :k] = newB
        self.sigma[:, :k] = newS
        self.G[:k, :k] = np.diag(self.lam[:k])
        self.basis_size = k
        self.sigma_size = k
        self.orthonormality_check(
            newB,
            f"\nAfter collapse: Checking orthonormality of newB with size {newB.shape[1]}",
        )

    def _overlap(self, A, B):
        """
        Return A^H B, summed over blocks of rows.
        Blocking helps reduce the accumulated numerical noise.
        """
        n = self.overlap_block_rows
        out = 0
        for start in range(0, len(B), n):
            out += A[start : start + n].T.conj() @ B[start : start + n]
        return out

    def _add_random_vectors(self, n):
        """Append up to n random vectors to the basis. Returns the number added."""
        if np.issubdtype(self.dtype, np.complexfloating):
            # uniform distribution on unit disc around 0 in complex plane
            temp = np.sqrt(self._rng.uniform(0, 1, size=(self.size, n))) * np.exp(
                1j * self._rng.uniform(0, 2 * np.pi, size=(self.size, n))
            )
        else:
            temp = self._rng.uniform(-1.0, 1.0, size=(self.size, n))
        added = self.add_rows_and_orthonormalize(
            self.b[:, : self.basis_size], temp, self.b[:, self.basis_size :]
        )
        self.basis_size += added
        return added

    def add_rows_and_orthonormalize(
        self, A_existing: np.ndarray, B_candidates: np.ndarray, A_slots: np.ndarray
    ) -> int:
        """
        Add candidate column vectors from B_candidates into A_slots, using iterative orthogonalization per vector.
        Returns the number of columns added.
        """
        n_cand = B_candidates.shape[1]
        cap = A_slots.shape[1]
        if n_cand > cap:
            raise ValueError(f"Cannot add {n_cand} candidates into {cap} slots")

        added = 0
        for j in range(n_cand):
            v0 = B_candidates[:, j].copy()
            slots_filled = A_slots[:, :added]
            success, vnew = self._add_row_and_orthonormalize(
                A_existing, slots_filled, v0
            )
            if success:
                A_slots[:, added] = vnew
                added += 1

        return added

    def _add_row_and_orthonormalize(
        self, A_existing: np.ndarray, A_new: np.ndarray, v: np.ndarray
    ) -> tuple[bool, np.ndarray]:
        """
        Attempt to orthonormalize vector v against the existing basis A_existing
        and any already accepted vectors in A_new (columns). Returns (success, v),
        where v is normalized if success is True.
        """
        # Work on the candidate copy. Projecting after normalization also
        # prevents roundoff in a fully excluded guess becoming a unit vector.
        bases = [A for A in (self._proj_out.T, A_existing, A_new) if A.shape[1] > 0]
        max_cycles = 10

        # vector discarding is decided based on orthonormality instead of size
        normv = np.sqrt(self._overlap(v, v).real)
        # guard true division by zero only
        if normv == 0.0:
            return False, v
        v /= normv

        for cycle in range(max_cycles):
            for A in bases:
                v[: len(A)] -= A @ self._overlap(A, v[: len(A)])

            # compute norm and discard if too small
            normv = np.sqrt(self._overlap(v, v).real)
            if normv < self.schmidt_discard_threshold:
                return False, v

            # normalize
            v /= normv

            # check normalization and orthogonality
            max_overlap = max(
                (np.abs(self._overlap(A, v[: len(A)])).max() for A in bases),
                default=0.0,
            )
            norm_error = abs(self._overlap(v, v) - 1.0)
            if (
                max_overlap < self.schmidt_orthogonality_threshold
                and norm_error < self.schmidt_orthogonality_threshold
            ):
                return True, v

        # failed to orthonormalize within max_cycles
        return False, v

    def orthonormality_check(
        self, b: np.ndarray, msg: str = "Orthonormality check failed."
    ):
        """
        Check if the columns of b are orthonormal.
        """
        S = self._overlap(b, b)
        if not np.allclose(S, np.eye(b.shape[1]), atol=1e-11, rtol=0):
            logger.log_warning(f"{msg}")
            logger.log_warning(
                f"Largest deviation from orthonormality: {np.max(np.abs(S - np.eye(S.shape[0])))}"
            )
            logger.log_warning(f"S = {S}")
            raise ValueError(msg)

    def _print_information(self):
        logger.log("\nDavidson-Liu solver configuration:", self.log_level)
        logger.log(f"  Size of the space:        {self.size}", self.log_level)
        logger.log(f"  Number of roots:          {self.nroot}", self.log_level)
        logger.log(
            f"  Maximum size of subspace: {self.max_subspace_size}", self.log_level
        )
        logger.log(f"  Size of collapsed space:  {self.collapse_size}", self.log_level)
        logger.log(f"  Energy convergence:       {self.e_tol}", self.log_level)
        logger.log(f"  Residual convergence:     {self.r_tol}", self.log_level)
        if self.energy_shift is not None:
            logger.log(
                f"  Target eigenval shift:    {self.energy_shift}", self.log_level
            )
        logger.log(f"  Maximum iterations:       {self.maxiter}\n", self.log_level)
