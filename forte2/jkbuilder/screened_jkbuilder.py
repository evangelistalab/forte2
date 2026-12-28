from threading import Lock

import numpy as np
import scipy as sp

from forte2 import integrals
from forte2.helpers import logger, parallel
from forte2.helpers.matrix_functions import (
    cholesky_pd,
    invsqrt_matrix,
    print_metric_info,
)
from forte2.lib import ints

from .jkbuilder import FockBuilder

# The size in bytes that the largest temporary array of a contraction aims for.
_JK_BUFFER = 2 * 1024**3
_TRANSFORM_BUFFER = 128 * 1024**2
# Half transforms that multiply at least this many numbers run in parallel.
_PARALLEL_SIZE = 10**8


class FockBuilderScreened(FockBuilder):
    r"""
    Fock builder that stores the three-center integrals of significant AO pairs only.

    A product :math:`\mu\nu` of basis functions far apart is negligible, so the number
    of significant pairs grows linearly with the size of a large molecule. A pair of
    shells is kept if any of its products has :math:`\sqrt{(\mu\nu|\mu\nu)}`, evaluated
    with density fitting, of at least ``screening_tol``. Zero keeps all pairs. The
    integrals of a pair are stored once, for :math:`\mu \geq \nu`.

    Parameters
    ----------
    system : System
        The system for which to build the Fock matrix. It needs an auxiliary basis.
    screening_tol : float, optional, default=1e-6
        The smallest :math:`\sqrt{(\mu\nu|\mu\nu)}` to keep, in atomic units.
        The errors of many small pairs add up in the Coulomb energy, so a value that is
        good enough for correlation energies can be too large for the SCF energy.

    Attributes
    ----------
    npairs : int
        The number of stored pairs of basis functions, at most nbf * (nbf + 1) / 2.
        Computed with the integrals, on first use.

    Notes
    -----
    The integrals are stored either as :math:`B^Q_{\mu\nu} = \sum_P (M^{-1/2})_{QP}
    (P|\mu\nu)`, which all methods of `FockBuilder` use, or as :math:`(P|\mu\nu)`, which
    `B_tensor_local_fit` uses. Calling a method that needs the other form converts them
    in place. Methods that need the same form can run in different threads at the same
    time once `prepare` has been called for that form.
    """

    def __init__(self, system, screening_tol=1e-6):
        if system.auxiliary_basis is None or system.cholesky_tei:
            raise ValueError("Integral screening requires an auxiliary basis.")
        if not screening_tol >= 0:
            raise ValueError(
                f"screening_tol must be non-negative, got {screening_tol}."
            )
        super().__init__(system, store_B_nPm=False)
        self.naux = system.naux
        self.screening_tol = screening_tol
        self._data = None  # (npairs, naux)
        self._is_fitted = None
        self._lock = Lock()

    @property
    def B_Pmn(self):
        raise AttributeError("FockBuilderScreened does not store the full B tensor.")

    @property
    def npairs(self):
        self._build()
        return self._data.shape[0]

    def prepare(self, fitted=True):
        """Compute the integrals if needed, and convert them to B or to (P|mn)."""
        with self._lock:
            self._build()
            if self._is_fitted == fitted:
                return
            if not fitted:
                self._check_local_fit()
            # If this is interrupted, some integrals are converted and some are not.
            # Leave none behind, so that the next call computes them again.
            data, self._data = self._data, None
            step = self._batch(self.naux, _TRANSFORM_BUFFER)
            for i0 in range(0, len(data), step):
                if fitted:
                    self._fit(data[i0 : i0 + step])
                else:
                    self._unfit(data[i0 : i0 + step])
            self._data, self._is_fitted = data, fitted

    @staticmethod
    def _batch(row_size, buffer):
        """The number of rows of doubles that fit in a buffer."""
        return max(1, buffer // (8 * row_size))

    def _check_local_fit(self):
        if self.metric_ortho_rtol is not None:
            raise NotImplementedError("Local fitting requires df_ortho_rtol=None.")

    # Integrals

    def _build(self):
        if self._data is not None:
            return
        self._build_metric()
        basis = self.system.basis
        centers = basis.center_first_and_last_shell
        offsets = np.asarray(basis.shell_offsets)
        shell_of = np.repeat(np.arange(basis.nshells), np.diff(offsets))
        candidates = self._candidate_shells()

        data = np.empty((0, self.naux))
        rows, cols, npairs = [], [], 0
        for s0, s1 in centers:
            # the partners of the shells of this atom, in runs of consecutive shells
            partners = np.flatnonzero(np.any(candidates[s0:s1, :s1], axis=0))
            for run in np.split(partners, np.flatnonzero(np.diff(partners) > 1) + 1):
                m0, m1, n0, n1 = offsets[[s0, s1, run[0], run[-1] + 1]]
                m, n = (x.ravel() for x in np.mgrid[m0:m1, n0:n1])
                sm, sn = shell_of[m], shell_of[n]
                keep = np.flatnonzero((m >= n) & candidates[sm, sn])
                m, n, sm, sn = m[keep], n[keep], sm[keep], sn[keep]

                Pmn = self._int3c((s0, s1), (run[0], run[-1] + 1))
                B = np.ascontiguousarray(Pmn.reshape(self.naux, -1).T[keep])
                del Pmn
                self._fit(B)
                norm = np.sqrt(np.einsum("ij,ij->i", B, B))
                largest = np.zeros((s1 - s0, run[-1] + 1 - run[0]))
                pair = (sm - s0, sn - run[0])
                np.maximum.at(largest, pair, norm)
                keep = largest[pair] >= self.screening_tol

                end = npairs + int(np.sum(keep))
                # Growing the array in place needs no second copy of the integrals.
                data.resize((end, self.naux), refcheck=False)
                np.compress(keep, B, axis=0, out=data[npairs:end])
                rows.append(m[keep])
                cols.append(n[keep])
                npairs = end

        self._rows, self._cols = np.concatenate(rows), np.concatenate(cols)
        self._index_partners(npairs)
        self._data, self._is_fitted = data, True
        logger.log_info1(
            f"[FockBuilderScreened]: {npairs} of {self.nbf * (self.nbf + 1) // 2} AO "
            f"pairs above {self.screening_tol:.1e}, {self._data.nbytes / 1024**3:.2f} GB"
        )

    def _candidate_shells(self):
        """
        The pairs of shells that may be significant, shape (nshells, nshells).

        A product of two primitives has the prefactor exp(-a b R^2 / (a + b)), which is
        largest for the most diffuse ones. The margin covers the other factors.
        """
        basis = self.system.basis
        shells = [basis[i] for i in range(basis.nshells)]
        a = np.array([np.min(shell.exponents) for shell in shells])
        x = np.array([shell.center for shell in shells])
        R2 = np.sum((x[:, None] - x[None]) ** 2, axis=2)
        prefactor = np.exp(-np.outer(a, a) / np.add.outer(a, a) * R2)
        return prefactor >= 1e-3 * min(self.screening_tol, 1.0)

    def _int3c(self, shells1, shells2):
        """The integrals (P|mn) with m and n in the given ranges of shells."""
        basis, aux = self.system.basis, self.system.auxiliary_basis
        slices = [(0, aux.nshells), shells1, shells2]
        backend = integrals._choose_backend(
            max(basis.max_l, aux.max_l), self.system.integral_backend
        )
        if backend == "libint2":
            return ints.coulomb_3c_by_shell(aux, basis, basis, slices)
        computer = integrals.CInt3cBySlice(self.system)
        return computer.compute(slices, np.zeros(computer._get_shape(slices)))

    def _index_partners(self, npairs):
        """For each m, all n with a stored pair mn, and the row where it is stored."""
        off = self._rows != self._cols
        m = np.concatenate((self._rows, self._cols[off]))
        n = np.concatenate((self._cols, self._rows[off]))
        row = np.concatenate((np.arange(npairs), np.flatnonzero(off)))
        order = np.lexsort((n, m))
        ends = np.cumsum(np.bincount(m, minlength=self.nbf))[:-1]
        self._partners = list(zip(np.split(n[order], ends), np.split(row[order], ends)))

    # Metric

    def _build_metric(self):
        M = integrals.coulomb_2c(self.system, self.system.auxiliary_basis)
        if self.metric_ortho_rtol is not None:
            self._X, _, info = invsqrt_matrix(M, rtol=self.metric_ortho_rtol)
            print_metric_info(info, "Density fitting Coulomb metric (P|Q)")
            return
        try:
            self._L = np.asfortranarray(cholesky_pd(M))
        except sp.linalg.LinAlgError:
            raise ValueError(
                "Density fitting Coulomb metric (P|Q) is not positive definite.\n"
                "Please set df_ortho_rtol to a small positive value to orthogonalize "
                "the metric."
            )

    def _fit(self, rows):
        """(mn|P) -> B[mn,Q], in place, for a C-contiguous array of rows."""
        if self.metric_ortho_rtol is not None:
            rows[:] = rows @ self._X.T
        else:
            sp.linalg.blas.dtrsm(1.0, self._L, rows.T, lower=1, overwrite_b=1)

    def _unfit(self, rows):
        """B[mn,Q] -> (mn|P), in place, for a C-contiguous array of rows."""
        sp.linalg.blas.dtrmm(1.0, self._L, rows.T, lower=1, overwrite_b=1)

    def _apply_metric_transpose(self, y):
        """Contract the first index of y with the transpose of M^{-1/2}."""
        if self.metric_ortho_rtol is not None:
            return np.tensordot(self._X.T, y, axes=1)
        z = y.reshape(self.naux, -1)
        z = sp.linalg.solve_triangular(self._L, z, lower=True, trans="T")
        return z.reshape(y.shape)

    def build_metric_inverted_density_contraction(self, D):
        return self._apply_metric_transpose(self._contract_density(D))

    def build_metric_inverted_mo_block(self, *pairs):
        B = sum(self.B_tensor_gen_block(C1.conj(), C2) for C1, C2 in pairs)
        return self._apply_metric_transpose(B)

    build_metric_inverted_density_contraction.__doc__ = (
        FockBuilder.build_metric_inverted_density_contraction.__doc__
    )
    build_metric_inverted_mo_block.__doc__ = (
        FockBuilder.build_metric_inverted_mo_block.__doc__
    )

    # Coulomb and exchange

    def _contract_density(self, D):
        """sum_mn B[P,m,n] D[n,m]"""
        self.prepare()
        m, n = self._rows, self._cols
        return self._dot(self._data.T, np.where(m == n, D[m, n], D[m, n] + D[n, m]))

    def build_J(self, D):
        self.prepare()
        J = []
        for Di in D:
            pairs = self._dot(self._data, self._contract_density(Di))
            Ji = np.zeros((self.nbf, self.nbf), dtype=pairs.dtype)
            Ji[self._rows, self._cols] = pairs
            Ji[self._cols, self._rows] = pairs
            J.append(Ji)
        return J

    @staticmethod
    def _dot(A, v):
        """A @ v, without converting the real matrix A if v is complex."""
        if np.iscomplexobj(v):
            return A @ v.real + 1j * (A @ v.imag)
        return A @ v

    def contract_auxiliary(self, X, C1, C2):
        """
        The matrices sum_Q X[Q,k] B[Q,i,j] in two sets of orbitals, for each k.

        This is what the B tensor of the orbitals would give, without forming it.

        Parameters
        ----------
        X : NDArray
            The coefficients, shape (naux, n).
        C1, C2 : NDArray
            The coefficients of the orbitals i and j, shape (nbf, n1) and (nbf, n2).

        Returns
        -------
        NDArray
            The matrices, shape (n, n1, n2).
        """
        self.prepare()
        out = np.empty((X.shape[1], C1.shape[1], C2.shape[1]))
        for k, x in enumerate(X.T):
            M = np.zeros((self.nbf, self.nbf))
            M[self._rows, self._cols] = self._data @ x
            M[self._cols, self._rows] = M[self._rows, self._cols]
            out[k] = C1.T @ M @ C2
        return out

    def build_K(self, C):
        self.prepare()
        if not self.system.two_component:
            return [self._exchange([Ci])[0] for Ci in C]
        assert (
            len(C) == 1
        ), "C must be a list with one element for two-component systems."
        return self._exchange([C[0][: self.nbf], C[0][self.nbf :]])

    def _exchange(self, C):
        """The matrices sum_Pi (B[P] Ci)_mi (B[P] Cj)*_ni for all pairs of Ci and Cj."""
        dtype = np.result_type(*C)
        K = [np.zeros((self.nbf, self.nbf), dtype=dtype) for _ in range(len(C) ** 2)]
        width = len(C) * self.nbf * self.naux * (dtype.itemsize // 8)
        step = self._batch(width, _JK_BUFFER)
        for i0 in range(0, C[0].shape[1], step):
            Y = [self._half_transform(Ci[:, i0 : i0 + step]) for Ci in C]
            Y = [Yi.reshape(self.nbf, -1) for Yi in Y]
            Yc = [Yi.conj() if np.iscomplexobj(Yi) else Yi for Yi in Y]
            for k, (i, j) in enumerate(np.ndindex(len(C), len(C))):
                K[k] += Y[i] @ Yc[j].T
        return K

    # Transformation to molecular orbitals

    def _half_transform(self, C, aux=slice(None)):
        """Y[m,i,P] = sum_n C[n,i] (mn|P), with P in a slice of auxiliary functions."""
        data = self._data[:, aux]
        Y = np.empty((self.nbf, C.shape[1], data.shape[1]), dtype=C.dtype)

        def transform(functions):
            for m in functions:
                n, rows = self._partners[m]
                np.matmul(C[n].T, data[rows], out=Y[m])

        # Collecting the rows takes as long as the products, and only runs in parallel
        # this way. Each thread takes functions from all over the molecule.
        nworkers = 1
        if data.size * C.shape[1] >= _PARALLEL_SIZE:
            nworkers = parallel.num_workers(self.nbf)
        ntasks = 4 * nworkers if nworkers > 1 else 1
        tasks = [range(i, self.nbf, ntasks) for i in range(ntasks)]
        for _ in parallel.run_parallel(transform, tasks):
            pass
        return Y

    def _transform(self, C1, C2, ranges, out):
        """out[P,i,j] += sum_mn C1[m,i] (mn|P) C2[n,j], with P in the given ranges."""
        # the first step costs more, so it gets the smaller set of orbitals
        swap = C2.shape[1] > C1.shape[1]
        first, second = (C1, C2) if swap else (C2, C1)
        step = self._batch(self.nbf * max(1, first.shape[1]), _TRANSFORM_BUFFER)
        pos = 0
        for start, stop in ranges:
            for p0 in range(start, stop, step):
                p1 = min(p0 + step, stop)
                Y = self._half_transform(first, slice(p0, p1))
                B = second.T @ Y.reshape(self.nbf, -1)
                B = B.reshape(second.shape[1], first.shape[1], p1 - p0)
                out[pos : pos + p1 - p0] += B.transpose(
                    (2, 1, 0) if swap else (2, 0, 1)
                )
                pos += p1 - p0
        return out

    def B_tensor_gen_block(self, C1, C2):
        self.prepare()
        shape = (self.naux, C1.shape[1], C2.shape[1])
        out = np.zeros(shape, dtype=np.result_type(C1, C2))
        return self._transform(C1.conj(), C2, [(0, self.naux)], out)

    def B_tensor_gen_block_spinor(self, C1, C2):
        n = self.nbf
        B = self.B_tensor_gen_block(C1[:n], C2[:n])
        return self._transform(C1[n:].conj(), C2[n:], [(0, self.naux)], B)

    B_tensor_gen_block.__doc__ = FockBuilder.B_tensor_gen_block.__doc__
    B_tensor_gen_block_spinor.__doc__ = FockBuilder.B_tensor_gen_block_spinor.__doc__

    @staticmethod
    def _b_tensor_pair(gen_block, C1, C2, C3, C4):
        """B13 and B24, in one pass over the integrals if C3 and C4 are the same."""
        if C3 is not C4:
            return gen_block(C1, C3), gen_block(C2, C4)
        if C1 is C2:
            return (gen_block(C1, C3),) * 2
        B = gen_block(np.hstack((C1, C2)), C3)
        return B[:, : C1.shape[1]], B[:, C1.shape[1] :]

    def two_electron_integrals_gen_block(self, C1, C2, C3, C4):
        B13, B24 = self._b_tensor_pair(self.B_tensor_gen_block, C1, C2, C3, C4)
        return np.einsum("Pik,Pjl->ijkl", B13, B24, optimize=True)

    def two_electron_integrals_gen_block_spinor(self, C1, C2, C3, C4):
        B13, B24 = self._b_tensor_pair(self.B_tensor_gen_block_spinor, C1, C2, C3, C4)
        return np.einsum("Pik,Pjl->ijkl", B13, B24, optimize=True)

    two_electron_integrals_gen_block.__doc__ = (
        FockBuilder.two_electron_integrals_gen_block.__doc__
    )
    two_electron_integrals_gen_block_spinor.__doc__ = (
        FockBuilder.two_electron_integrals_gen_block_spinor.__doc__
    )

    def B_tensor_local_fit(self, C1, C2, atoms):
        r"""
        The B tensor of two sets of orbitals, fitted with the functions of some atoms.

        This is :math:`B^Q_{pq} = \sum_{P \in D} (M_D^{-1/2})_{QP} (P|pq)`, with
        :math:`D` the auxiliary functions of the given atoms and :math:`M_D` their
        Coulomb metric. The error of the integrals :math:`\sum_Q B^Q_{pq} B^Q_{rs}` is of
        second order in the fitting error.

        Parameters
        ----------
        C1, C2 : NDArray
            The coefficients of the orbitals p and q, shape (nbf, n1) and (nbf, n2).
        atoms : ArrayLike
            The indices of the atoms, without duplicates.

        Returns
        -------
        NDArray
            The B tensor, shape (naux_D, n1, n2).
        """
        atoms = np.sort(atoms)
        if len(atoms) == 0:
            raise ValueError("Local fitting requires at least one atom.")
        self.prepare(fitted=False)
        ranges = []
        for first, last in np.array(self.system.auxiliary_basis.center_first_and_last)[
            atoms
        ]:
            if ranges and ranges[-1][1] == first:
                ranges[-1][1] = last
            else:
                ranges.append([first, last])

        functions = np.concatenate([np.arange(*r) for r in ranges])
        shape = (len(functions), C1.shape[1], C2.shape[1])
        B = np.zeros(shape, dtype=np.result_type(C1, C2))
        self._transform(C1.conj(), C2, ranges, B)
        # M = L L^T, so a block of M needs the rows of L in the block
        L = self._L[functions]
        L = sp.linalg.cholesky(L @ L.T, lower=True)
        B = sp.linalg.solve_triangular(L, B.reshape(len(functions), -1), lower=True)
        return B.reshape(shape)
