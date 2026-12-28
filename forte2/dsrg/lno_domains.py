"""DSRG-MRPT2 energies and natural orbitals of localized orbitals in local domains."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from forte2 import integrals
from forte2.data import ANGSTROM_TO_BOHR

from .utils import renormalize_3index

# Atoms this close (in bohr) to the center of an orbital are in its domain.
_DOMAIN_RADIUS = 3.0 * ANGSTROM_TO_BOHR
# Pairs closer than this are too close for the dipole approximation.
_DIPOLE_DISTANCE = 4.0 * ANGSTROM_TO_BOHR
# Pairs with a dipole energy of at least this fraction of the cutoff are candidates.
_DIPOLE_MARGIN = 0.1
# Atoms with at least this population of an orbital carry it.
_CARRIER_POPULATION = 0.02


@dataclass
class _Domain:
    """
    The orbitals that interact with one localized core orbital, the target.

    Attributes
    ----------
    partners : NDArray
        The indices of the localized core orbitals in the domain, the target first.
    with_active : bool
        Whether the amplitudes with one active index are included.
    atoms : NDArray
        The atoms whose auxiliary functions fit the integrals.
    C_virt : NDArray | None
        The virtual orbitals, orthonormal. None before `_LocalPT2.refine`.
    correction : float
        The estimated energy of what the domain leaves out.
    """

    partners: NDArray
    with_active: bool
    atoms: NDArray
    C_virt: NDArray | None = None
    correction: float = 0.0


@dataclass
class _DomainResult:
    """
    The contributions of one target.

    The densities are in the basis of the core and virtual orbitals of the domain. They
    are those of `dsrg_lno._lno_densities`, without the blocks of amplitudes that do not
    involve two core or virtual indices next to the target. The last one is a row of the
    core density of the amplitudes with one core and one active index.
    """

    energy: float
    hbar1: NDArray
    D_core: NDArray
    D_virt: NDArray
    D_active_row: NDArray


def _amplitude_factors(d, s):
    """The factors (1 - exp(-s d^2)) / d and 1 + exp(-s d^2)."""
    x = np.exp(-s * d**2)
    small = np.abs(d) < 1e-6
    return np.where(small, s * d, (1.0 - x) / np.where(small, 1.0, d)), 1.0 + x


class _LocalPT2:
    """
    The energy of the ccvv, cavv, and ccav amplitudes, one localized orbital at a time.

    The energy is linear in the amplitudes, so it is a sum over the localized core
    orbitals (targets). The amplitudes of a target are computed with the semicanonical
    orbitals of its domain, which gives the exact energy if the domain has all orbitals.

    A domain is found in two steps. Dipole-dipole energies give the candidates. Their
    amplitudes with the diagonal elements of the Fock matrix, which need no iterations or
    sums over other orbitals, give the pairs to keep, the natural virtual orbitals to
    keep, and the energy of everything else.

    Parameters
    ----------
    pt2 : LNO_DSRG_MRPT3
        The calculation, with the orbitals of the current reference.
    eps : dict[str, NDArray]
        The semicanonical orbital energies.
    cumulants : dict[str, NDArray]
        The cumulants of the reference.
    C_loc : NDArray
        The localized core orbitals.
    """

    def __init__(self, pt2, eps, cumulants, C_loc):
        self.system = pt2.system
        self.fock_builder = pt2.system.fock_builder
        self.s = pt2.flow_param
        self.S = self.system.ints_overlap()
        self.C_loc = C_loc
        self.C_core = pt2._C_semican[:, pt2.core]
        self.C_actv = pt2._C_semican[:, pt2.actv]
        self.C_virt = pt2._C_semican[:, pt2.virt]
        self.eps = eps
        self.gamma1, self.eta1 = cumulants["gamma1"], cumulants["eta1"]
        X = self.C_core.T @ self.S @ C_loc
        self.F_loc = X.T @ (eps["c"][:, None] * X)

    # Domains

    def candidates(self, cutoff):
        """The domains to consider, one per target, without virtual orbitals."""
        nc = self.C_loc.shape[1]
        natoms = self.system.natoms
        if cutoff == 0:
            order = [np.r_[i, np.delete(np.arange(nc), i)] for i in range(nc)]
            return [_Domain(partners, True, np.arange(natoms)) for partners in order]

        dipoles = integrals.emultipole1(self.system)[1:]
        core = [self._sites(self.C_loc[:, [i]], dipoles) for i in range(nc)]
        transitions = [
            self._transition_dipoles(self.C_loc[:, i], self.F_loc[i, i], near, dipoles)
            for i, (_, near) in enumerate(core)
        ]
        active = []
        if self.C_actv.shape[1] > 0:
            # The occupations of the active orbitals do not enter: an empty or a doubly
            # occupied one still contributes to the effective Hamiltonian.
            active_sites, near_active = self._sites(self.C_actv, dipoles)
            active = [
                self._transition_dipoles(C, e, near_active, dipoles)
                for C, e in zip(self.C_actv.T, self.eps["a"])
            ]

        threshold = _DIPOLE_MARGIN * cutoff

        def interaction(first, second, sites1, sites2):
            """The dipole energy at the shortest distance, and whether it matters."""
            r = sites2[None] - sites1[:, None]
            r = r.reshape(-1, 3)[np.argmin(np.linalg.norm(r, axis=2))]
            if np.linalg.norm(r) < _DIPOLE_DISTANCE:
                return 0.0, True
            e = sum(self._dipole_energy(first, x, r) for x in second)
            return e, abs(e) >= threshold

        energies = np.zeros((nc, nc))
        keep = np.eye(nc, dtype=bool)
        for i in range(nc):
            for j in range(i):
                energies[i, j], keep[i, j] = interaction(
                    transitions[i], [transitions[j]], core[i][0], core[j][0]
                )
        energies += energies.T
        keep |= keep.T

        domains = []
        for i in range(nc):
            partners = np.flatnonzero(keep[i])
            partners = np.r_[i, partners[partners != i]]
            atoms = np.any([core[j][1] for j in partners], axis=0)
            with_active = bool(active) and bool(
                interaction(transitions[i], active, core[i][0], active_sites)[1]
            )
            if with_active:
                atoms = atoms | near_active
            domains.append(
                _Domain(
                    partners,
                    with_active,
                    np.flatnonzero(atoms),
                    correction=float(np.sum(energies[i, ~keep[i]])),
                )
            )
        return domains

    def _sites(self, C, dipoles):
        """
        The positions of a set of orbitals, and the atoms near them.

        A localized orbital has one position, its center. An orbital that extends beyond
        the atoms around its center has those of all atoms that carry it, and so does a
        set of several orbitals.

        Returns
        -------
        sites : NDArray
            The positions, shape (n, 3).
        near : NDArray
            Whether each atom is near.
        """
        positions = np.asarray(self.system.atomic_positions)

        def is_near(sites):
            r = np.linalg.norm(positions[:, None] - sites[None], axis=2)
            near = np.any(r < _DOMAIN_RADIUS, axis=1)
            near[np.argmin(r, axis=0)] = True
            return near

        weights = C * (self.S @ C)
        populations = np.array([weights[i:j].sum(axis=0) for i, j in self._ao_ranges()])
        carriers = np.any(np.abs(populations) > _CARRIER_POPULATION, axis=1)
        if C.shape[1] == 1:
            center = np.array([[C[:, 0] @ m @ C[:, 0] for m in dipoles]])
            near = is_near(center)
            if np.all(near[carriers]):
                return center, near
        carriers[np.argmax(np.abs(populations), axis=0)] = True
        return positions[carriers], is_near(positions[carriers])

    def _transition_dipoles(self, C, energy, near, dipoles):
        """
        The dipoles from an orbital to the virtual orbitals of the atoms near it, and the
        energies of these transitions.
        """
        C_virt, e_v = self._virtual_domain(near)
        return np.array([C @ m @ C_virt for m in dipoles]).T, energy - e_v

    def _ao_ranges(self):
        return np.array(self.system.basis.center_first_and_last)

    def _dipole_energy(self, first, second, r):
        """The pair energy of two sets of transition dipoles at a distance r."""
        (t1, e1), (t2, e2) = first, second
        n = np.linalg.norm(r)
        V = (t1 @ t2.T - 3.0 * np.outer(t1 @ r, t2 @ r) / n**2) / n**3
        f, g = _amplitude_factors(e1[:, None] + e2, self.s)
        return 2.0 * np.sum(V**2 * f * g)

    def _virtual_domain(self, atoms):
        """Semicanonical virtual orbitals spanned by the projected AOs of atoms."""
        P = self.C_virt.T @ self.S
        P /= np.maximum(np.linalg.norm(P, axis=0), 1e-300)
        aos = np.concatenate([np.arange(i, j) for i, j in self._ao_ranges()[atoms]])
        Q, sigma, _ = np.linalg.svd(P[:, aos], full_matrices=False)
        return self._semicanonical(self.C_virt @ Q[:, sigma > 1e-3])

    def _semicanonical(self, C):
        """Rotate virtual orbitals so that their Fock matrix is diagonal."""
        X = self.C_virt.T @ self.S @ C
        e, W = np.linalg.eigh(X.T @ (self.eps["v"][:, None] * X))
        return C @ W, e

    def _integrals(self, domain, C_virt):
        """
        B[p,q,Q] with p a core orbital of the domain and q an active or virtual one, and
        with p active and q virtual.
        """
        C_core = self.C_loc[:, domain.partners]
        C_actv = self.C_actv if domain.with_active else self.C_actv[:, :0]
        nc, na = C_core.shape[1], C_actv.shape[1]
        B = self.fock_builder.B_tensor_local_fit(
            np.hstack((C_core, C_actv)), np.hstack((C_actv, C_virt)), domain.atoms
        )
        blocks = (B[:, :nc, :na], B[:, :nc, na:], B[:, nc:, na:])
        return tuple(np.ascontiguousarray(X.transpose(1, 2, 0)) for X in blocks)

    def refine(self, domain, small, cutoff, virtual_cutoff):
        """
        Reduce a domain to the pairs and virtual orbitals that matter.

        Parameters
        ----------
        domain : _Domain
            One of the `candidates`.
        small : NDArray
            Amplitudes of the target with a single virtual index, shape (nvirt, n), in
            the semicanonical virtual orbitals.
        cutoff : float
            Keep pairs with an estimated energy of at least this value.
        virtual_cutoff : float
            Keep natural virtual orbitals with an occupation of at least this value.

        Returns
        -------
        B, e_v
            The integrals in the final domain and the energies of its virtual orbitals,
            for `solve`.
        """
        if cutoff == 0 and virtual_cutoff == 0:
            domain.C_virt = self.C_virt
            return self._integrals(domain, self.C_virt), self.eps["v"]
        if cutoff == 0:
            C, e = self.C_virt, self.eps["v"]
        else:
            mask = np.zeros(self.system.natoms, dtype=bool)
            mask[domain.atoms] = True
            C, e = self._virtual_domain(mask)
        B = self._integrals(domain, C)
        total, size, active_size, D = self._estimate(domain, B, e)

        keep = size >= cutoff
        keep[0] = True
        domain.with_active &= bool(active_size >= cutoff)
        if virtual_cutoff > 0:
            L = (C.T @ self.S @ self.C_virt) @ small
            occ, W = np.linalg.eigh(D(keep, domain.with_active) + 2.0 * L @ L.T)
            nkeep = max(1, int(np.sum(occ >= virtual_cutoff)))
            W = W[:, ::-1][:, :nkeep]
            e, X = np.linalg.eigh(W.T @ (e[:, None] * W))
            W = W @ X
            C = C @ W
            B_ca, B_cv, B_av = B
            B = (B_ca, np.matmul(W.T, B_cv), np.matmul(W.T, B_av))

        domain.partners = domain.partners[keep]
        B = (B[0][keep], B[1][keep], B[2])
        domain.C_virt = C
        domain.correction += total - self._estimate(domain, B, e)[0]
        return B, e

    def _estimate(self, domain, B, e_v):
        """
        Energies with the diagonal elements of the Fock matrix in the core orbitals.

        Returns
        -------
        energy : float
            The energy of the target.
        size : NDArray
            The size of the energy with each partner.
        active_size : float
            The size of the energy of all amplitudes with an active index.
        virtual_density : callable
            Gives the virtual density of selected amplitudes.

        Notes
        -----
        The sizes are upper bounds that do not depend on the occupations of the active
        orbitals. Amplitudes that do not contribute to the energy because an active
        orbital is empty or doubly occupied still enter the effective Hamiltonian.
        """
        B_ca, B_cv, B_av = B
        f = np.diag(self.F_loc)[domain.partners]
        e_a = self.eps["a"]
        actives = range(len(e_a) if domain.with_active else 0)

        def density(T):
            return 2.0 * (T @ T.T + T.T @ T)

        energy, size, active_size = 0.0, np.zeros(len(f)), 0.0
        D_pairs, D_pairs_active = [], []
        for j in range(len(f)):
            V = B_cv[0] @ B_cv[j].T
            t, r = _amplitude_factors(f[0] + f[j] - e_v[:, None] - e_v, self.s)
            e = np.sum(V * r * t * (2.0 * V - V.T))
            energy += e
            size[j] = abs(e)
            D_pairs.append(density(V * t))
            if domain.with_active:
                # [u,a] of (iu|ja) and (ju|ia)
                V1, V2 = B_ca[0] @ B_cv[j].T, B_ca[j] @ B_cv[0].T
                t, r = _amplitude_factors(f[0] + f[j] - e_a[:, None] - e_v, self.s)
                X = (V1 * r) @ (t * (2.0 * V1 - V2)).T
                X += (V2 * r) @ (t * (2.0 * V2 - V1)).T
                energy += 0.5 * np.sum(X * self.eta1)
                e = np.sum(np.abs(np.diag(X)))  # eta1 is at most 2
                size[j] = max(size[j], e)
                active_size += e
                T = np.vstack((V1 * t, V2 * t))
                D_pairs_active.append(2.0 * T.T @ T)

        H, S, D_active = [], [], np.zeros((len(e_v),) * 2)
        for u in actives:
            V = B_cv[0] @ B_av[u].T
            t, r = _amplitude_factors(f[0] + e_a[u] - e_v[:, None] - e_v, self.s)
            H.append(V * r)
            S.append(t * (2.0 * V - V.T))
            D_active += density(V * t)
        for u in actives:
            for v in actives:
                X = np.vdot(H[u], S[v])
                energy += self.gamma1[u, v] * X
                if u == v:
                    active_size += 2.0 * abs(X)  # gamma1 is at most 2

        def virtual_density(keep, with_active):
            D = sum(D_pairs[j] for j in np.flatnonzero(keep))
            if with_active:
                D = D + sum(D_pairs_active[j] for j in np.flatnonzero(keep)) + D_active
            return D

        return energy, size, active_size, virtual_density

    # Energies

    def solve(self, domain, B=None, e_v=None):
        """
        The energy, effective Hamiltonian, and densities of a target.

        `B` and `e_v` are what `refine` returned, if the reference has not changed since.
        """
        s, e_a = self.s, self.eps["a"]
        nc, nv = len(domain.partners), domain.C_virt.shape[1]
        na = len(e_a)
        C_virt = domain.C_virt
        if B is None:
            C_virt, e_v = self._semicanonical(domain.C_virt)
            B = self._integrals(domain, C_virt)
        e_c, Y = np.linalg.eigh(self.F_loc[np.ix_(domain.partners, domain.partners)])
        x = Y[0]  # the target
        B_ca, B_cv, B_av = B
        B_cv = np.tensordot(Y.T, B_cv, axes=1)

        def renormalize(V, e, *eps):
            """
            Renormalized integrals and amplitudes of V[k,...]. `e` is the energy of the
            index that V does not carry.
            """
            H, T = np.array(V, order="C"), np.array(V, order="C")
            renormalize_3index(H, T, e, *eps, s)
            return H, T

        def project(X):
            """Project the first index on the target."""
            return np.tensordot(x[: len(X)], X, axes=1)

        E, hbar1 = 0.0, np.zeros((na, na))
        D_virt = np.zeros((nv, nv))

        # ccvv, with V[k,j,a,b] = V[j,k,b,a] for the pairs with k > j
        B_flat = B_cv.reshape(nc * nv, -1)
        Hs, Ts = np.zeros((2, nc, nv, nv))
        for j in range(nc):
            V = (B_flat[: (j + 1) * nv] @ B_cv[j].T).reshape(j + 1, nv, nv)
            H, T = renormalize(V, e_c[j], e_c[: j + 1], e_v, e_v)
            Hs[j] += project(H)
            Ts[j] += project(T)
            Hs[:j] += x[j] * H[:j].transpose(0, 2, 1)
            Ts[:j] += x[j] * T[:j].transpose(0, 2, 1)
        for H, T in zip(Hs, Ts):
            E += np.sum(H * (2.0 * T - T.T))
            D_virt += T @ T.T + T.T @ T
        Ts = Ts.reshape(nc, -1)
        D_core = Ts @ Ts.T

        row = np.zeros(nc)
        if domain.with_active:
            # cavv
            Hs, Ts = np.empty((2, na, nv, nv))
            for u in range(na):
                V = (B_flat @ B_av[u].T).reshape(nc, nv, nv)
                H, T = renormalize(V, e_a[u], e_c, e_v, e_v)
                Hs[u], Ts[u] = project(H), project(T)
                row += T.reshape(nc, -1) @ Ts[u].ravel()
                D_virt += Ts[u] @ Ts[u].T + Ts[u].T @ Ts[u]
            Ss = 2.0 * Ts - Ts.transpose(0, 2, 1)
            X = Hs.reshape(na, -1) @ Ss.reshape(na, -1).T
            E += np.sum(X * self.gamma1)
            hbar1 += 0.5 * X.T

            # ccav, with the target as the first or the second core index
            B_ca = np.tensordot(Y.T, B_ca, axes=1)
            T_ccav = np.empty((nc, 2, na, nv))
            for j in range(nc):
                V1 = (B_ca.reshape(nc * na, -1) @ B_cv[j].T).reshape(nc, na, nv)
                V2 = (B_flat @ B_ca[j].T).reshape(nc, nv, na).transpose(0, 2, 1)
                H1, T1 = map(project, renormalize(V1, e_c[j], e_c, e_a, e_v))
                H2, T2 = map(project, renormalize(V2, e_c[j], e_c, e_a, e_v))
                X = H1 @ (2.0 * T1 - T2).T + H2 @ (2.0 * T2 - T1).T
                E += 0.5 * np.sum(X * self.eta1)
                hbar1 -= 0.25 * X
                D_virt += T1.T @ T1 + T2.T @ T2
                T_ccav[j] = T1, T2
            T_ccav = T_ccav.reshape(nc, -1)
            D_core += T_ccav @ T_ccav.T

        # back to the localized core orbitals and to the virtual orbitals as given
        X = C_virt.T @ self.S @ domain.C_virt
        return _DomainResult(
            energy=E + domain.correction,
            hbar1=hbar1,
            D_core=2.0 * Y @ D_core @ Y.T,
            D_virt=2.0 * X.T @ D_virt @ X,
            D_active_row=2.0 * Y @ row,
        )
