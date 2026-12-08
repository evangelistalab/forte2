from forte2.lib import cpp_helpers
from forte2.jkbuilder import RestrictedMOIntegrals
import numpy as np
from itertools import combinations, product
from .mutual_correlation import _subspaces

#generate index maps for the 1, 2RDM and 2-electron integral V, which use different indexing conventions
def _fragment_index_maps(ci, orbital_fragments):

    frag_orbs, global_subs, local_subs = _subspaces(
        *orbital_fragments,
        rdm_orbitals=ci.mo_space.active_indices,
    )

    nlocal = len(frag_orbs)
    local_to_global = np.empty(nlocal, dtype=int)
    local_to_fragment = np.empty(nlocal, dtype=int)

    for frag_id, (global_sub, local_sub) in enumerate(zip(global_subs, local_subs)):
        for g, l in zip(global_sub, local_sub):
            local_to_global[l] = g
            local_to_fragment[l] = frag_id

    return frag_orbs, local_to_global, local_to_fragment

#Build 1 and 2-RDMS with forte2
def _spin_dependent_rdms(ci, root=0):
    
    ci_solver = ci.ci_solver.sub_solvers[0]

    a1, b1 = ci_solver.make_rdm(root, order=1, spin_type="sd")
    aa_pair, ab2, bb_pair = ci_solver.make_rdm(root, order=2, spin_type="sd")

    aa2 = cpp_helpers.packed_tensor4_to_tensor4(aa_pair)
    bb2 = cpp_helpers.packed_tensor4_to_tensor4(bb_pair)

    return a1, b1, aa2, ab2, bb2

def fragment_correlation_energy_enumerated(
    ci,
    *orbital_fragments,
    body_order=None,
    core_orbitals=(),
    root=0,
    integrals=None,
):

    if body_order < 1 or body_order > 4:
        raise ValueError(f"body_order must be between 1 and 4; got {body_order}")
    if body_order > len(orbital_fragments):
        raise ValueError(
            f"body_order={body_order} cannot exceed the number of fragments "
            f"({len(orbital_fragments)})"
        )

    #Check to see if an orbital is repeated in different frags
    fragments = [list(fragment) for fragment in orbital_fragments]
    seen = set()
    overlap = set()
    for fragment in fragments:
        fragment_set = set(fragment)
        overlap |= seen & fragment_set
        seen |= fragment_set
    if overlap:
        raise ValueError(
            f"Orbital fragments must be disjoint; shared orbitals found: {sorted(overlap)}"
        )
    
    #build index maps, rdms using helper functions
    frag_orbs, local_to_global, local_to_fragment = _fragment_index_maps(ci, fragments)
    a1, b1, aa2, ab2, bb2 = _spin_dependent_rdms(ci, root=root)

    if integrals is None:
        integrals = _build_fragment_integrals(ci, frag_orbs, core_orbitals)

    integral_positions = {orb: i for i, orb in enumerate(integrals.orbitals)}
    local_positions = [integral_positions[orb] for orb in frag_orbs]
    H = integrals.H[np.ix_(local_positions, local_positions)]
    V = integrals.V[np.ix_(local_positions, local_positions, local_positions, local_positions)]

    nlocal = len(frag_orbs)
    local_range = range(nlocal)

    #one-electron contribution to 1- and 2-frag correlation energy
    e1 = 0.0
    if body_order <= 2:
        for p, q in product(local_range, repeat=2):
            if len({local_to_fragment[p], local_to_fragment[q]}) == body_order:
                gp, gq = local_to_global[[p, q]]
                e1 += H[p, q] * (a1[gp, gq] + b1[gp, gq])
    #two-electron terms
    e2 = 0.0
    for p, q, r, s in product(local_range, repeat=4): #iterates over all indices instead of exploiting symmetry
        if len({local_to_fragment[p],local_to_fragment[q],local_to_fragment[r],local_to_fragment[s]}) == body_order:
            gp, gq, gr, gs = local_to_global[[p, q, r, s]]
            spin_block_sum = (aa2[gp, gq, gr, gs] + ab2[gp, gq, gr, gs] + ab2[gq, gp, gs, gr] + bb2[gp, gq, gr, gs]) #make rdm with all three (four) spins instead of three einsum blocks
            e2 += 0.5 * V[p, q, r, s] * spin_block_sum #V is a spin-free quantity

    return e1 + e2

def onefrag_correlation_energy_enumerated(ci, A_orbs, core_orbitals=(), root=0):
    return fragment_correlation_energy_enumerated(
        ci,
        A_orbs,
        body_order=1,
        core_orbitals=core_orbitals,
        root=root,
    )

def twofrag_correlation_energy_enumerated(ci, A_orbs, B_orbs, core_orbitals=(), root=0):
    return fragment_correlation_energy_enumerated(
        ci,
        A_orbs,
        B_orbs,
        body_order=2,
        core_orbitals=core_orbitals,
        root=root,
    )

def threefrag_correlation_energy_enumerated(ci, A_orbs, B_orbs, C_orbs, core_orbitals=(), root=0):
    return fragment_correlation_energy_enumerated(
        ci,
        A_orbs,
        B_orbs,
        C_orbs,
        body_order=3,
        core_orbitals=core_orbitals,
        root=root,
    )

def fourfrag_correlation_energy_enumerated(ci, A_orbs, B_orbs, C_orbs, D_orbs, core_orbitals=(), root=0):
    return fragment_correlation_energy_enumerated(
        ci,
        A_orbs,
        B_orbs,
        C_orbs,
        D_orbs,
        body_order=4,
        core_orbitals=core_orbitals,
        root=root,
    )


def _build_fragment_integrals(ci, orbitals, core_orbitals=()):
    """Build the MO integrals used by one or more fragment contractions."""
    return RestrictedMOIntegrals(
        system=ci.system,
        C=ci.mos.C[0],
        orbitals=list(orbitals),
        core_orbitals=list(core_orbitals),
    )


def fragment_decomposition_energy_enumerated(
    ci,
    fragments,
    max_body_order=4,
    core_orbitals=(),
    root=0,
    integrals=None,
):
      
    #Return Ecore plus all enumerated fragment terms through max_body_order.
    fragments = [list(fragment) for fragment in fragments]
    all_fragment_orbs = [orb for fragment in fragments for orb in fragment]

    if integrals is None:
        integrals = _build_fragment_integrals(ci, all_fragment_orbs, core_orbitals)

    terms = {}
    total = integrals.E
    for order in range(1, min(max_body_order, len(fragments), 4) + 1):
        order_total = 0.0
        for combo in combinations(range(len(fragments)), order):
            value = fragment_correlation_energy_enumerated(
                ci,
                *(fragments[i] for i in combo),
                body_order=order,
                core_orbitals=core_orbitals,
                root=root,
                integrals=integrals,
            )
            terms[combo] = value
            order_total += value
        total += order_total

    return {
        "Ecore": integrals.E,
        "terms": terms,
        "decomposition_energy": total,
        "ci_energy": ci.E,
        "residual": ci.E - total,
    }


class EnergyDecomposition:
    """Compute and report a fragment decomposition of an active-space energy.

    Parameters
    ----------
    ci : ActiveSpaceDriver
        Completed active-space driver whose energy and RDMs are decomposed.
    fragments : sequence of sequence of int
        Disjoint groups of active molecular-orbital indices.
    max_body_order : int, optional
        Highest fragment body order to include, from one through four.
    core_orbitals : sequence of int, optional
        Frozen-core orbital indices used to build the integrals. If omitted,
        uses ``ci.ci_solver.core_indices``.
    root : int, optional
        Root used to construct the RDMs. Defaults to 0.
    energy_tolerance : float, optional
        Absolute tolerance for comparing the decomposition and CI energies.
        Defaults to 1e-8.

    Notes
    -----
    MO integrals are constructed once and reused for all fragment terms.
    The energy comparison is available as ``energy_matches_ci`` and is also
    included in :meth:`summary`.
    """

    def __init__(
        self,
        ci,
        fragments,
        max_body_order=4,
        core_orbitals=None,
        root=0,
        energy_tolerance=1e-8,
    ):
        if not 1 <= max_body_order <= 4:
            raise ValueError("max_body_order must be between 1 and 4")
        if energy_tolerance < 0:
            raise ValueError("energy_tolerance must be non-negative")

        self.ci = ci
        self.fragments = [list(fragment) for fragment in fragments]
        self.max_body_order = max_body_order
        if core_orbitals is None:
            core_orbitals = self.ci.ci_solver.core_indices
        self.core_orbitals = list(core_orbitals)
        self.root = root
        self.energy_tolerance = energy_tolerance

        all_fragment_orbs = [orb for fragment in self.fragments for orb in fragment]
        integrals = _build_fragment_integrals(
            self.ci, all_fragment_orbs, self.core_orbitals
        )
        self.result = fragment_decomposition_energy_enumerated(
            self.ci,
            self.fragments,
            max_body_order=self.max_body_order,
            core_orbitals=self.core_orbitals,
            root=self.root,
            integrals=integrals,
        )

        self.Ecore = self.result["Ecore"]
        self.terms = self.result["terms"]
        self.decomposition_energy = self.result["decomposition_energy"]
        self.ci_energy = self.result["ci_energy"]
        self.residual = self.result["residual"]
        self.energy_matches_ci = bool(
            np.isclose(
                self.decomposition_energy,
                self.ci_energy,
                atol=self.energy_tolerance,
                rtol=0.0,
            )
        )
        self.order_totals = {
            order: sum(value for key, value in self.terms.items() if len(key) == order)
            for order in range(1, min(self.max_body_order, len(self.fragments), 4) + 1)
        }

    def summary(self, report_terms=False, threshold=0.05):
        """Return an energy summary, optionally listing significant terms.

        Parameters
        ----------
        report_terms : bool, optional
            Include individual fragment terms when true. Defaults to false.
        threshold : float, optional
            Minimum fraction of the absolute body-order total that a term must
            contribute to be listed. Defaults to 0.05 (5 percent).

        Returns
        -------
        str
            Formatted energy decomposition summary.
        """
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")

        lines = [
            f"Core energy:             {self.Ecore: .12f}",
            f"Decomposition energy:    {self.decomposition_energy: .12f}",
            f"CI energy:               {self.ci_energy: .12f}",
            f"Residual (CI - decomp.): {self.residual: .3e}",
            "Energy check:            "
            + ("PASS" if self.energy_matches_ci else "FAIL"),
            "",
            "Body-order contributions:",
        ]

        for order, total in self.order_totals.items():
            lines.append(f"  Order {order}: {total: .12f}")
            if report_terms:
                for key, value in self.terms.items():
                    if len(key) != order:
                        continue
                    fraction = abs(value) / abs(total) if total != 0 else 0.0
                    if fraction >= threshold:
                        labels = tuple(
                            fragment[0] if len(fragment) == 1 else tuple(fragment)
                            for fragment in (self.fragments[i] for i in key)
                        )
                        lines.append(
                            f"    {labels}: {value: .12f} "
                            f"({100 * fraction:.1f}% of order total)"
                        )

        return "\n".join(lines)

    def __repr__(self):
        status = "consistent" if self.energy_matches_ci else "inconsistent"
        return (
            f"EnergyDecomposition(energy={self.decomposition_energy:.10f}, "
            f"ci_energy={self.ci_energy:.10f}, status='{status}')"
        )
