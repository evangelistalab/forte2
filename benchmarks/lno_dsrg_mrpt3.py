#!/usr/bin/env python3
"""Compare the accuracy, time and memory of LNO-DSRG-MRPT3 with DSRG-MRPT3.

Every calculation runs in its own Python process, one after another, and appends
one line to a JSON-lines file. Calculations already in the file are skipped, so an
interrupted benchmark continues where it stopped. Times leave out the CASSCF
reference. Each method relaxes the reference once, which takes one solve of the
DSRG equations and gives both the unrelaxed and the relaxed energy.

Systems:

- ``alkene-N``: all-trans 1-alkene with N carbon atoms, CAS(2,2) of the double bond
- ``polyene-N``: all-trans polyene with N carbon atoms, CAS(N,N) of the pi system
- ``norbornene``: a compact C7 cage, CAS(2,2) of the double bond
- ``uracil``: a heteroaromatic ring, CAS(10,8) of the pi system

Methods:

- ``full``: DSRG-MRPT3
- ``fno:P``: DSRG-MRPT3 with frozen natural orbitals, occupation fraction P
- ``lno:C/V`` or ``lno:C/V/A``: LNO-DSRG-MRPT3 with core cutoff C, virtual cutoff V,
  and auxiliary cutoff A

Run from the repository root, for example::

    python benchmarks/lno_dsrg_mrpt3.py results.jsonl \\
        --systems alkene-4 alkene-6 --methods full fno:0.98 lno:1e-5/1e-5
    python benchmarks/lno_dsrg_mrpt3.py results.jsonl --report
"""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np

HARTREE_TO_KCAL = 627.509474
FLOW_PARAM = 0.5

# MMFF94 geometries, in angstrom
NORBORNENE = """
C  1.4379  0.4441 -0.5993
C  0.7680  1.4260  0.0237
C -0.3577  0.7772  0.7965
C -1.3904  0.2556 -0.2243
C -0.6147 -0.8813 -0.9457
C  0.7574 -0.8572 -0.2404
C  0.3441 -0.5242  1.1963
H  2.2722  0.5572 -1.2745
H  0.9562  2.4862 -0.0507
H -0.7534  1.3698  1.6216
H -1.7219  1.0291 -0.9254
H -2.2712 -0.1545  0.2824
H -0.5409 -0.7019 -2.0236
H -1.1214 -1.8399 -0.7869
H  1.3741 -1.7487 -0.3569
H  1.1954 -0.3721  1.8720
H -0.3339 -1.2651  1.6351
"""

URACIL = """
O  1.9017 -1.8195  0.0000
C  1.0120 -0.9770  0.0000
C  1.3324  0.4649  0.0000
C  0.3284  1.3447  0.0000
N -0.9719  0.9246  0.0000
C -1.3434 -0.3937  0.0000
O -2.5207 -0.7363  0.0000
N -0.3168 -1.2955  0.0000
H  2.3760  0.7482  0.0000
H  0.4965  2.4169  0.0000
H -1.7324  1.5953  0.0000
H -0.5620 -2.2726  0.0000
"""


def chain(bonds, angle):
    """An idealized all-trans hydrocarbon chain in the xy plane.

    ``bonds`` holds the C-C distances. Atoms next to a bond shorter than 1.4
    angstrom are sp2 and the others are sp3.
    """

    def unit(v):
        return v / np.linalg.norm(v)

    z = np.array([0.0, 0.0, 1.0])
    half = np.pi / 2 - np.deg2rad(angle) / 2
    carbons = [np.zeros(3)]
    for k, r in enumerate(bonds):
        step = np.array([np.cos(half), (-1) ** k * np.sin(half), 0.0])
        carbons.append(carbons[-1] + r * step)

    atoms = [("C", p) for p in carbons]
    n = len(carbons)
    for k, p in enumerate(carbons):
        sp2 = any(r < 1.4 for r in bonds[max(k - 1, 0) : k + 1])
        neighbors = [unit(carbons[j] - p) for j in (k - 1, k + 1) if 0 <= j < n]
        out = -unit(sum(neighbors))
        if len(neighbors) == 1:
            # rotate the C-H bonds of the end groups around the chain direction,
            # with one of them in the plane and anti to the next C-C bond
            perp = np.cross(z, out)
            following = carbons[2] - carbons[1] if k == 0 else carbons[-3] - carbons[-2]
            if perp @ following < 0:
                perp = -perp
            theta = np.deg2rad(60 if sp2 else 70.5)
            turns = (0, np.pi) if sp2 else (0, 2 * np.pi / 3, -2 * np.pi / 3)
            directions = [
                np.cos(theta) * out + np.sin(theta) * (np.cos(t) * perp + np.sin(t) * z)
                for t in turns
            ]
        elif sp2:
            directions = [out]
        else:
            phi = np.deg2rad(53.5)
            directions = [np.cos(phi) * out + s * np.sin(phi) * z for s in (1, -1)]
        atoms += [("H", p + 1.09 * d) for d in directions]
    return "\n".join(f"{e} {x:.8f} {y:.8f} {z:.8f}" for e, (x, y, z) in atoms)


def molecule(name):
    """The geometry, CAS, and AVAS subspace of a benchmark system."""
    kind, _, size = name.partition("-")
    if kind == "alkene" and size.isdigit() and int(size) >= 3:
        bonds = [1.34] + [1.53] * (int(size) - 2)
        return chain(bonds, 114), (2, 2), dict(subspace=["C1-2(2pz)"])
    if kind == "polyene" and size.isdigit() and int(size) >= 4 and int(size) % 2 == 0:
        n = int(size)
        bonds = [1.35 if k % 2 == 0 else 1.45 for k in range(n - 1)]
        return chain(bonds, 124), (n, n), dict(subspace=["C(2pz)"])
    if name == "norbornene":
        plane = [["C1-3", "C6"]]
        avas = dict(subspace=["C1-2(2p)"], subspace_pi_planes=plane)
        return NORBORNENE, (2, 2), avas
    if name == "uracil":
        return URACIL, (10, 8), dict(subspace=["C(2pz)", "N(2pz)", "O(2pz)"])
    raise ValueError(f"Unknown system {name!r}.")


def solve(system_name, basis, multiplicity, method):
    """Run one calculation and return its results."""
    import forte2
    from forte2.lib import cpp_helpers

    xyz, cas, avas_options = molecule(system_name)
    system = forte2.System(
        xyz=xyz,
        basis_set=basis,
        auxiliary_basis_set="def2-universal-JKFIT",
        minao_basis_set="cc-pvtz-minao",
        symmetry=False,
    )
    # DSRG relaxation needs tightly converged references for a fair comparison
    rhf = forte2.RHF(charge=0, e_tol=1e-10)(system)
    avas = forte2.AVAS(cas=cas, **avas_options)(rhf)
    state = forte2.State(system=system, multiplicity=multiplicity, ms=0.0)
    start = perf_counter()
    mc = forte2.MCOptimizer(
        forte2.CISolver(state), e_tol=1e-9, g_tol=1e-6, maxiter=200
    )(avas)
    mc.run()
    reference_time = perf_counter() - start

    kind, _, value = method.partition(":")
    options = dict(flow_param=FLOW_PARAM, relax_reference="once")
    frozen = dict(frozen_core_orbitals=int(np.sum(system.atomic_charges > 2)))
    start = perf_counter()
    if kind == "full":
        pt3 = forte2.DSRG_MRPT3(**options, **frozen)(mc)
    elif kind == "fno":
        fno = forte2.DSRG_FNO(
            flow_param=FLOW_PARAM, occupation_fraction=float(value), **frozen
        )(mc)
        pt3 = forte2.DSRG_MRPT3(**options)(fno)
    elif kind == "lno":
        names = ("core_cutoff", "virtual_cutoff", "auxiliary_cutoff")
        cutoffs = dict(zip(names, map(float, value.split("/"))))
        pt3 = forte2.LNO_DSRG_MRPT3(**cutoffs, **options, **frozen)(mc)
    else:
        raise ValueError(f"Unknown method {method!r}.")
    pt3.run()
    time = perf_counter() - start

    # ru_maxrss is in bytes on macOS and in kilobytes elsewhere
    unit = 1 if sys.platform == "darwin" else 1024
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit / 1e9
    result = dict(
        nbf=system.nbf,
        ncore=pt3.ncore,
        nact=pt3.nact,
        nvirt=pt3.nvirt,
        threads=cpp_helpers.get_num_threads(),
        E_ref=float(mc.E),
        E_unrelaxed=float(pt3.relax_energies[0, 0]),
        E_relaxed=float(pt3.E_relaxed_ref),
        reference_time=reference_time,
        time=time,
        peak_gb=peak,
    )
    if kind == "lno":
        result["clusters"] = [(c.ncore, c.nvirt, c.naux) for c in pt3.clusters]
    return result


def key(row):
    return row["system"], row["basis"], row["multiplicity"], row["method"]


def read_results(path):
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return {key(row): row for row in rows}


def run_all(args):
    done = read_results(args.results)
    failures = 0
    for system in args.systems:
        for basis in args.basis:
            for multiplicity in args.multiplicities:
                for method in args.methods:
                    job = (system, basis, multiplicity, method)
                    if job in done:
                        continue
                    print(*job, end=": ", flush=True)
                    command = [sys.executable, str(Path(__file__).resolve())]
                    command += [str(args.results), "--worker", *map(str, job)]
                    child = subprocess.run(
                        command,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.PIPE,
                        text=True,
                    )
                    if child.returncode:
                        failures += 1
                        print(f"failed ({child.returncode})\n{child.stderr[-500:]}")
                        continue
                    row = read_results(args.results)[job]
                    print(
                        f"{row['time']:.1f} s, {row['peak_gb']:.2f} GB, reference "
                        f"{row['reference_time']:.1f} s"
                    )
    return failures


def report(rows):
    """Print one Markdown table per system and basis set, relative to ``full``."""
    groups = defaultdict(dict)
    for (system, basis, mult, method), row in rows.items():
        groups[system, basis].setdefault(method, {})[mult] = row
    for (system, basis), methods in groups.items():
        first = next(iter(next(iter(methods.values())).values()))
        _, cas, _ = molecule(system)
        full = methods.get("full", {})
        fmt = lambda x, spec: "-" if x is None else format(x, spec)
        print(
            f"\n**{system}**, {basis}, CAS({cas[0]},{cas[1]}): {first['nbf']} basis "
            f"functions, {first['ncore']} core orbitals, {first['threads']} threads\n"
        )
        print(
            "| Method | E error, singlet (mEh) | E error, triplet (mEh) | "
            "T-S gap (kcal/mol) | Gap error (kcal/mol) | Mean time (s) | Speedup | "
            "Peak memory (GB) | Mean cluster (core, virtual, auxiliary) | Active cluster |"
        )
        print("|---|" + "---:|" * 9)
        for mult in {m for by_mult in methods.values() for m in by_mult}:
            refs = [x[mult]["E_ref"] for x in methods.values() if mult in x]
            if max(refs) - min(refs) > 1e-7:
                print(f"Warning: the CASSCF energies for multiplicity {mult} differ.")
        gap_full = gap(full)
        for method, by_mult in methods.items():
            errors = [
                (
                    1e3 * (by_mult[m]["E_relaxed"] - full[m]["E_relaxed"])
                    if m in by_mult and m in full
                    else None
                )
                for m in (1, 3)
            ]
            g = gap(by_mult)
            dg = None if None in (g, gap_full) else g - gap_full
            time = sum(r["time"] for r in by_mult.values()) / len(by_mult)
            # compare only the states that both methods have
            both = [m for m in by_mult if m in full]
            speedup = (
                sum(full[m]["time"] for m in both)
                / sum(by_mult[m]["time"] for m in both)
                if both
                else None
            )
            peak = max(r["peak_gb"] for r in by_mult.values())
            # the last cluster is the one of the amplitudes without core indices
            clusters = [r["clusters"] for r in by_mult.values() if "clusters" in r]
            mean = active = "-"
            if clusters:
                mean, active = (
                    ", ".join(f"{n:.0f}" for n in np.mean(c, axis=0))
                    for c in (
                        [x for c in clusters for x in c[:-1]],
                        [c[-1] for c in clusters],
                    )
                )
            print(
                f"| {method} | {fmt(errors[0], '+.3f')} | {fmt(errors[1], '+.3f')} | "
                f"{fmt(g, '.3f')} | {fmt(dg, '+.4f')} | {time:.1f} | "
                f"{fmt(speedup, '.2f')} | {peak:.2f} | {mean} | {active} |"
            )


def gap(by_mult):
    if not {1, 3} <= by_mult.keys():
        return None
    return HARTREE_TO_KCAL * (by_mult[3]["E_relaxed"] - by_mult[1]["E_relaxed"])


def main():
    parser = ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", type=Path, help="the JSON-lines file")
    parser.add_argument(
        "--systems",
        nargs="+",
        default=["alkene-4", "alkene-6", "polyene-4", "norbornene"],
    )
    parser.add_argument("--basis", nargs="+", default=["cc-pvdz"])
    parser.add_argument("--multiplicities", nargs="+", type=int, default=[1, 3])
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["full", "fno:0.98", "lno:1e-5/1e-5", "lno:1e-5/1e-6"],
    )
    parser.add_argument(
        "--report", action="store_true", help="only print tables of the results"
    )
    parser.add_argument("--worker", nargs=4, help="for internal use")
    args = parser.parse_args()

    if args.worker:
        system, basis, multiplicity, method = args.worker
        row = dict(
            system=system, basis=basis, multiplicity=int(multiplicity), method=method
        )
        row |= solve(system, basis, int(multiplicity), method)
        with args.results.open("a") as f:
            f.write(json.dumps(row) + "\n")
        return 0
    failures = 0 if args.report else run_all(args)
    report(read_results(args.results))
    return int(failures != 0)


if __name__ == "__main__":
    sys.exit(main())
