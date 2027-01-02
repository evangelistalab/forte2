# AGENTS.md

## Purpose
This file gives coding agents repo-specific guidance for working in `forte2`.

## Project At A Glance
- `forte2` is a hybrid Python/C++ quantum chemistry codebase.
- Python package code lives in `forte2/`.
- Performance-critical C++ is exposed via nanobind as `forte2.lib`.
- Tests are organized by subsystem in `tests/` (for example: `tests/scf`, `tests/ci`, `tests/integrals`).
- Docs source is in `docs/source/` and built with Sphinx.

## Architecture

### The composition pattern (the core mental model)
Nearly every method is a `@dataclass` built in three stages: **construct → `__call__(upstream)` → `run()`**.

```python
rhf  = forte2.RHF(charge=0)(system)          # __call__ takes a System
avas = forte2.AVAS(subspace=["N(2p)"])(rhf)  # __call__ takes the SCF (the "parent_method")
mc   = forte2.MCOptimizer(ci_solver)(avas)   # __call__ takes AVAS
pt   = forte2.DSRG_MRPT2(s=0.5)(mc)
pt.run()                                       # lazily runs the whole chain
```

- **Constructor args** are all method options, validated in `__post_init__`.
- **`__call__(upstream)`** stores the upstream as `self.parent_method` (or `self.system` for SCF),
  validates its type, copies shared state, and returns `self`. It does not compute.
- **`run()`** is lazy and recursive: it first runs `self.parent_method.run()` if `not
  parent_method.executed`, then does the work. Calling `run()` on the last object executes the entire
  pipeline; the `executed` flag prevents recomputation.

Every method derives from `Method` (`forte2/base_classes/method.py`), which declares the data-flow
contract between links in the chain as three attributes set in `__post_init__`:
- `requires` — names this method needs the parent to supply (checked against the parent's `provides`).
- `provides` — names this method supplies downstream (e.g. `{"system", "mos", "mo_space"}`).
- `requires_attrs` — a **dict** of parent attributes, `{name: required_value}`, with `None` meaning
  "must exist" (e.g. `{"two_component": True}`). Because it is keyed by name, subclasses compose with
  `|=` and override an inherited requirement by re-stating its key. Never assign it with `=`: that
  silently drops requirements set by a base class.

`_register_parent_method` enforces all three at bind time (`__call__`), so incompatible pipelines fail
at construction rather than mid-run. MO coefficients travel as an `MO` value object (`base_classes/mo.py`),
reached as `self.mos.C[0]` / `self.mos.irrep_indices[0]`. `self.mos.occupations` holds the
reference-determinant occupations (alpha and beta arrays for spatial MOs, one array for spinors);
the SCF sets them, `copy`/`permute`/`to_spinorbital_basis` carry them, and the active-space drivers
set them to `None`.

#### Solvers and drivers

Active-space methods come in pairs, and the distinction is load-bearing.

A **solver** (`CISolver`, `RelCISolver`, `SelectedCISolver`, `RelSelectedCISolver`, `DMRGSolver`,
all on `base_classes/ci_base.py::CIBase`) answers one question: solve in the *current* orbital basis
with the *current* integrals. Its `run()` is idempotent and safe to call in a loop, and it never touches
the orbitals. 
 `base_classes/ci_base.py::CIBase` owns everything representation-agnostic — the `_startup`/`run`
 skeletons, sub-solver fan-out, state-averaged RDMs and cumulants, and transition properties.
 Concrete solvers supply two class-level hooks:
`_integrals_cls` (`RestrictedMOIntegrals` vs `SpinorbitalIntegrals`) and `_ss_solver_cls` (the
per-state single-state solver).

A **driver** (`CI` and `MCOptimizer`, both on
`base_classes/active_space_driver.py::ActiveSpaceDriver`) is handed a solver and finishes a
calculation with it: solve, rotate to the requested final orbitals once, report. Its `run()` is the
chain entry point and is not loop-safe. The solver is the first argument --
`CI(CISolver(State(...), active_orbitals=[...]), final_orbitals="semicanonical")` -- so the
active-space options live on the solver, and the driver carries only what belongs to finishing a
one-shot calculation: `final_orbitals`, `do_transition_dipole` and `die_if_not_converged`, the last
two of which it pushes onto the solver at bind time alongside `log_level`.

`CI` is **solver agnostic**: one driver class takes any `CIBase`/`RelCIBase`, so there is no
`RelCI`/`SelectedCI`/`RelSelectedCI`. Anything a particular method needs to print differently is a
hook on the *solver*, since that is what knows its own quantities: `_print_energy_summary` (selected
CI prints variational and PT2-corrected tables, keyed off the `_energy_summary_label` class
attribute) and `_transition_property_energies`.

Keeping these apart is what lets a downstream method re-invoke a solver's `run()` in a loop —
MCSCF macro-iterations, DSRG reference relaxation — without re-running the finishing logic. A
downstream method takes a *driver* as its parent (DSRG refuses a DSRG parent; `DSRG_FNO`, which
passes its parent's solver on, is the one exception) and reaches the solver through `.ci_solver`. **A driver is not a solver**: it forwards the four RDM accessors (`make_rdm`,
`make_cumulant`, `make_average_rdm`, `make_average_cumulant`) and copies the energies (`E`, `E_ci`,
`E_avg`) plus `mo_space`, `mos` and `dtype`. Everything else the solver exposes is reached through
`.ci_solver`, so reach for that rather than adding a forwarder.

Two chain-specific behaviors to watch:
- **MCSCF re-binds its `ci_solver`.** `MCOptimizer(ci_solver)(parent)` re-invokes the solver against
  `parent` in `_startup`, then alternates orbital optimization (L-BFGS) with `ci_solver.run()`. Its
  orbital steps are unitary, so `_startup` raises if the parent's orbitals aren't orthonormal in the
  current AO basis; map orbitals from another geometry or basis with `transfer_orbitals` first.
- **DSRG consumes a reference, not a basis.** `DSRGBase` takes the active-space integral triple
  `E` (frozen-core energy), `H` (one-electron), `V` (antisymmetrized two-electron) plus cumulants
  from `parent.ci_solver`, and semicanonicalizes internally in `get_integrals()`, so it imposes no
  `final_orbitals` requirement on its parent. Reference relaxation runs on a `fresh_copy` of that
  solver, bound to the same parent, so the parent's solver keeps the bare Hamiltonian and the
  reference states.
- **`DSRG_FNO` sits between a driver and a spin-adapted DSRG method.** It rotates the virtuals to
  DSRG-MRPT2 natural orbitals, freezes the discarded ones in its `mo_space`, and passes the
  driver's `ci_solver` on unchanged. Its `hbar_shift` (full-space minus truncated-space
  `DSRGHbar`) is added by the downstream method to its energy and effective Hamiltonian;
  `DSRGBase` detects this parent through `_parent_is_fno`. Frozen orbitals belong on `DSRG_FNO`,
  and the downstream method refuses its own.

Relativistic (two-component) variants are subclasses that set `dtype = complex` and
`two_component = True` (e.g. `RelActiveSpaceSolver`, `RelCISolver`); non-rel uses `float`.
`RelCIBase(RelActiveSpaceSolver, CIBase)` inherits the shared orchestration rather than re-binding
methods by hand. **Base order matters**: `dataclasses` collects fields in reverse-MRO order and
`CIBase` still carries an undefaulted `states` from `ActiveSpaceSolver`, so listing `CIBase` first
would clobber the `states = None` default that `nel`-based construction relies on.

The `final_orbitals` option (`"original"` / `"semicanonical"` / `"natural"`) is a driver option,
declared per driver because the default legitimately differs (`"original"` for the CI drivers,
`"semicanonical"` for `MCOptimizer`) and validated through `forte2/orbitals/final_orbitals.py`.

### Rebuilding a chain at a new geometry
`forte2/base_classes/rebuild.py` reconstructs or rebinds an entire method chain against a displaced
`System`, and is what `GeometryOptimizer` and `FDGradient` (`forte2/gradients/fd_gradient.py`) are
built on:
- `rebuild_method_chain(method, new_system)` walks root-to-leaf and calls `type(stage)(**kwargs)` per
  stage, with `kwargs` read straight from `dataclasses.fields()`. That means **every init field must
  survive being fed back into the constructor unchanged** — a field that a method overwrites with a
  derived value in `__post_init__`/`_startup` (e.g. an `MOSpace` built from `active_orbitals`) breaks
  this silently. The fix is to give the derived value its own `init=False` field rather than mutating
  the input field, as `ActiveSpaceSolver` does: the raw constructor arg is `mo_space_override`, and the
  resolved space consumed downstream is the separate, non-init `mo_space`.
- `rebind_method_chain(method, new_system)` reuses the same objects instead: `stage.reset()` then
  re-`__call__` per stage. The base `Method.reset()` only flips `executed`/`converged`; any state a
  method mutates *in place* across repeated `run()` calls (a list `.append()`ed to then swapped for an
  array, a cache dict, ...) has to be rebuilt in that method's own `_startup()`, or a second `run()` on
  the same object corrupts silently or crashes outright — see `DSRGBase._startup()` resetting
  `relax_eigvals_history` for exactly this reason.
- `snapshot_orbitals(method)` copies a chain's SCF-root orbitals into an `OrbitalSnapshot`, and
  `seed_scf_guess(snapshot, method)` installs them on another chain's SCF root as its initial guess.
  It refuses a snapshot from a different SCF class, which guarantees the same representation and
  number of coefficient sets. The mapping is `forte2/orbitals/orbital_overlap.py::transfer_orbitals`:
  if both systems carry the same shells on the same atoms, the coefficients carry over unchanged (the
  AOs move with their atoms); otherwise they are projected through the cross-basis overlap. Either
  way the result is Löwdin-orthonormalized, so no occupation numbers are needed. It reads only the
  *target* system's `two_component` flag, which is current because the target root was just bound.
  Never trust `System.two_component` for a method that finished running earlier:
  `RHF`/`UHF`/`GHF.__call__` and `SpinorUpcaster.run()` mutate it in place on the (possibly shared)
  `System` object.

### C++ / Python boundary
- `forte2.lib` is the compiled nanobind module. C++ sources live **inline inside the package**
  (e.g. `forte2/integrals/*.cc`, `forte2/ci/*.cc`, `forte2/sci/*.cc`, `forte2/sparse/*.cc`), not in a
  separate `src/` tree. `forte2/CMakeLists.txt` lists every `.cc` compiled into `lib`.
- `forte2/api/*_api.cc` are the nanobind binding layers (one per subsystem); `api/forte2_api.cc` is the
  `NB_MODULE` root that calls each `export_*`. Stubs live in `forte2/lib/*.pyi`.
- **C++** holds performance kernels: integral evaluation, CI string/sigma builds and RDMs, selected-CI
  (HCI), determinant/Slater-rules machinery, sparse operators/states. **Python** holds all orchestration:
  SCF loop, MCSCF optimizer, DSRG, AVAS, gradients, geometry optimization, properties, J/K building.

### Threading model
All parallel C++ code determines its thread count through `forte2/helpers/parallel.h::get_num_threads()`
— never accept a thread-count constructor/setter argument on a class or function; call
`get_num_threads()` directly, or use the `parallel_for*` helpers in the same header, which already do.
Precedence: `FORTE_NUM_THREADS_OVERRIDE` if set, otherwise the smallest of
`std::thread::hardware_concurrency()` (logical CPUs, including SMT/hyperthreads — *not* physical
cores), the process's CPU affinity mask, `OMP_NUM_THREADS`, `OMP_THREAD_LIMIT`, and
`SLURM_CPUS_PER_TASK` (whichever are set). The effective count is printed once at `import forte2`

Python code that splits work over threads uses `forte2/helpers/parallel.py::run_parallel`, which takes the same
thread count and shares it between its workers and BLAS. It needs the optional package `threadpoolctl` and runs one
item at a time without it.

Forte2 initializes libint once per process through `ensure_libint_initialized()` and never finalizes it.
Libint engines used in a parallel region must be copies of a prototype built on the calling thread,
because libint grows shared tables lazily and reads them without synchronization.

### Integrals
All two-electron integrals are **density-fitted or Cholesky-decomposed** — there is no conventional
4-index path, which is why a `System` requires an `auxiliary_basis_set`. Two backends sit behind one
interface: **libint2** (always) and **libcint** (`USE_LIBCINT=ON` by default). `coulomb_3c` returns
`(P|mn)` row-major regardless of backend (`P` = auxiliary; `m,n` = orbital basis). See
`forte2/integrals/integrals.py` (backend selection), `forte2/jkbuilder/jkbuilder.py` (J/K from the
3-center B tensor), `forte2/jkbuilder/screened_jkbuilder.py` (the same for significant AO pairs
only, `System(df_screening_tol=...)`), and `forte2/jkbuilder/mointegrals.py` (MO-space `E`/`H`/`V` for CI/DSRG).

### Subsystem map (beyond the obvious)
- `ci` — full / spin-adapted / GAS CI.
- `sci` — selected CI / heat-bath CI (`SelectedCISolver`), usable as an active-space solver in MCSCF.
- `dmrg` — spin-adapted DMRG through block2 (`DMRGSolver`). block2 is an optional dependency that
  forte2 never installs; `forte2.dmrg.BLOCK2_AVAILABLE` gates the tests.
- `determinant` / `sparse` — determinant & bit-string representations, Slater rules, `SparseOperator`/`SparseState`.
- `mcopt` — MCSCF/CASSCF/GASSCF optimizer, exposed as `forte2.MCOptimizer` (not `MCSCF`).
- `dsrg` — spin-adapted DSRG-MRPT2 and DSRG-MRPT3, relativistic DSRG-MRPT2, `DSRG_FNO` (frozen natural orbitals that truncate the virtual space for a downstream DSRG method), and `LNO_DSRG_MRPT3` (local natural orbital DSRG-MRPT3: extends `DSRG_MRPT2`, adding the third-order terms of one canonical DSRG-MRPT3 solve per localized core orbital, with only the `H_T_*` kernels projected. `lno_orbitals.py` localizes the core and chooses the cluster orbitals, `lno_cluster.py` solves one cluster, and `lno_domains.py` computes the DSRG-MRPT2 part in local domains for extended molecules).
- `x2c` — exact two-component relativistic transform (`sf` scalar, `so` spin-orbit); gated by `System.x2c.x2c_type` (`System.x2c` is always an `X2CParams`; `X2CParams()` means no X2C).
- `orbitals` — AVAS, ASET embedding, IAO and Löwdin/Mulliken orbital charges (`orbital_charges.py`), `Localizer` (Pipek-Mezey/IBO localization of orbital sets), semicanonicalizer, cube generation, `SpinorUpcaster`.
- `props`, `gradients`, `optimize` — 1e-properties/populations; DF-based analytic gradients plus
  `FDGradient`, which differentiates *any* rebuildable method's energy by finite differences (see
  "Rebuilding a chain at a new geometry" above); `GeometryOptimizer` drives either.
- `state`, `symmetry` — `State`/`RelState`/`MOSpace`/state-averaging; point-group detection and symmetry-adapted orbital bases (`SymmetryBasis`).

## Environment And Build
- Preferred environment setup:
  - `conda env create -f environment.yml`
  - `conda activate forte2`
- If conda is not yet installed, install Miniconda first. On a fresh conda you must accept the
  default-channel Terms of Service before `conda env create` will run, even though
  `environment.yml` only uses conda-forge:
  - `conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main`
  - `conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r`
- Editable developer install:
  - `pip install --no-build-isolation -ve .`
- Editable installs do NOT auto-rebuild the C++ extension. After editing any `.cc`/`.h`, re-run the
  editable install to recompile (or add `-Ceditable.rebuild=true` to rebuild on import). Editing only
  Python requires no rebuild.
- Build system details:
  - `scikit-build-core` + `CMake` + `nanobind`
  - C++ standard is C++23
  - `Libint2`, `Eigen3`, BLAS/LAPACK are required by CMake
- `USE_LIBCINT` is enabled by default through `pyproject.toml`; override if needed:
  - `pip install . --config-settings=cmake.define.USE_LIBCINT=OFF`
- DMRG needs block2 0.5.4 in the same environment (install steps in
  `docs/source/quickstart/index.rst`). The PyPI wheel brings its own MKL and OpenMP, so never
  import `pyblock2` when `forte2` is imported (that loads them into every forte2 process) and never
  set `RTLD_GLOBAL` (that lets MKL serve forte2's own BLAS calls).

## Test Commands
- Fast local run:
  - `pytest -m "not slow"`
- Full run:
  - `pytest -v --cov --cov-branch --cov-report=xml`
- Subsystem-focused run examples:
  - `pytest tests/scf -q`
  - `pytest tests/ci -q`
  - `pytest tests/integrals -q`
- Some tests are conditionally skipped based on optional dependencies (`BSE_AVAILABLE`, `LIBCINT_AVAILABLE`).

## Documentation Commands
- Install docs dependencies:
  - `pip install -r docs/requirements.txt`
- Build docs:
  - `make -C docs html`

## Coding Conventions
- Follow the existing functional-composition pattern for methods:
  - instantiate -> `__call__(upstream/system)` -> `run()`
- Keep argument validation in initialization (`__post_init__`) or method entry points.
- Python style:
  - Black formatting
  - NumPy-style docstrings
- C++ style:
  - `.clang-format` settings (4-space indent, 100-column limit)
- Avoid editing generated artifacts:
  - `build/`
  - `docs/build/`

## C++/Binding Change Checklist
When adding or changing bound C++ functionality:
1. Update C++ implementation/header files in `forte2/`.
2. Add/update nanobind exposure in `forte2/api/*_api.cc`.
3. Update `forte2/CMakeLists.txt` if adding new source files.
4. Regenerate Python stubs:
   - `python -m nanobind.stubgen -m forte2.lib -O forte2 -r`
5. Commit updated `.pyi` files in `forte2/lib/` with the code changes.

## Test Expectations For Changes
- Add or update tests in the matching subsystem folder under `tests/`.
- Prefer deterministic numerical assertions and existing comparison helpers (for example `forte2.helpers.comparisons.approx`).
- Mark expensive tests with `@pytest.mark.slow`.
- Gate optional-dependency tests with `pytest.mark.skipif(...)`.

## Practical Workflow
1. Make minimal, focused code changes.
2. Run targeted subsystem tests first.
3. Run `pytest -m "not slow"` before finishing.
4. If public API or behavior changes, update docs in `docs/source/`.

## Repo-Specific Notes
- CI runs on Ubuntu and macOS with Python 3.12.
- Importing `forte2` triggers `load_mods()` from `forte2/mods_manager.py`; keep tests independent of user-local mods.
