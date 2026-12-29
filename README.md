<h1 align="center">
<img src="docs/source/forte2-logo.png" alt="forte2" width="200"/>
</h1><br>

[![build](https://github.com/evangelistalab/forte2/actions/workflows/build.yml/badge.svg?branch=main)](https://github.com/evangelistalab/forte2/actions/workflows/build.yml?query=branch%3Amain)
[![main-nightly](https://github.com/evangelistalab/forte2/actions/workflows/main-nightly.yml/badge.svg?event=schedule)](https://github.com/evangelistalab/forte2/actions/workflows/main-nightly.yml?query=event%3Aschedule)
[![conda-nightly](https://github.com/evangelistalab/forte2/actions/workflows/conda.yml/badge.svg?event=schedule)](https://github.com/evangelistalab/forte2/actions/workflows/conda.yml?query=event%3Aschedule)
[![codecov](https://codecov.io/github/evangelistalab/forte2/graph/badge.svg?token=KC1HN4DC42)](https://codecov.io/github/evangelistalab/forte2)
[![docs](https://readthedocs.org/projects/forte2/badge/?version=latest)](https://forte2.readthedocs.io/en/latest/)

[![conda-forge](https://anaconda.org/conda-forge/forte2/badges/version.svg)](https://anaconda.org/conda-forge/forte2)
[![downloads](https://anaconda.org/conda-forge/forte2/badges/downloads.svg)](https://anaconda.org/conda-forge/forte2)

# Forte2

Forte2 is a standalone, open-source suite of quantum chemistry methods, with a focus on multi-reference and relativistic methods.

**Code authors**: [Evangelista Lab](https://evangelistalab.org/index.html)  
**Documentation**: [Read the Docs](https://forte2.readthedocs.io/en/latest/)

> [!WARNING]
> Forte2 is currently in pre-release development.
> Interfaces and behavior may change between releases.
> Please report bugs or breaking behavior in the [issue tracker](https://github.com/evangelistalab/forte2/issues).

## Installation

### Option 1: Install from conda-forge
Forte2 is released on conda-forge for Linux (x86_64, aarch64, and ppc64le) and macOS (x86_64 and arm64) platforms.
If your platform is supported, this is the easiest way to use Forte2. Simply run:
```bash
conda install -c conda-forge forte2
```

By default, this uses OpenBLAS for numerical linear algebra routines.
Implementations optimized for your hardware are usually faster, and you can request one when you install Forte2:

```bash
conda install -c conda-forge forte2 "libblas=*=*mkl"            # Intel MKL, Linux x86-64
conda install -c conda-forge forte2 "libblas=*=*newaccelerate"  # Apple Accelerate, macOS 13.3 or newer
```

You can also run `conda install "libblas=*=*BLAS_VARIANT"` in an environment that already has Forte2, without reinstalling it.

### Option 2: Build from source

Use this path if your platform is not covered by conda-forge packages, or if you want to contribute to Forte2.

```bash
git clone git@github.com:evangelistalab/forte2.git
cd forte2
conda env create -f environment.yml
conda activate forte2
```

By default, the environment uses OpenBLAS for numerical linear algebra routines.
To switch to another implementation, run the following command:

```bash
conda install "libblas=*=*BLAS_VARIANT"
```

Replace `BLAS_VARIANT` with `newaccelerate` for Apple's Accelerate framework (macOS only) or `mkl` for Intel MKL (x86-64 only). These tend to be more optimized for the target architectures and are recommended if available.

Finally, compile and install Forte2:

```bash
pip install --no-build-isolation -ve .
```

### Testing the installation

You can run the standard fast test subset with:

```bash
pytest -m "not slow"
```

or run the full test suite with:

```bash
pytest
```

## Quickstart

> [!TIP]
> **Experimental:** To build an input without writing code, try the [Forte2 input builder](https://brianz98.github.io/forte2-builder/), where you can browse template inputs or build your own by interactively connecting methods into a chain. It will be validated, and a Python script will be generated for you.

Forte2 adheres to a functional composition workflow, where users build a final object by applying a sequence of methods to a `System` object. For example, a typical workflow might look like:

```python
import forte2

system = forte2.System(
    xyz="""
    N 0.0 0.0 0.0
    N 0.0 0.0 1.2
    """,
    basis_set="cc-pvdz",
    auxiliary_basis_set="cc-pVTZ-JKFIT",
)

rhf = forte2.RHF(charge=0, e_tol=1e-12)(system)
avas = forte2.AVAS(
    selection_method="separate",
    subspace=["N(2p)"],
    num_active_docc=3,
    num_active_uocc=3,
)(rhf)
ci_solver = forte2.CISolver(
    states=[
        forte2.State(nel=14, multiplicity=1, ms=0.0),
        forte2.State(nel=14, multiplicity=3, ms=0.0),
    ],
    nroots=[1, 1],
)
mcscf = forte2.MCOptimizer(ci_solver=ci_solver)(avas)

pt = forte2.DSRG_MRPT2(flow_param=0.5)(mcscf)

pt.run()
```
This sets up a state-averaged driven similarity renormalization group second-order multi-reference perturbation theory (DSRG-MRPT2) calculation on the nitrogen molecule, using the cc-pVDZ basis set and the cc-pVTZ-JKFIT auxiliary basis set, with an initial active space most resembling the 6 nitrogen 2p orbitals, automatically selected by the AVAS procedure.

## Obtaining integrals

Forte2 interfaces with both the [libint2](https://github.com/evaleev/libint) and [libcint](https://github.com/sunqm/libcint) integral engines behind the scenes, and provides a common and simple interface for obtaining integrals in Python, as shown below.

```python
import forte2

system = forte2.System(
    xyz="C 0 0 0; N 0 0 1.4",
    basis_set="cc-pvdz",
    auxiliary_basis_set="cc-pvtz-jkfit",
)

S = forte2.integrals.overlap(system)
T = forte2.integrals.kinetic(system)
V = forte2.integrals.nuclear(system)
# the order is (P|mn) in row-major order regardless of backend
# P is the auxiliary basis and m, n are the orbital basis
B = forte2.integrals.coulomb_3c(system)
```

## Capabilities

Forte2 is under active development, with an emphasis on multi-reference and relativistic methods.
Current capabilities include (non-exhaustive, see also the [Capabilities](https://forte2.readthedocs.io/en/latest/guide/capabilities.html) section of the user guide for more details):

- All methods use density-fitted or Cholesky-decomposed two-electron integrals
- Non-relativistic and relativistic SCF (RHF, ROHF, UHF, GHF)
- CI methods including spin-adapted CI, GAS/ORMAS, relativistic CI, and overlaps between CI wavefunctions
- Heat-bath CI (HBCI)
- MCSCF methods (CAS/GAS/ORMAS), with state averaging, and relativistic variants thereof
- AVAS active-space selection (one- and two-component workflows)
- DSRG-MRPT2 (non-relativistic and relativistic)
- Analytic nuclear gradients (RHF, UHF, GHF, CASSCF/GASSCF), finite-difference gradients of any method, and geometry optimization
- Orbital analysis/manipulation tools (ASET, IAO, IBO, cube generation)

For detailed method documentation and theory references, see:
- [User Guide](https://forte2.readthedocs.io/en/latest/guide/index.html)
- [API Reference](https://forte2.readthedocs.io/en/latest/autoapi/index.html)

## Parallelism

Forte2 automatically detects the number of threads to use for some parallel sections that are not already parallelized by e.g. BLAS.
The effective count is printed at `import forte2`.

If the environment variable `FORTE_NUM_THREADS_OVERRIDE` is set, Forte2 uses that count.
Otherwise, it uses the smallest of the logical CPU count, the CPU affinity mask, and `OMP_NUM_THREADS`, `OMP_THREAD_LIMIT`, and `SLURM_CPUS_PER_TASK` where they are set.
The logical CPU count includes hyperthreads.

## Contributing

We welcome contributions of all kinds, including bug reports, feature requests, documentation improvements, and code contributions.

For code contributions, see notes on coding style and docstring standards in the [Contributor Guide](https://forte2.readthedocs.io/en/latest/contributor.html).
