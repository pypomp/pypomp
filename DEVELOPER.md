# Developer Guide

This document provides instructions for developers contributing to the Pypomp repository.

---

## 1. Local Environment Setup

We recommend setting up a virtual environment using Python 3.14 (the primary target version configured for type checking). However, Python versions `[3.12, 3.13]` are also fully supported.

To create and configure your local development environment:

```bash
# Clone the repository and navigate into the root directory
git clone https://github.com/pypomp/pypomp.git
cd pypomp

# Create the virtual environment
python3.14 -m venv .venv
source .venv/bin/activate

# Upgrade pip
pip install --upgrade pip

# Install the package in editable mode with all development, testing, and benchmark extras
pip install -e ".[tests,benchmarks,viz]"
```

---

## 2. Formatting, Linting, and Type Checking

We enforce strict formatting, linting, and type checking rules to maintain code quality. All checks must pass before pushing code to `main`.

### Formatting and Linting

We use [Ruff](https://docs.astral.sh/ruff/) for formatting and linting:

```bash
# Install ruff if not already installed
pip install ruff

# Check for lint errors
ruff check .

# Automatically fix lint issues and format imports/code
ruff format .
```

### Static Type Checking

We use [Pyright](https://github.com/microsoft/pyright) for type checking. The configuration lives in the `[tool.pyright]` table of `pyproject.toml`, which sets `typeCheckingMode = "standard"`:

```bash
# Install pyright if not already installed
pip install pyright

# Run type checking on the repository
pyright
```

### Pre-commit Hooks

We use `pre-commit` to automatically run code formatting and linting checks on every git commit.

To set up pre-commit in your local repository:
```bash
# Install the git hook scripts
pre-commit install

# (Optional) Run the hooks manually against all files
pre-commit run --all-files
```

Once installed, the hooks configured in `.pre-commit-config.yaml` will run automatically whenever you commit changes.

> [!IMPORTANT]
> The pre-commit hooks include a local **Pyright** type-checking step. Because this hook runs in your system shell, **you must execute `git commit` from an active virtual environment** (`source .venv/bin/activate`) so that `pyright` can resolve third-party imports (like `jax`, `numpy`, etc.) and find the `pyright` executable. If the virtual environment is not active, the commit check will fail.

---

## 3. Running Tests

We use `pytest` for unit testing. Our test suite is configured with `pytest-xdist` to run tests in parallel across CPU cores.

```bash
# Full light suite; the pre-commit check (also `make test-light`)
pytest -m "not heavy"

# Run the entire test suite
pytest

# Measure code coverage
pytest --cov

# Run the examples in docstrings (also `make test-doctest`; CI runs these)
pytest -o addopts="" --doctest-modules pypomp
```

> [!NOTE]
> - A JAX persistent compilation cache is configured under `.pytest_cache/jax_cache` to speed up subsequent test runs.
> - Ensure you have installed the package in editable mode (`pip install -e .[tests,benchmarks,viz]`) so that code coverage is measured against the active source files.

### CPU parallel-scaling tests

`tests/test_cpu_parallel/` times particle filters to check that the CPU sharding
in `Pomp.pfilter` and `PanelPomp.pfilter` actually uses the available cores.
Because they measure wall-clock time, they need the machine to themselves and
are *not* collected by a normal `pytest` run — the environment variable below
switches collection on:

```bash
# Equivalent to: PYPOMP_CPU_SCALING=1 pytest tests/test_cpu_parallel -n 0 -s
make test-cpu-scaling
```

`-n 0` turns xdist off so wall-clock timings are not competing with other tests.
The test benchmarks serial (1 device) vs parallel (N devices) execution using `--xla_force_host_platform_device_count`.

### GPU (CuTe) tests

`tests/test_cute/` tests the CuTe backend (§4). Its GPU tests skip themselves unless
`pypomp.cute.available()` holds, which needs `nvidia-cutlass-dsl` and an NVIDIA GPU of
compute capability 8.0 or newer. On such a machine:

```bash
pip install -e .[tests,cute]
pytest tests/test_cute -n 0   # one process, so xdist workers don't contend for the GPU
```

The tests that need no GPU, such as those of `backend_report`, run in the light suite. CI
runs the rest on a rented GPU (§6). The doctest run skips `pypomp/cute` modules that import
`cutlass` at module level when it isn't installed; a new such module goes in
`collect_ignore` in the top-level `conftest.py`.

### Regression tests

`tests/test_regression/` uses `pytest-regressions` (`num_regression`) to lock in numerical output baselines for algorithms under `pypomp/functional/`.

If an algorithm's output intentionally changes (e.g., due to updated internal random key splitting, modified default hyperparameters, or numerical improvements), the saved baseline CSV files must be updated.

To regenerate baseline CSV files:

```bash
# Regenerate baselines for a specific regression test (Recommended)
pytest tests/test_regression/test_abc_regression.py --force-regen

# Regenerate baselines for all regression tests
pytest tests/test_regression/ --force-regen
```

> [!TIP]
> After regenerating baselines, always inspect the changes via `git diff tests/test_regression/` to verify that the numerical diff matches your expectations before committing.

Coverage spans two model families deliberately: the linear-Gaussian fixtures exercise the common path, and `test_sir_regression.py` covers the accumulator reset, discrete measurement density, and non-trivial parameter transform that LG does not.

---

## 4. Filtering Backends

The particle filters (`pfilter`, and the perturbed filter of `mif`) advance each observation interval through an `IntervalEngine` (`pypomp/core/algorithms/engine.py`): propagating the particles, evaluating the measurement density, perturbing the parameters, and resampling. `engine_for(struct, per_particle)` picks it. The other algorithms (`mop`, and so `train`, `simulate`, `abc`) call only its `propagate` and do the rest on XLA.

- `XlaEngine` runs the struct's own JAX functions. It is what every struct gets unless its `backend` field says otherwise.
- A struct's `backend` (default `None`, meaning XLA) holds a `Backend`. Its `engine(struct, per_particle)` returns an engine, or `None` for functions it wasn't built from, such as an `rproc_pf` the user replaced with `struct._replace`; those run on XLA. Its `launch(mesh)` returns the context that `run_jax_batch_sharded` runs multi-device calls in.
- The CuTe backend (`pypomp/cute`) is `CuteBackend`, and its engine `CuteEngine` subclasses `XlaEngine`, overriding only the steps it has kernels for. `Pomp.to_struct` builds it through `pypomp.cute._build`, which translates the model and checks the kernels against XLA at the parameters it is given (the estimation method's `theta`). The result is cached on the model per backend, generator and check setting.

A new backend implements `Backend` and an engine. The filters need no changes.

---

## 5. Building Documentation

The documentation is written using Sphinx and is automatically built and hosted at [pypomp.readthedocs.io](https://pypomp.readthedocs.io) after each push to the `main` branch.

To build the HTML documentation locally:

```bash
# Navigate to the docs directory
cd docs

# Build HTML pages using Make
make html
```

---

## 6. Continuous Integration

Two workflows cover everything:

**`.github/workflows/ci.yml`** runs on every push to `main` and on pull requests:

| Job | What it does |
| --- | --- |
| `checks` | `pre-commit run --all-files` (ruff lint, ruff format, pyright) and the docstring examples |
| `test` | `pytest -m "not heavy"` on Python 3.12 and 3.14, Ubuntu and macOS |
| `build` | Builds the sdist and wheel, `twine check --strict`, installs the wheel into a clean venv and imports it |
| `docs` | Builds the Sphinx documentation |

Because `checks` runs pre-commit, CI executes the exact tool versions pinned in
`.pre-commit-config.yaml`. To upgrade a linter, run `pre-commit autoupdate` — CI follows
automatically, with no workflow edit.

Consecutive pushes cancel superseded runs, so only the latest commit is tested. Release-triggered
runs are exempt: release.yml passes a run-scoped `concurrency-key`, so a push to main cannot
cancel a release in progress.

To run the full Python matrix (3.12–3.14), the heavy tests, the oldest-dependency tests, or the CPU
parallel-scaling timings without cutting a release, use **Actions → CI → Run workflow** and tick
`full-matrix`, `run-heavy`, `run-oldest-deps`, `run-cpu-scaling` and/or `run-gpu`. Doing this before a
release is worthwhile, since heavy tests do not run on ordinary pushes. `run-cpu-scaling` is
worth ticking on a branch after changes to the sharding code in `pypomp/core/algorithms/helpers.py`.

The oldest-dependency job pins every runtime dependency to its `>=` floor in `pyproject.toml`
(via `tools/dependency_floors.py`, which rejects a dependency without one), installs them
together on Python 3.12, and runs the light tests, skipping `tests/test_regression/`: those
baselines are recorded with the latest JAX and differ at float32 rounding level on older
releases. Releases run it, so a release cannot claim a floor that no longer works; tick
`run-oldest-deps` after changing a floor or adding a dependency.

Heavy tests run in their own single-cell job (Ubuntu, 3.14) rather than across the matrix:
accuracy and convergence results should not vary by interpreter or OS, so running them on every
combination costs ten times the runner time for the same signal.

The CPU parallel-scaling timings (see §3) get their own single-cell job for a different reason:
they are wall-clock measurements, so they need a runner's cores to themselves rather than
competing with xdist workers. The job runs on every push to main, on releases, and when
`run-cpu-scaling` is ticked. Hosted runner VMs vary in speed, but serial and parallel are
timed on the same VM and the test only fails if parallel is more than 2x slower than serial.

The GPU tests (`tests/test_cute`) need an NVIDIA GPU of compute capability 8.0 or newer, which
GitHub's hosted runners lack, so the `gpu` job rents one from [Modal](https://modal.com) (an L4,
or an A10 when L4s are scarce) through `tools/modal_gpu_tests.py`. Each run is billed to the
Modal account, so it runs only on releases, when `run-gpu` is ticked (e.g. on a pull request's
branch), and on pushes to `main` that change what the GPU tests depend on (`pypomp/`,
`tests/test_cute/`, test and build config, or the job itself). The job fails rather than skipping if
the backend is unavailable on the rented GPU, and uploads coverage under the Codecov flag `gpu`,
which `codecov.yml` carries forward to commits the job skipped. JAX's compilation cache persists
between runs on the Modal Volume `pypomp-jax-cache`; deleting it makes the next run compile
everything again, which takes about twice as long. It needs the repository secrets `MODAL_TOKEN_ID` and
`MODAL_TOKEN_SECRET` (created at modal.com/settings/tokens). To run it from your own
machine instead, `pip install modal`, `modal token new`, then
`modal run tools/modal_gpu_tests.py --pytest-args "tests/test_cute -x"`.

---

## 7. Releases & Publishing to PyPI

Releases are driven by `.github/workflows/release.yml` using **PyPI Trusted Publishing**. The
release workflow *creates* the tag once everything has passed, rather than being triggered by one.
If a release fails at any stage, no tag is created — fix the problem, commit normally, and run it
again. There is no tag to delete.

### Cutting a release

1. **Bump the version.** `make bump` rewrites `pyproject.toml`, `CITATION.bib` and `README.md`
   (`docs/source/conf.py` reads the version out of `pyproject.toml` and needs no edit):
   ```bash
   make bump VERSION=0.4.9
   git diff                      # confirm the three files
   git commit -am "chore(release): v0.4.9"
   git push origin main          # ordinary CI run; wait for green
   ```
2. **Start the release.** Go to **Actions → Release → Run workflow**, and type the version
   (`0.4.9`) to confirm. This is checked against `pyproject.toml`; it is a confirmation, not a
   source of truth. Alternatively:
   ```bash
   gh workflow run release.yml -f version=0.4.9
   ```
3. **Approve.** Once the guard and the full test suite pass, the run pauses for manual approval.
   Click **Approve** to publish, or **Cancel** to abort with nothing created.

The tag is derived as `v` + the `pyproject.toml` version, so version `0.4.9` produces tag `v0.4.9`.
Keep the two in sync by putting whatever form you want in `pyproject.toml` — a 4-component version
(`0.4.9.0`) produces a 4-component tag.

### What runs, in order

```
guard          version consistency; tag must not already exist; HEAD must be on main
  ↓
ci.yml         full 3.12–3.14 matrix on Ubuntu and macOS, plus the heavy-test,
               oldest-dependency and GPU jobs, checks / build / docs
  ↓
publish        ⏸ pauses for manual approval
  ↓            downloads the distributions ci.yml already built and smoke-tested
               attests build provenance
               creates and pushes the tag        ← first side effect
               uploads to PyPI                   ← irreversible
               creates the GitHub Release
```

Every side effect is at the end, ordered by how hard it is to undo.

### Release candidates

Pre-release versions work without any special handling:

```bash
make bump VERSION=0.4.9rc1
```

`pip install pypomp` will **not** pick these up — pip ignores pre-releases unless you pass `--pre`
or pin the exact version — so they are safe to publish to real PyPI. Two differences from a final
release: `make bump` leaves `CITATION.bib` and `README.md` alone (citing a release candidate would
be wrong, and the guard skips those checks to match), and the GitHub Release is marked as a
pre-release so it is not shown as "Latest".

### If something fails

Nothing is tagged or published until you click Approve, so any earlier failure costs only time.
Fix it, commit, and run the workflow again.

The one exception is the PyPI upload itself. **A PyPI version number can never be reused**, even
after deleting the release. If the upload fails partway, re-running is safe (`skip-existing` fills
in whatever is missing). If it succeeds with the wrong contents, there is no fix: bump to `0.4.9.1`
and release again, optionally yanking the bad version on PyPI.

You can verify the version files at any time without starting a release:

```bash
make check-version VERSION=0.4.9
```
