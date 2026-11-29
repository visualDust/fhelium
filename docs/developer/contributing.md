# Contributing to FHElium

Contributions should preserve FHElium's mathematical semantics and value-state invariants across Python, PyTorch tensors, C++/CUDA operators, generated API reference, examples, and documentation.

## Prepare the source tree

Both workflows build the compiler extension against LLVM/MLIR 23.1.6. Build that installation once per machine and export its CMake package directory before the first environment build:

```bash
uv run --no-project --with cmake==4.4.2 --with ninja==1.13.0 --with nanobind==2.15.0 \
  python packaging/build_mlir.py \
  --prefix "$HOME/.local/opt/fhelium-mlir" \
  --work-dir "$HOME/.cache/fhelium-mlir-build"
export FHELIUM_MLIR_DIR="$HOME/.local/opt/fhelium-mlir/lib/cmake/mlir"
```

The script requires `cmake`, `ninja`, and `nanobind` in the running Python environment, which `uv run --with` provides without a project environment; `python packaging/build_mlir.py` runs it in an environment that already contains them. On Windows it runs in a Visual Studio 2022 Developer PowerShell for x64. [Installation](../tutorial/installation.md) describes its configuration. Editable builds install the `fhelium._mlir` package, including its type stubs, into the ignored `fhelium/_mlir/` directory of the checkout.

Choose one environment workflow for a checkout. Use separate virtual environments when validating both workflows because the uv environment selects the locked Torch build while the pip environment preserves a Torch build chosen by the contributor.

### Locked uv environment

The tracked lock defines the default developer environment and requires uv 0.9.17 or newer:

```bash
uv sync --locked
source .venv/bin/activate
pre-commit install
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. The sync installs the development tools and builds FHElium as an editable package.

### Environment with a selected Torch build

Create and activate a virtual environment, install the intended Torch package, then build FHElium without build isolation:

```bash
python -m pip install --group build
python -m pip install \
  --editable . --verbose --no-build-isolation --no-cache-dir
python -m pip install --group dev
pre-commit install
```

`--no-build-isolation` lets native configuration inspect the selected Torch ABI. `--no-cache-dir` prevents reuse of a wheel built for another Python, Torch, CUDA, or C++ ABI.

### Development tools and repository metadata

The development files have separate responsibilities:

- `pyproject.toml` declares build and development dependency groups;
- `uv.lock` records the locked developer resolution;
- `packaging/release_matrix.json` declares the Python, Torch, CUDA, operating system, and artifact configurations used for releases;
- `justfile` provides optional shortcuts and does not define dependencies or release support.

Running `just` without a recipe lists available commands. Cleanup requires a named recipe such as `just clean-build`; no default command deletes build or environment files. `just check` runs Ruff, Pyright, and pytest.

Use the build shortcut matching the active environment when native source changes:

```bash
just NATIVE_BACKENDS=CPU build-uv
just NATIVE_BACKENDS=CPU+CUDA build-pip
```

The shortcuts rebuild the editable extension and refresh the ignored `build/compile_commands.json` used by `.clangd`. The refresh step selects the ABI-specific database for the active CPython interpreter and replaces uv's temporary isolated-build Torch include paths with the active environment's persistent Torch include paths. To refresh editor data after a direct build, run:

```bash
python scripts/refresh_compile_commands.py
```

The lock defines the reproducible default development environment. `packaging/release_matrix.json` defines the formal Python, Torch, CUDA, and operating-system artifact configurations.

Native binaries are specific to the Python, PyTorch, CUDA, and C++ application binary interfaces (ABIs) and to the GPU architectures selected when they were built. Do not validate a change against an unrelated cached wheel.

## Development checks

The repository provides Python linting, type checks, behavior tests and static API-documentation generation:

```bash
ruff check fhelium tests examples scripts
ruff format --check fhelium tests examples scripts
pyright
pytest -q
python scripts/generate_api_docs.py
npm --prefix docs run typecheck
npm --prefix docs run build
```

The generic Python checks do not establish CUDA execution, distributed correctness or wheel compatibility. Those properties require execution on the relevant device, process topology or installed-wheel environment. A numerical acceptance criterion describes the intended error bound; a proposed change to that bound needs a mathematical rationale and measured error distribution.

## Documentation changes

Every public API change must update the generated docstring source and the curated page that places the symbol in the API hierarchy. Every numbered example must retain a direct tutorial source link and a concrete opening explanation.

Follow the [documentation contributor guide](documentation.md) for page roles, API directives, generated-reference commands, diagrams, source links, and site validation.

## Review evidence

FHElium uses direct, coherent API changes for unreleased or intentionally breaking surfaces. A contribution should state:

- the problem and supported behavior after the change;
- affected public paths and serialized formats;
- mathematical, numerical, security, and ownership assumptions when affected;
- validation evidence and hardware/software environment;
- migration steps when existing public behavior or requirements change.

Security-sensitive changes need a documented threat model. Performance claims need a reproducible benchmark definition and environment that measures the claimed CKKS workload.

## Useful entry points

- [Repository documentation conventions](documentation.md)
- [System architecture](../concepts/architecture/system-overview.md)
- [Native operator workflow](native-operator-workflow.md)
- [Installation and native source build](../tutorial/installation.md)
- [Benchmark framework API](../api/fhelium/benchmarks/model.md)
