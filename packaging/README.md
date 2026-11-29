# FHElium packaging tools

This directory contains the commands used by the manually dispatched release workflow. They validate artifact identity, build Linux and Windows wheels, prepare the static Simple Repository, and publish or probe release objects. Archive inspection checks metadata and dependencies; installed-wheel verification executes selected native operations.

## Declarations

- `release_matrix.json` declares four Linux and four Windows configuration identities, each built for CPython 3.12 and 3.13 (16 cells total).
- CUDA configurations declare native cubin targets separately from the selected PTX target; the same declaration drives Linux and Windows compiler flags, native manifests, and wheel image checks.
- `release_matrix.schema.json` validates the JSON structure.
- `matrix.py` validates cross-field rules and projects the documentation install catalog.
- `manylinux_2_28*.Dockerfile` define the three Linux build environments. Each image contains the LLVM/MLIR installation of `build_mlir.py` in a build stage that the three images share.

```bash
python -I packaging/matrix.py validate
python -I packaging/matrix.py cells
python -I packaging/matrix.py show torch215-cu132
python -m pytest packaging/test_release_repository.py
```

## Wheel construction

- `build_mlir.py` builds the pinned LLVM/MLIR 23.1.6 installation that the compiler extension `fhelium._mlir` links. The Linux images build it in their shared stage; the Linux verification job and the Windows builder keep it in the runner tool cache between runs.
- `release_dependencies.py` is the scikit-build-core metadata provider of the runtime dependencies. Wheel builders pin the Torch requirement and add configuration-specific runtime requirements through `FHELIUM_RELEASE_TORCH_REQUIREMENT` and `FHELIUM_RELEASE_RUNTIME_REQUIREMENTS`.
- `build_wheel.py` is the workflow entry point for one declared cell. It orchestrates the platform builder and installed-wheel verification, including target-host CUDA execution for Linux CUDA cells.
- `linux_wheel.py` builds one manylinux wheel inside its selected container.
- `linux_wheel_check.py` checks Linux wheel metadata, ELF dependencies, native manifest, RPATH, and CUDA image declarations.
- `windows_wheel.py` selects the declared MSVC/SDK/CUDA environment, builds one Windows wheel, and checks its metadata, PE dependencies, native manifest, local-path absence, and CUDA images.

Installed-wheel verification uses a caller-owned `--work-root`; Windows builds require the same root for their build environment. The release workflow places the physical root under the runner's temporary directory and maps it through a temporary short drive alias for Windows path-length limits. The alias is removed after the build. Standalone operators can select one dedicated task root. Each Windows matrix cell receives separate build-environment, native-build, archive-inspection, and installed-wheel verification directories below that root. FHElium's CMake configuration supplies deterministic MSVC and CUDA host-link options. Windows wheels import Torch's `libiomp5md.dll`; they must not import VCOMP.

## Repository preparation and publication

- `prepare_release.py` collects all declared wheels, writes the release manifest, and generates PEP 503 HTML and PEP 691 JSON pages.
- `merge_repository.py` merges previously published wheel records into the new cumulative pages.
- `repository_check.py` checks the candidate tree, manifest hashes, catalog, and HTML/JSON projections.
- `publish_release.py` uploads immutable artifacts before mutable index pages.

Published wheel objects are immutable. An existing object is accepted only when its bytes match the candidate. Index pages are cumulative and are published after every wheel and release manifest is available.

## Remote identity probes

- `release_identity.py` checks project version and local/remote tag identity.
- `repository_probe.py` checks declared Simple Repository routing and content negotiation.
- `artifact_probe.py` compares public wheel and manifest bytes with the local release manifest.
- `pypi_probe.py` compares the public sdist with the locally built sdist.

These commands compare release artifact identities and inspect published repository responses.

## Workflow

`.github/workflows/release.yml` is the single manually dispatched artifact workflow. Its default `build-only` mode accepts a branch, commit SHA, or tag as `source_ref`, then:

1. validates the source and matrix;
2. builds eight Linux wheels and eight Windows wheels on separate runners;
3. executes minimal native wheel checks;
4. prepares and validates one combined repository candidate;
5. preserves the candidate as a workflow artifact.

Selecting `build_scope=windows-only` resolves the source identity, validates the release matrix, and builds and uploads only the eight Windows cells. It skips project verification, Linux wheels, release-candidate preparation, and all publication jobs.

Protected `publish` mode requires an existing release `tag` matching the project version and `build_scope=all`. It performs publication only after both platform builds and candidate preparation succeed. The publication job uploads artifacts and indexes but does not execute platform installation checks. Separate Linux and Windows jobs install every declared wheel from its public index and execute CPU or CUDA operations; neither job receives PyPI or R2 credentials. After both jobs pass, the workflow preserves the source distribution, release manifest, and generated installation-catalog patch as one Actions artifact.
