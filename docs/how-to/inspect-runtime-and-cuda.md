# Inspect runtime, memory, and CUDA topology

Use the `fhelium` command-line interface to record the installed package version, inspect CUDA devices, and verify peer topology before running a benchmark or distributed workload.

`fhelium.compile.Platform.local()` constructs the machine graph from the native runtime's hardware observations. It includes CPU/NUMA memories, visible GPUs, PCI and NVLink segments, peer access and transfer routes. Live memory availability is provided separately by `fhelium.runtime.MemorySnapshot`; `fhelium.native.native_status()` reports operator-extension discovery and ABI loading.

## Inspect the machine graph

```bash
fhelium platform show
fhelium platform show --json > platform.json
fhelium platform list
```

The human-readable output lists components, nodes, physical segments and routes, with each field's source. GPU nodes carry physical PCI addresses; `platform.device_nodes()` maps process-visible CUDA indices to these instances, including sparse `CUDA_VISIBLE_DEVICES` selections. Listing the machine queries hardware and existing calibration; transfer measurements are requested through `platform calibrate`.

```python
from fhelium import compile as fc
from fhelium.native.runtime import query_machine

observed = query_machine()
platform = fc.Platform.local()
print(observed["host"])
print(observed["peers"])
print(platform.dumps())
```

The native runtime is included in CPU-only builds, where the GPU device and peer lists are empty. Its CUDA and HIP backends add GPU observations to the host inventory.

## Reuse calibration

Normal compilation uses `fc.compile` without a Target argument. Local Target values combine generic defaults, runtime device properties and local calibration, in that order. The package contains no machine-specific calibration tables.

After calibrating one machine, export its Target values, Platform graph and cost tables together:

```bash
fhelium platform calibrate
fhelium platform export calibration.json
```

Install the exported data on another machine with matching device identities and the same native build:

```bash
fhelium platform import calibration.json
fhelium platform list
```

Import checks device and build identities before overwriting local calibration. The `targets/`, `cost/` and `platforms/` directories share `knobs.cache_dir` (`FHELIUM_CACHE_DIR`), whose default is `~/.cache/fhelium`. Setting the cache directory to `off` disables compile-cache persistence; calibration directories then use `~/.cache/fhelium`.

For what-if analysis, save the source machine’s platform under a local name:

```bash
fhelium platform import calibration.json --name comparison
fhelium platform show --name comparison
```

Names are stored under the cache root’s `platforms/` directory. `Platform.parse("comparison")`, `Target.parse("comparison")` and `fc.compile(target="comparison")` use those imported data. Named import records the exporting build identity for analysis and accepts data from another build.

For a cluster, container, CI job or read-only home, point the process directly at an exported file or imported name:

```bash
FHELIUM_CALIBRATION=/shared/calibration.json FHELIUM_CACHE_DIR=/tmp/fhelium python serve.py
FHELIUM_CALIBRATION=comparison FHELIUM_CACHE_DIR=off python serve.py
```

The second command resolves `comparison` in the default calibration directory because compile-cache persistence is disabled. Python assignment overrides the environment using the existing knobs mechanism:

```python
from fhelium import knobs

knobs.calibration = "/shared/calibration.json"
```

`Target.local()` and `Platform.local()` read the selected record and its cost tables without installing them. Device or build mismatches raise an error. This setting declares the calibration source and suppresses the uncalibrated warning. Deleting `knobs.calibration` restores the environment setting.

## Read current memory availability

Hardware topology and live memory availability have different lifetimes. Read a new memory snapshot whenever current availability matters:

```python
from fhelium.runtime import MemorySnapshot

cpu_memory = MemorySnapshot.read("cpu")
gpu_memory = MemorySnapshot.read("cuda:0")

print(cpu_memory.available_bytes)
print(gpu_memory.available_bytes)
print(gpu_memory.torch_allocated_bytes)
print(gpu_memory.torch_reserved_bytes)
```

CPU snapshots use psutil's operating-system memory report on Linux, Windows, and macOS. `available_bytes` estimates memory that can be supplied without swapping. CUDA snapshots use `torch.cuda.mem_get_info`: their availability covers the whole device and therefore reflects other processes and non-PyTorch allocations. `torch_allocated_bytes` and `torch_reserved_bytes` describe only the current process's PyTorch caching allocator and are `None` for CPU snapshots.

Each object is an immutable point-in-time reading. Call `read` again to obtain new counters. Global available memory is a process-wide capacity observation; Residency reports values owned by its manager against caller-supplied budgets.

## Record the installed version

```bash
fhelium version
```

Run the command in the same environment that will import FHElium. Package version is one part of the native application binary interface (ABI) record; also preserve the Python, PyTorch, CUDA, driver, and GPU information reported by the relevant tools.

## Measure transfer capabilities

On an idle machine, measure CPU/GPU capabilities and transfer routes:

```bash
fhelium platform calibrate --output platform.json
```

The calibrator saves the platform and a separate raw-sample report after discovery, device calibration, single-route fitting, shared-capacity isolation, kernel fitting, paired operation-price calibration and held-out validation. `--devices 0,1` selects physical NVML indices; PCI bus addresses are also accepted. `--all-routes` measures all selected routes instead of class representatives, `--rounds` controls repeats, and `--threads` restricts CPU measurements within the allowed affinity. `--no-store` writes the output and report without updating the local cache. Kernel fitting uses the just-calibrated platform in either mode. See [Platform models and transfer costs](../developer/platform-and-cost.md) for capacity rules, units and timing scope.

For multi-GPU SPMD scheduling, use the observed peer access and physical routes together with the partitioning requirements in [Choose a multi-GPU partition](choose-multi-gpu-partition.md).

## Discover benchmark commands

```bash
fhelium benchmark list
fhelium benchmark --help
```

Running `fhelium benchmark` without a subcommand opens the interactive terminal interface. For reproducible automation, use a configured non-interactive subcommand and preserve structured JSON output. See [Benchmark methodology](/benchmarks/methodology).

## Verify the outcome

Record backend availability, device identity, directional peer access, effective Torch intra-op/inter-op counts, and relevant thread environment settings. Preserve the invoking thread settings unless the caller supplies an override. Treat observations as setup evidence, not measured evaluator performance.
