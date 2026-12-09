# Platform models and transfer costs

## Platform format

`Platform` represents compute instances, addressable memories and shared physical connections in `fhelium-platform-1`. `components` contains hardware model templates with compute capabilities and on-chip caches. `nodes` contains GPU instances, one CPU compute node and one host memory node per NUMA domain, GPU DRAM nodes, PCI bridges, socket interconnects, NVSwitches and NICs. `links` describes shared physical segments. `routes` describes endpoint transfers. `sources` assigns provenance to fields: `device` for discovery, `nominal` for specifications, `calibrated` for measurements, `class` for values inherited from a measured hardware or path class, and `supplied` for caller changes.

GPU nodes carry their `pci_bus_id`; `gpu<N>` labels use physical device indices where the native management API provides them. `Platform.node_for_pci(address)` resolves an instance, and `Platform.device_nodes()` maps the current process's CUDA indices through PCI identities. NVML discovery includes the complete physical NVIDIA GPU graph when `CUDA_VISIBLE_DEVICES` exposes a subset; this mapping contains only the process-visible devices. Hidden GPUs inherit a visible same-model component or generic defaults, with unobserved properties marked unknown. A GPU's addressable memory is a separate node such as `gpu4.dram`; its component stores compute properties and caches. CPU nodes name their local host memory and record hardware topology, available SIMD instructions, measured thread count and modular multiplication throughput.

```python
import json
from pathlib import Path
from fhelium import compile as fc

platform = fc.Platform.local()
Path("platform.json").write_text(json.dumps(platform.dumps()))
platform = fc.Platform.parse(json.loads(Path("platform.json").read_text()))
target = platform.view("gpu0")
```

`Platform.parse` accepts a local platform name, JSON object text or a dictionary, and `dumps` returns a JSON-compatible dictionary. A platform may carry `cost_tables` by Target identity for what-if pricing. `Target.parse` and `Target.dumps` provide the single-GPU compilation view. File IO belongs to the caller. `target.replace` creates a new containing platform, changing the selected instance or memory and preserving other instances and their routes. Device-local Target fields continue to supply DLTI; host links expose `modes`, `fixed_seconds` and `copy_engines`.

A physical segment has source and target nodes, a kind, latency, and three capacities in bytes/s:

```json
{
  "source": "switch0",
  "target": "root0",
  "kind": "pcie",
  "capacity": {"forward": 56000000000, "reverse": 56000000000, "total": 112000000000},
  "latency_seconds": 0
}
```

`forward` limits traffic from source to target, `reverse` limits the other direction, and `total` limits their sum only while both directions carry active transfers. A `null` capacity supplies no constraint. Full-duplex links can have total capacity equal to the directional sum; a direction-coupled resource can have total capacity below one direction’s capacity, representing bidirectional interference without reducing isolated single-direction rates.

A route stores its ordered segment path, fixed interval in seconds and per-mode endpoint rate limits in bytes/s:

```json
{
  "path": ["numa1--host1", "root1--numa1", "gpu4.pcie--root1"],
  "fixed_seconds": 0.0000016,
  "modes": {"pinned": {"rate": 54100000000}, "pageable": {"rate": 29000000000}}
}
```

GPU execution resources are self-loop links whose source and target are the owning GPU's memory node. Each GPU has `copy-engine` resources for `direction: "out"` and `direction: "in"`, and an incoming `p2p-write` resource; `owner` names the GPU instance. Their directional capacity uses `forward`. Copy-engine resources also carry nullable `serial`: true admits one CE transfer at a time in issue order, false permits concurrent sharing, and null leaves serialization unidentified. H2D routes end with CE-in, D2H routes begin with CE-out, and direct P2P routes begin with the source CE-out and end with the destination P2P-write resource. NCCL uses SM transfers: its P2P traffic traverses P2P-write and its SHM traffic traverses the physical D2H/H2D paths, with all CE resources excluded.

GPU peer routes use `p2p` or `host-staged`; a staged route also names its staging memory. Their `topology` field records the native peer path category, such as PIX, NODE or SYS. Hardware peer access and NCCL transport selection are separate observations. CPU-to-memory routes expose `read`, `write` and `copy` modes. Raw samples, repeated measurement dispersion, fit diagnostics and held-out validation errors belong in the calibration report, separate from the platform.

## Shared transfer rules

For an isolated transfer, the rate is the minimum of its mode's endpoint limit, every traversed directional capacity. The time for `bytes` is `fixed_seconds + bytes / rate`. Each repeated traversal consumes the corresponding segment capacity again. Changing a segment capacity therefore affects all routes traversing it, including routes with measured endpoint limits.

Concurrent payload transfers use max-min fairness. Progressive filling raises all unsatisfied flows equally until a route limit or shared capacity is reached, freezes the flows constrained there, and continues filling the remaining flows. Directional constraints always participate; a total constraint participates only when active transfers occupy both directions of its segment. Serial CE resources admit the first issued eligible transfer; later transfers receive zero rate until that resource is released. Waiting time precedes the copy's actual admission and is recorded separately from its active copy span. The dependency scheduler recomputes rates whenever a payload transfer starts or finishes; fixed intervals precede payload transmission. A completed flow releases capacity for the remaining flows.

The model uses equal max-min sharing; mixed DMA/P2P concurrency, PIX bidirectional interference and unequal allocation between local and cross-NUMA transfers are known limitations.

`fhelium.compile.cost._transfers.TransferRates(platform)` prepares the constraints. `rate(source, target, mode)` returns an isolated rate; `rates({id: (source, target, mode)})` returns the current allocation without storing active-flow state. Construct a new allocator after changing the platform. CostModel and dependency scheduling consume this implementation.

`CostModel(platform, node="cpu0")` uses the CPU's measured modular multiplication throughput and CPU-to-host routes. `kernel(record, memory_node="host1")` and `program(description, memory_node="host1")` select remote NUMA memory; `memory_seconds("host1", read_bytes, write_bytes)` prices memory traffic directly. Other CPU integer operations require a supplied `compute.capabilities.integer_ops` throughput. GPU timing accounts for occupancy, cache reuse and kernel-family factors.

GPU `compute.capabilities` can include `l2_request_rate` in requests/s and `l2_sector_rate` in bytes/s. A gather stream counts each distinct 128-byte source line and each distinct 32-byte source sector once per thread block. Its L2 service time is `requests / l2_request_rate + sector_bytes / l2_sector_rate`; ordinary reads use the L2 read bandwidth. These times participate in the kernel's full hardware maximum alongside computation, DRAM/L2 traffic and issue latency. `Target` exposes the rates as `devices.gpu.l2_request_rate` and `devices.gpu.l2_sector_rate`. Both fields default to `None`: an unknown request rate contributes zero request time, and an unknown sector rate uses the L2 read bandwidth.

Gather calibration fits the two rates against the complete hardware prediction, excluding implementation-family factors. Training covers multiple ring dimensions, working-set sizes and Galois permutations, including rotation step 1 and conjugation. A third ring dimension and another permutation supply held-out samples; coefficient automorphisms supply additional controls. Raw timings, request counts, sector bytes and prediction errors remain in the calibration report.

## Discovery and calibration

`csrc/runtime` discovers CPU topology, NUMA memories, caches and SIMD capabilities, GPU properties, PCI ancestry, NVLink and NIC placement. The always-built `runtime_info` extension provides CPU discovery and benchmarks; CUDA or HIP adds GPU discovery and raw transfer measurements. Python assembles the platform graph and orchestrates calibration. NIC throughput is outside the calibration scope.

`fhelium platform show` displays discovered resources and available calibration, `--json` emits the platform, and `--name NAME` selects a locally imported platform. `fhelium platform list` lists local calibration files and named platforms. `export FILE` combines Target values, the Platform and cost tables in a `fhelium-calibration-1` record; `import FILE` verifies device and build identities before local replacement, while `import FILE --name NAME` keeps the exported data and its build identity for what-if analysis. Calibration runs seven stages and writes both output files after each completed stage:

1. Discover the graph and nominal capacities.
2. Measure one GPU per hardware class and each CPU NUMA domain. CPU memory benchmarks use allowed affinity and optionally a supplied thread count, including access to remote NUMA memory. Other same-model GPUs inherit class parameters.
3. Scan transfer sizes and fit endpoint rate and fixed time. Routes are grouped by endpoint hardware, path kind sequence and socket crossings; one selected representative is measured per class unless `--all-routes` is requested.
4. Identify shared segment capacities from complete transfer observations. Segments carrying the same per-route directional traversal counts, up to reversing their orientation, form an equivalence class with one representative. Every traversal contributes its payload bytes, including an upstream segment crossed in both directions by one redirected flow. Every isolated and concurrent measurement provides directional and total lower bounds along its paths, including combinations excluded from capacity fitting; the report records the largest observed bound. The concurrent byte rate at each resource is its share of the measured aggregate rate. The shared stage includes a bidirectional P2P representative for every peer path type crossing each measured segment class. Homogeneous saturated observations identify capacities: resources whose lower bounds establish excess capacity within the existing sample/event timing tolerance are excluded, and an observation is assigned only when one equivalence-class direction remains. Zero or multiple remaining candidates are unidentified. Capacity comparisons use the ranges of the two aggregate-span samples, with the event timing floor; the isolated-baseline noise used for serialization classification does not enter this comparison. Each accepted estimate is raised to the observed lower bound when their difference is within that tolerance, and the minimum of these adjusted estimates becomes the capacity. An estimate outside tolerance is excluded; without an attributable saturated observation the capacity remains `null`. Report `sources` contain the observed `rate`, adjusted `capacity_rate` and selection reason; `lower_bound_source` identifies the measurement supplying the bound. The report also includes mixed-group measurements and validation results.
5. Fit kernel-family factors using the platform produced by the preceding stages, including with `--no-store`. When a hardware class has at least two selected GPUs and NCCL is available, collective calibration measures one two-rank pair for each native peer topology among the selected devices. NCCL logs identify each pair's transport. Feasible four- and eight-rank PCI-ordered prefixes serve as validation groups. Each group starts one fresh rank per device; the report records the chosen devices and PCI addresses.
6. Measure paired operation-price errors for key layouts and coefficient/NTT basis conversions.
7. Compare held-out mixed and multi-flow combinations with predicted shared rates; include errors and raw samples in the report.

```sh
fhelium platform calibrate --devices 0,1 --rounds 2 \
  --output platform.json --report calibration-report.json
fhelium platform calibrate --devices 0000:42:00.0 --threads 24 \
  --all-routes --no-store --output selected-platform.json
```

`--devices` accepts comma-separated PCI addresses or physical NVML indices. The CUDA CLI resolves these through NVML and sets `CUDA_VISIBLE_DEVICES` to their UUIDs before CUDA discovery, while discovering the full physical topology. GPU measurements select their owning device before allocating or registering resources and restore the caller’s driver context afterward. Only selected visible devices receive CUDA resources; other physical devices remain in the topology with inherited class values. `--rounds` repeats measurements and selects the maximum rate or throughput and minimum fixed interval. `--no-store` writes the requested platform and report without updating the calibration cache. Reports contain the completed stages so an interrupted later stage preserves earlier work. Python API callers that require contexts only on selected GPUs must set `CUDA_VISIBLE_DEVICES` before CUDA initialization, because Torch’s first peer copy preallocates an event pool on every visible GPU.

Transfer samples use five consecutive large copies or fifty 4 KiB copies after warm-up. Each native call returns raw per-copy intervals; fitting uses the median of five samples. Pinned and peer transfers use device events, and pageable transfers use synchronized host wall time including staging. Pageable host blocks rotate through a working set larger than the NUMA domain's total L3. CPU STREAM-style copy bandwidth counts read plus written bytes. CPU Montgomery throughput measures independent products over L1-resident arrays and reflects the compiler instruction set of the installed native build.

## Copy descriptions and implementation cost

Description capture records copy direction, source and target CUDA indices, pinned status and host NUMA location. Pageable `copy_` and `_to_copy` calls with matching contiguous storage enter the captured graph as raw asynchronous copies; description inspects the graph without executing it. Known host NUMA locations select the corresponding host node, and physical PCI mapping resolves GPU nodes.

Hardware-route costs and Torch copy implementation overhead remain separate. `calibrate_copies` measures consecutive 4 KiB `torch.copy_` intervals and subtracts the hardware prediction. The nonnegative residual is stored as `copy.<kind>[.pinned|.pageable].overhead_seconds` in the build-specific family table. `CostModel` adds this residual for implementation timing; `program(..., families=False)` uses hardware costs. Same-device DtoD uses the device-memory copy model.

On a Threadripper PRO 9965WX and RTX PRO 6000 Blackwell Max-Q Workstation Edition at 300 W, a 16 MiB pinned upload took about 296 µs after sequential host initialization and 0.50–0.56 ms after multithreaded Torch CPU writes.

Collective families use `collective.<kind>` with `overhead_seconds`, dimensionless `efficiency` and nullable `rate_limit` in bytes per second. Calibration measures `all_gather`, `broadcast`, sum `reduce_scatter` and `gather` on int32 tensors over per-rank block sizes of 4 KiB, 64 KiB, 1 MiB, 4 MiB, 16 MiB and 64 MiB. Each case has three warm-up calls and seven timed calls; each timed sample uses the longest CUDA-event interval among all ranks. Payload bytes are all-gather input times `ranks - 1`, reduce-scatter input times `(ranks - 1) / ranks`, and one transferred block for broadcast or gather. Shared-route allocation for the complete group supplies the slowest flow's reference rate. For each kind, P2P calibration minimizes squared time residuals for `overhead + bytes / min(rate_limit, efficiency * shared_rate)`, after subtracting route fixed time. It evaluates the linear regions and their transition points in inverse-rate coordinates; overhead is nonnegative. With only one route speed, `rate_limit` remains null and the fit determines efficiency and overhead. Null denotes an unbounded implementation rate. Rank count changes payload bytes and route competition; the family and its once-per-call overhead are shared across rank counts. Broadcast follows the rank-order chain beginning at its root. Ring and broadcast-chain transfers use the slowest effective edge rate; gather completes when all peer-to-root transfers finish. An absent family uses unit efficiency, no implementation cap and zero overhead. The report includes per-rank samples, selected groups, joint fit residuals, process startup time and rank-zero wall time per case. Calibration groups P2P measurements by kind, with separate transport training and validation groups. NCCL GRAPH/INIT records identify the selected transport.


Endpoint access calibration also measures fan-in and fan-out for every selected GPU. It selects two peer paths with the least additional shared routing, then measures them together and with the local host route. When only one peer is available, two independent requests on that path identify CE serialization. CE P2P flows with one common GPU endpoint and direction may qualify across path categories. All traversed resources participate in lower-bound exclusion and unique-candidate attribution. They still require overlapping execution, saturation of every flow, a unique capacity candidate and consistency with observed lower bounds. Their assigned capacity sources carry `capacity_basis: endpoint_access_multi_path`. Peer-plus-host mixtures contribute lower bounds only.

Copy-engine serialization is identified from homogeneous same-source P2P fan-out. Serial completion prefixes establish `serial: true`; overlapping saturated observations establish `serial: false` and can identify a capacity under the shared-resource rules. Conflicting observations leave serialization unknown. A serial CE resource uses queueing without a fitted byte-rate capacity. Incoming P2P-write capacities use P2P fan-in and the same lower-bound and unique-candidate rules as other resources; host DMA observations do not traverse this resource. Mixed D2H/P2P observations remain independent validation data.

Collective cost tables store normal communicator observations in `collective_transports.groups`, two-device observations in `collective_transports.pairs`, topology-majority fallbacks in `collective_transports.topologies`, and implementation limits in `collective_transports.rate_limits`, keyed by transport name. NCCL GRAPH/INIT logs supply the directed rank edges and their P2P or SHM selection; physical PCI addresses identify observed communicators and device pairs. SHM uses the receiving GPU's host memory and two simultaneous payload legs, GPU-to-host and host-to-GPU, whose fixed intervals add. Each collective edge's effective rate is `min(kind_rate_limit, transport_rate_limit, efficiency * shared_route_rate)`; missing limits are unbounded. P2P measurements determine kind factors, and independent homogeneous SHM measurements determine the shared SHM implementation limit. Validation groups do not enter either fit. Lookup first matches the complete communicator group, then an observed two-device pair, then the observed topology majority. A match short of the complete group is marked inferred in the analysis record. Recorded rings preserve the physical ordering selected by NCCL; collective records express that ring in global ranks. Controlled SHM training records its override and does not replace normal communicator observations.

PCI peer routes within a switch subtree account for ACS redirection. Readable request/completion redirect control bits take precedence. When those controls are unavailable, distinct known IOMMU groups select a path up to the PCI root complex and back; missing groups select the internal switch path. GPU nodes carry `iommu_group`, PCI bridge nodes carry nullable `acs_control`, and redirected routes record `redirect_basis`. Their `sources` entries identify the device observations. Native discovery reads these fields without changing PCI configuration or requiring elevated permissions.

Each discovered NUMA domain has one shared host IO resource, represented by `ioN--numaN`. Its PCI root complexes attach to the IO node; root-port-to-RC and RC-to-IO links are topology attachments with no independent capacity. Host streams from different root complexes contribute together to the IO resource's lower bounds, which distinguish aggregate CPU IO capability from one PCIe uplink. Attachment links do not enter capacity fitting.

For P2P observations, inter-socket and host IO candidates are compared with pure-P2P lower bounds. Faster host DMA alone does not exclude a P2P limitation there. Every assigned physical capacity must also satisfy the complete all-traffic lower bounds within the existing timing tolerance. A candidate that could represent a P2P-specific limitation but contradicts that universal capacity remains unresolved and prevents attribution to an endpoint stage. Reports include both sets of lower bounds and their source observations.

Local models use generic defaults, runtime device queries and local calibration in increasing precedence. Kernel-family coefficients default to one without a cost table. Price-dependent key-layout and hoisting decisions then use their default plans; compilation and analysis continue, with one calibration warning per device per process. Named platform tables take precedence over local tables so predictions use the exported machine's calibration. Specialization statistics and execution manifests record whether cost data was available and the build that produced it.

Operation-price calibration uses `slots32768_scale40_levels29_boot13` and eight hoisted rotations per program. Key-layout pairs cover levels 0, 4, 16, 25 and 29 at batches 1 and 4, comparing the current default with the fastest predicted alternative admitted by the compiler's shared candidate and noise rules. Points with only one admitted layout are skipped. Exact versus normalized-CRT conversion is measured for coefficient rotations at levels 28, 16 and 4 with batch 1, and for NTT rotation/product sums followed by rescale at levels 28 and 16 with batches 1 and 8. The report records each pair’s predictions, CUDA Graph timings and numerical errors. Three timing samples follow two calls; a relative sample range above five percent selects ten samples. The dimensionless margin is the linearly interpolated 90th percentile of `abs(predicted_B / predicted_A - measured_B / measured_A)` within each decision kind. `operation_uncertainty` stores these margins in the local cost table, and the report records the stage's wall time and peak allocated/reserved memory. Without calibrated margins, price selection cannot increase memory.

`knobs.calibration` (`FHELIUM_CALIBRATION`) selects an exported calibration file or an imported name for local models. The same device/build checks as local import apply before its data is used. The record supplies the hardware calibration and cost tables without installation. `targets/`, `cost/` and `platforms/` share the `knobs.cache_dir` root; disabling compile-cache persistence leaves those calibration directories at `~/.cache/fhelium`.
