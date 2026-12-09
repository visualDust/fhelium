"""Estimates of time and peak memory on a Target."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from typing import Any, cast

import numpy as np

from fhelium._mlir._mlir_libs import _fhelium_cost

from ._tables import kernel_families
from ._transfers import TransferRates, transfer_seconds
from ._describe import Description
from ._records import (
    Estimate,
    KernelRecord,
)

# Integer instructions per clock and multiprocessor for operations other than
# modular multiplications (32-bit add, logic, compare and shift).
INTEGER_OPS_PER_CLOCK = _fhelium_cost.INTEGER_OPS_PER_CLOCK
# Bytes that one thread of a kernel family without a calibrated or annotated
# value keeps in flight: four independent 32-bit loads.
INFLIGHT_BYTES = _fhelium_cost.INFLIGHT_BYTES
# Weight of the bytes of a clean (read-only) fill in the reuse distance of a
# page whose previous access wrote it: the L2 keeps written lines in preference
# to lines filled by reads.
CLEAN_FILL_WEIGHT = _fhelium_cost.CLEAN_FILL_WEIGHT
# Granularity of reuse tracking: the 2 MiB segments in which the caching
# allocator places allocations of 1 MiB and more.
PAGE_BYTES = _fhelium_cost.PAGE_BYTES

family = _fhelium_cost.family
"""The kernel family of a kernel name and implementation variant: the function name without return type, anonymous namespaces, template arguments and parameters, and without the content hash of generated kernels, followed by ``/variant``."""


class CostModel:
    r"""Estimate time and peak memory of described work on ``target``.

    A launch takes :math:`t = \max(a\,t_c,\; b\,t_m,\; t_b + t_\ell,\; f) + t_o`. The compute term is :math:`t_c = (m_{32}/R_{32} + m_{64}/R_{64} + o/R_o)\,u` for modular multiplications :math:`m` at the Target's throughputs :math:`R` by residue width, scaled from the clock of their measurement to the sustained clock, and other integer operations :math:`o` at :data:`INTEGER_OPS_PER_CLOCK` per multiprocessor and sustained clock cycle; a generated kernel takes :math:`t_c = I u/R_o` for its executed PTX instructions :math:`I`, which include its modular multiplications; :math:`u` is the inverse fraction of multiprocessors covered by a launch of less than one wave of resident blocks. The bandwidth term is :math:`t_m = \max(\sum_s r_s(1-h_s)/B_{d,r} + r_s h_s/B_{2,r} + w_s/B_w,\; \sum_s c_s/B_{2,r} + \sum_g q_g/Q + c_g/B_c)` for read and written bytes :math:`r_s, w_s` of each stream, with the L2 hit fraction :math:`h_s` of the stream's pages from their reuse distance (bytes accessed since the page's previous access; read-only fills count with weight :data:`CLEAN_FILL_WEIGHT` against a page last written) and the L2 reuse capacity, and the bytes :math:`c_s` of the 32-byte sectors that the stream's reads move from L2 to the multiprocessors, which equal :math:`r_s` for plain reads (first sum) and exceed it for gathers :math:`g` through an index table, whose L2 time adds :math:`q_g/Q` for their 128-byte line requests :math:`q_g` at the Target's L2 request rate :math:`Q` (``devices.gpu.l2_request_rate``, requests per second) and uses the L2 sector rate :math:`B_c` (``devices.gpu.l2_sector_rate``, bytes per second); without these rates, a gather's sectors move at :math:`B_{2,r}` and its requests cost nothing. The local-memory stream of register spills hits L2 for reads and writes when its stack bytes per thread times the threads resident at once fit in the reuse capacity, and otherwise goes to device memory. The issue term follows Little's law: :math:`t_\ell = \sum_s r_s (h_s L_2 + (1-h_s) L_d) / (T\,m/m_0)` for the L2 and device-memory load latencies :math:`L`, the threads resident at once :math:`T` (resident blocks, at most the grid, times threads per block) and the bytes in flight per thread :math:`m` relative to :data:`INFLIGHT_BYTES` :math:`m_0`; :math:`t_b` is the block-dispatch time of the grid. The kernel family supplies the factors :math:`a, b`, the bytes in flight :math:`m` and the latency floor :math:`f` (:func:`~fhelium.compile.cost.kernel_families`); without an entry they are 1, 1, :math:`m_0` and 0. :math:`t_o` is the Graph node interval, or the launch interval without Graphs. Program time is the sum over launches executed in order.

    :attr:`identity` is a hash fixed at construction from the Target's field values, kernel-family factors and routes incident to the selected GPU; estimates of models with equal identities are equal. Host-route fields are already part of the Target; remote-host and peer routes add their bandwidths and fixed times.

    Peak memory is the largest sum, at one launch, of the bytes of the description's lifetime rows (``Description.lifetimes``, :mod:`~fhelium.compile.cost._liveness`) whose planned interval contains that launch: Runner buffers over the ranges the schedule planner assigned, storage that the described work allocates from its allocation to its release, and storage that it uses without allocating it (inputs, keys, tables) throughout. Analysis records hold the same rows in time units.
    """

    def __init__(
        self,
        target: Any,
        families: Mapping[str, Mapping[str, float]] | None = None,
        *,
        node: str = "gpu0",
        devices: Callable[[int], str] | None = None,
    ) -> None:
        from ..target import Platform, Target

        if isinstance(target, str):
            target = Target.parse(target)
        self._device_resolver = devices
        self.cpu = (
            isinstance(target, Platform)
            and target.instance(node)["compute"]["class"] == "cpu"
        )
        if self.cpu:
            self.target = None
            self.platform, self.node = target, node
            self.families = dict(families or {})
            compute = target.instance(node)["compute"]
            capabilities = compute["capabilities"]
            self.modmul32, self.modmul64 = (
                capabilities["modmul"][width] for width in ("int32", "int64")
            )
            self.integer_ops = capabilities.get("integer_ops")
            self.launch_seconds = capabilities.get("launch_seconds", 0.0)
            self.graph_node_seconds = 0.0
            memory = target.nodes[compute["memory"]]
            self.dram_read, self.dram_write, self.dram_copy = (
                memory[f"{kind}_bandwidth"]
                for kind in ("read", "write", "copy")
            )
            self.l2_read = self.l2_write = float("inf")
            self.l2_requests = self.l2_sectors = float("inf")
            self.reuse_capacity = self.l2_latency = self.dram_latency = (
                self.block_seconds
            ) = 0.0
            self._finish_identity([target.instance(node), memory])
            return
        if isinstance(target, Platform):
            target = target.view(node)
        self.target = target
        self.platform = target.platform
        self.node = target.node
        self.families = (
            dict(families) if families is not None else kernel_families(target)
        )
        get = target.get
        self.multiprocessors = get("devices.gpu.multiprocessors")
        self.clock_hz = get("devices.gpu.clock_hz")
        # Throughputs are measured at clock_hz; kernels run at the clock
        # sustained under load.
        sustained = get("devices.gpu.sustained_clock_hz") / self.clock_hz
        throughput = get("devices.gpu.modmul_throughput")
        self.modmul32 = throughput["int32"] * sustained
        self.modmul64 = throughput["int64"] * sustained
        self.integer_ops = (
            self.multiprocessors
            * self.clock_hz
            * sustained
            * INTEGER_OPS_PER_CLOCK
        )
        self.launch_seconds = get("devices.gpu.launch_seconds")
        self.graph_node_seconds = get("devices.gpu.graph_node_seconds")
        self.warp_size = get("devices.gpu.warp_size")
        self.max_warps = get("devices.gpu.max_warps_per_multiprocessor")
        self.max_blocks = get("devices.gpu.max_blocks_per_multiprocessor")
        self.registers = get("devices.gpu.registers_per_multiprocessor")
        self.shared = get("devices.gpu.shared_memory_per_multiprocessor")
        self.dram_read = get("memories.device.read_bandwidth")
        self.dram_write = get("memories.device.write_bandwidth")
        self.dram_copy = get("memories.device.copy_bandwidth")
        self.l2_read = get("memories.l2.read_bandwidth")
        self.l2_write = get("memories.l2.write_bandwidth")
        # Gathers without measured L2 request and sector rates move their
        # sectors at the L2 read bandwidth.
        self.l2_requests = get("devices.gpu.l2_request_rate") or float("inf")
        self.l2_sectors = get("devices.gpu.l2_sector_rate") or self.l2_read
        self.reuse_capacity = get("memories.l2.reuse_capacity_bytes")
        self.l2_latency = get("memories.l2.latency_seconds")
        self.dram_latency = get("memories.device.latency_seconds")
        self.block_seconds = get("devices.gpu.block_seconds")
        self._finish_identity(sorted(target.flat().items()))

    def _finish_identity(self, compute: Any) -> None:
        self.transfers = TransferRates(self.platform)
        self._device_nodes: dict[int, str] | None = None
        self.identity = hashlib.sha256(
            json.dumps(
                [
                    compute,
                    self.families,
                    self.platform.routes,
                    self.platform.links,
                ],
                sort_keys=True,
                default=str,
            ).encode()
        ).hexdigest()[:16]
        prices = self.prices = _fhelium_cost.Prices()
        prices.cpu = self.cpu
        for name in (
            "modmul32",
            "modmul64",
            "launch_seconds",
            "graph_node_seconds",
            "dram_read",
            "dram_write",
            "dram_copy",
            "l2_read",
            "l2_write",
            "l2_requests",
            "l2_sectors",
            "reuse_capacity",
            "l2_latency",
            "dram_latency",
            "block_seconds",
        ):
            setattr(prices, name, getattr(self, name))
        prices.integer_ops = self.integer_ops or 0.0
        if not self.cpu:
            prices.multiprocessors = self.multiprocessors
            prices.warp_size = self.warp_size
            prices.max_warps = self.max_warps
            prices.max_blocks = self.max_blocks
            prices.registers = self.registers
            prices.shared_memory = self.shared
        for name, entry in self.families.items():
            if "compute" in entry:
                prices.set_family(
                    name,
                    entry["compute"],
                    entry["memory"],
                    entry.get("floor_seconds", 0.0),
                    entry.get("inflight_bytes", INFLIGHT_BYTES),
                )

    def memory_seconds(
        self, memory: str, read_bytes: float = 0, write_bytes: float = 0
    ) -> float:
        """Time CPU reads and writes through the selected NUMA memory route."""
        return sum(
            transfer_seconds(
                self.platform,
                self.node,
                memory,
                mode,
                size,
                rates=self.transfers,
            )
            for mode, size in (("read", read_bytes), ("write", write_bytes))
            if size
        )

    def _gpu_node(self, index: int) -> str:
        if self._device_resolver is not None:
            return self._device_resolver(index)
        if self._device_nodes is None:
            physical = any(
                "pci_bus_id" in node for node in self.platform.nodes.values()
            )
            self._device_nodes = (
                self.platform.device_nodes()
                if physical
                else {
                    int(name.removeprefix("gpu")): name
                    for name in self.platform.nodes
                    if name.startswith("gpu") and "." not in name
                }
            )
        return cast(dict[int, str], self._device_nodes)[index]

    def transfer_route(
        self, kind: str, source: int, target: int, host_numa: int | None = None
    ) -> tuple[str, str]:
        """The platform memory nodes between which a ``kind`` copy (``HtoD``, ``DtoH``, ``DtoD`` or ``PtoP``) of the described CUDA devices ``source`` and ``target`` (-1 for the host) moves data."""
        gpu = self._gpu_node(target if source < 0 else source)
        host = (
            f"host{host_numa}"
            if host_numa is not None and host_numa >= 0
            else self.platform.host(gpu)
        )
        source_node = host if source < 0 else f"{self._gpu_node(source)}.dram"
        target_node = host if target < 0 else f"{self._gpu_node(target)}.dram"
        if kind == "HtoD":
            target_node = f"{gpu}.dram"
        elif kind == "DtoH":
            source_node = f"{gpu}.dram"
        return source_node, target_node

    def _transfer_seconds(
        self,
        kind: str,
        source: int,
        target: int,
        pinned: bool | None,
        size: float,
        host_numa: int | None = None,
        implementation: bool = True,
    ) -> float:
        source_node, target_node = self.transfer_route(
            kind, source, target, host_numa
        )
        route = self.platform.route(source_node, target_node)
        mode = (
            "pageable"
            if pinned is False
            else "pinned"
            if pinned is True
            else next(iter(route["modes"]))
        )
        name = f"copy.{kind}"
        if pinned is not None:
            name += ".pinned" if pinned else ".pageable"
        overhead = (
            self.families.get(name, {}).get("overhead_seconds", 0.0)
            if implementation
            else 0.0
        )
        return (
            transfer_seconds(
                self.platform,
                source_node,
                target_node,
                mode,
                size,
                rates=self.transfers,
            )
            + overhead
        )

    # Launches ---------------------------------------------------------------

    def _check_integer_ops(self, other_ops: Any, instructions: Any) -> None:
        if (
            self.cpu
            and self.integer_ops is None
            and (np.any(other_ops) or np.any(instructions))
        ):
            raise ValueError(
                "CPU integer operation timing requires compute.capabilities.integer_ops"
            )

    def _host_memory(self, memory_node: str | None) -> str:
        return (
            memory_node
            or self.platform.instance(self.node)["compute"]["memory"]
        )

    def program(
        self,
        description: Description,
        *,
        graph: bool = True,
        families: bool = True,
        memory_node: str | None = None,
    ) -> Estimate:
        """Estimate one execution of ``description``'s launches in order, replayed as a CUDA Graph unless ``graph`` is false."""
        d = description
        n = len(d)
        sig = d.signature
        self._check_integer_ops(d.other_ops, d.instructions)
        columns = work_columns(d)
        memory = np.full(n, np.nan)
        transfer = np.zeros(n, np.int8)
        read, write = d.stream_read, d.stream_write
        if self.cpu:
            host = self._host_memory(memory_node)
            for i in range(n):
                begin, end = d.stream_offsets[i : i + 2]
                memory[i] = self.memory_seconds(
                    host, read[begin:end].sum(), write[begin:end].sum()
                )
        if "copy_kind" in d.columns:
            copy_kind = d.columns["copy_kind"]
            copies = (d.kind[sig] == 2) & np.isin(copy_kind, (1, 2, 4))
            for i in np.flatnonzero(copies):
                transfer[i] = 1
                begin, end = d.stream_offsets[i : i + 2]
                size = float(max(read[begin:end].sum(), write[begin:end].sum()))
                pinned = int(d.columns["copy_pinned"][i])
                memory[i] = self._transfer_seconds(
                    ("", "HtoD", "DtoH", "DtoD", "PtoP")[copy_kind[i]],
                    int(d.columns["copy_source_device"][i]),
                    int(d.columns["copy_target_device"][i]),
                    None if pinned < 0 else bool(pinned),
                    size,
                    int(d.columns["copy_host_numa"][i])
                    if "copy_host_numa" in d.columns
                    else None,
                    implementation=families,
                )
        breakdown = _fhelium_cost.evaluate(
            self.prices,
            columns,
            graph,
            families,
            {"memory": memory, "transfer": transfer},
        )
        seconds = breakdown["seconds"]
        # Launch count and summed seconds per kernel name, in order of first
        # launch.
        names, key = np.unique(
            np.array(
                [d.strings[k] if k >= 0 else "" for k in d.kernel], object
            )[sig],
            return_inverse=True,
        )
        counts = np.bincount(key, minlength=len(names))
        totals = np.bincount(key, seconds, minlength=len(names))
        first = np.full(len(names), n)
        np.minimum.at(first, key, np.arange(n))
        breakdown["kernels"] = {
            str(names[k]): (int(counts[k]), float(totals[k]))
            for k in np.argsort(first, kind="stable")
        }
        peak = breakdown.pop("peak_bytes")
        return Estimate(
            seconds=float(seconds.sum()),
            peak_bytes=int(peak),
            breakdown=breakdown,
        )

    def kernel(
        self,
        record: KernelRecord,
        reuse: Mapping[int, float] | None = None,
        *,
        graph: bool = True,
        memory_node: str | None = None,
    ) -> float:
        """Estimated seconds of one launch in the form of :meth:`program`, with its kernel family's factors; ``reuse`` gives the L2 hit fraction of reads by stream value (default none)."""
        read = np.array([s.read_bytes for s in record.streams], np.int64)
        write = np.array([s.write_bytes for s in record.streams], np.int64)
        if (
            not self.cpu
            and record.kind == "copy"
            and record.copy_kind in ("HtoD", "DtoH", "PtoP")
        ):
            return self._transfer_seconds(
                record.copy_kind,
                cast(int, record.source_device),
                cast(int, record.target_device),
                record.host_pinned,
                float(max(read.sum(), write.sum())),
                record.host_numa,
            )
        modmul32 = record.modmuls.get("int32", 0)
        modmul64 = record.modmuls.get("int64", 0)
        self._check_integer_ops(record.other_ops, record.instructions)
        zeros = np.zeros(len(read), np.int64)
        columns = {
            "strings": [record.kernel, record.variant],
            "kind": np.array(
                [("kernel", "memset", "copy", "other").index(record.kind)],
                np.int8,
            ),
            "kernel": np.zeros(1, np.int64),
            "variant": np.array([1 if record.variant else -1], np.int64),
            "blocks": np.array([np.prod(record.grid)], np.int64),
            "threads": np.array([np.prod(record.block)], np.int64),
            "shared_bytes": np.array([record.shared_bytes], np.int64),
            "registers": np.array([record.registers_per_thread], np.int64),
            "modmul32": np.array([modmul32], np.int64),
            "modmul64": np.array([modmul64], np.int64),
            "other_ops": np.array([record.other_ops], np.int64),
            "instructions": np.array([record.instructions], np.int64),
            "access_end": np.array([len(read)], np.int64),
            "role": np.zeros(len(read), np.int8),
            "value": zeros,
            "address": zeros,
            "read": read,
            "write": write,
            "sectors": read,
            "requests": zeros,
            "allocation_bytes": zeros,
        }
        overrides = {
            "hits": np.array(
                [
                    (reuse or {}).get(s.value, 0.0)
                    if s.value is not None
                    else 0.0
                    for s in record.streams
                ],
                np.float64,
            )
        }
        if self.cpu:
            overrides["memory"] = np.array(
                [
                    self.memory_seconds(
                        self._host_memory(memory_node),
                        int(read.sum()),
                        int(write.sum()),
                    )
                ]
            )
            graph = False
        estimate = _fhelium_cost.evaluate(
            self.prices, columns, graph, not self.cpu, overrides
        )
        return float(estimate["seconds"][0])


def work_columns(d: Description) -> dict[str, Any]:
    """The work-graph columns of the launches of ``d`` (``fhelium-compiler/Cost/Model.h``): per launch its signature's kind, kernel and variant (indices into ``strings``), configuration, resources and operation counts, its accesses, the chain of edges and the lifetime rows."""
    sig = d.signature
    # Kernel and variant strings of the signatures.
    used, index = np.unique(
        np.concatenate((d.kernel, d.variant)), return_inverse=True
    )
    named = used >= 0
    strings = [d.strings[i] for i in used[named]]
    index = index - (len(used) - int(named.sum()))
    kernel = np.where(d.kernel >= 0, index[: d.signatures], -1)
    variant = np.where(d.variant >= 0, index[d.signatures :], -1)
    lifetimes = d.lifetimes
    columns = {
        "strings": strings,
        "kind": _int8(d.kind[sig]),
        "kernel": _int64(kernel[sig]),
        "variant": _int64(variant[sig]),
        "blocks": _int64(np.prod(d.grid, axis=1)[sig]),
        "threads": _int64(np.prod(d.block, axis=1)[sig]),
        "shared_bytes": _int64(d.shared_bytes[sig]),
        "registers": _int64(d.registers[sig]),
        "modmul32": _int64(d.modmul32[sig]),
        "modmul64": _int64(d.modmul64[sig]),
        "other_ops": _int64(d.other_ops[sig]),
        "instructions": _int64(d.instructions[sig]),
        "access_end": _int64(d.stream_offsets[1:]),
        "role": _int8(d.stream_role),
        "value": _int64(d.stream_value),
        "address": _int64(d.stream_address),
        "read": _int64(d.stream_read),
        "write": _int64(d.stream_write),
        "sectors": _int64(d.stream_sectors),
        "requests": _int64(d.stream_requests),
        "allocation_bytes": _int64(d.stream_allocation_bytes),
        "edge_from": _int64(d.edges[:, 0]),
        "edge_to": _int64(d.edges[:, 1]),
    }
    if len(lifetimes.get("bytes", ())):
        columns.update(
            life_bytes=_int64(lifetimes["bytes"]),
            life_start=_int64(lifetimes["start"]),
            life_end=_int64(lifetimes["end"]),
            life_storage=_int8(lifetimes["storage"]),
        )
    return columns


def _int64(values: Any) -> np.ndarray:
    return np.ascontiguousarray(values, np.int64)


def _int8(values: Any) -> np.ndarray:
    return np.ascontiguousarray(values, np.int8)


__all__ = [
    "INTEGER_OPS_PER_CLOCK",
    "CLEAN_FILL_WEIGHT",
    "INFLIGHT_BYTES",
    "PAGE_BYTES",
    "CostModel",
    "family",
]
