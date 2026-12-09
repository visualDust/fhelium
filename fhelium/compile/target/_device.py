"""Target fields and default estimates assembled from native machine properties."""

from __future__ import annotations

import functools
from typing import Any

from fhelium.native.runtime import query_machine, sm_clock_hz


@functools.cache
def query(index: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return native device properties and model defaults by Target field path.

    Default memory throughput follows memory clock × bus width × 2; L2 throughput is four times DRAM and reuse capacity is half its size. Load estimates are 300 SM cycles for L2 and 600 ns for DRAM. Modular multiplication assumes 16 int32 or 4 int64 products per SM cycle. Host routes start from PCIe 4.0 ×16 estimates until calibrated.
    """
    machine = query_machine()
    device = machine["devices"][index]
    return properties(device, machine["host"])


def properties(
    device: dict[str, Any], machine_host: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build field defaults from CUDA or partial NVML observations; unknown capacities remain None."""
    numa = device["numa_node"]
    host = next(
        (node for node in machine_host["numa_nodes"] if node["id"] == numa),
        machine_host["numa_nodes"][0],
    )
    maximum = device.get("max_clock_hz") or device.get("clock_hz")
    multiprocessors = device.get("multiprocessors")
    cycles = (
        multiprocessors * maximum
        if multiprocessors is not None and maximum is not None
        else None
    )
    warp = device.get("warp_size")
    threads = device.get("max_threads_per_multiprocessor")
    queried: dict[str, Any] = {
        **{
            f"identity.{key}": device[key]
            for key in (
                "backend",
                "architecture",
                "name",
                "power_limit_watts",
            )
        },
        "devices.gpu.multiprocessors": device.get("multiprocessors"),
        "devices.gpu.max_clock_hz": maximum,
        "devices.gpu.warp_size": device.get("warp_size"),
        "devices.gpu.max_warps_per_multiprocessor": threads // warp
        if threads is not None and warp is not None
        else None,
        "devices.gpu.max_blocks_per_multiprocessor": device.get(
            "max_blocks_per_multiprocessor"
        ),
        "devices.gpu.max_registers_per_thread": device.get(
            "max_registers_per_thread"
        ),
        "devices.gpu.registers_per_multiprocessor": device.get(
            "registers_per_multiprocessor"
        ),
        "devices.gpu.shared_memory_per_multiprocessor": device.get(
            "shared_memory_per_multiprocessor"
        ),
        "devices.gpu.max_shared_memory_per_block": device.get(
            "max_shared_memory_per_block"
        ),
        "memories.l2.capacity_bytes": device.get("l2_cache_bytes"),
        # Whole GiB: the memory the driver reserves varies by a few MiB
        # between boots and devices of one model.
        "memories.device.capacity_bytes": device["memory_bytes"] >> 30 << 30
        if device.get("memory_bytes") is not None
        else None,
        "memories.host.capacity_bytes": host["memory_bytes"],
    }
    memory_clock, bus_width = (
        device.get("memory_clock_hz"),
        device.get("memory_bus_width_bits"),
    )
    bandwidth = (
        2.0 * memory_clock * bus_width / 8
        if memory_clock is not None and bus_width is not None
        else None
    )
    defaults: dict[str, Any] = {
        **queried,
        "devices.gpu.clock_hz": maximum,
        "devices.gpu.sustained_clock_hz": maximum,
        "devices.gpu.modmul_throughput.int32": 16.0 * cycles
        if cycles is not None
        else None,
        "devices.gpu.modmul_throughput.int64": 4.0 * cycles
        if cycles is not None
        else None,
        "devices.gpu.launch_seconds": 2e-6,
        "devices.gpu.graph_node_seconds": 1e-6,
        "devices.gpu.block_seconds": 256 / cycles
        if cycles is not None
        else None,
        "devices.gpu.memory": "device",
        "devices.gpu.caches": ["l2"],
        "memories.l2.kind": "cache",
        "memories.l2.read_bandwidth": 4 * bandwidth
        if bandwidth is not None
        else None,
        "memories.l2.write_bandwidth": 4 * bandwidth
        if bandwidth is not None
        else None,
        "memories.l2.copy_bandwidth": 4 * bandwidth
        if bandwidth is not None
        else None,
        "memories.l2.reuse_capacity_bytes": device["l2_cache_bytes"] // 2
        if device.get("l2_cache_bytes") is not None
        else None,
        "memories.l2.latency_seconds": 300 / maximum
        if maximum is not None
        else None,
        "memories.device.kind": "device",
        "memories.device.read_bandwidth": bandwidth,
        "memories.device.write_bandwidth": bandwidth,
        "memories.device.copy_bandwidth": bandwidth,
        "memories.device.reuse_capacity_bytes": None,
        "memories.device.latency_seconds": 6e-7,
        "memories.host.kind": "host",
        "memories.host.read_bandwidth": None,
        "memories.host.write_bandwidth": None,
        "memories.host.copy_bandwidth": None,
        "memories.host.reuse_capacity_bytes": None,
        "memories.host.latency_seconds": None,
    }
    for source, target in (("device", "host"), ("host", "device")):
        prefix = f"links.{source}->{target}"
        queried[f"{prefix}.copy_engines"] = device.get("copy_engines")
        defaults.update(
            {
                f"{prefix}.source": source,
                f"{prefix}.target": target,
                f"{prefix}.modes.pinned.rate": 25e9,
                f"{prefix}.modes.pageable.rate": 12.5e9,
                f"{prefix}.copy_engines": device.get("copy_engines"),
                f"{prefix}.fixed_seconds": 1e-5,
            }
        )
    return {
        key: value
        for key, value in queried.items()
        if value is not None or key.startswith("identity.")
    }, defaults


__all__ = ["query", "sm_clock_hz"]
