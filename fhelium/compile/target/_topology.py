"""Assemble platform nodes and routes from native machine observations."""

from __future__ import annotations

from collections.abc import Sequence

from collections import defaultdict
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from . import Target
    from ._platform import Platform


_ANCESTORS = {
    "INTERNAL": 0,
    "PIX": 10,
    "PXB": 20,
    "PHB": 30,
    "NODE": 40,
    "SYS": 50,
    "unknown": 50,
}


def local_topology(
    platform: Platform, targets: list[Target], machine: dict[str, Any]
) -> None:
    from ._platform import _leaves

    devices, host = machine["physical_devices"], machine["host"]
    peers = {(p["source"], p["target"]): p for p in machine["physical_peers"]}
    gpu_nodes = {
        device["physical_index"]: f"gpu{device['physical_index']}"
        for device in devices
    }
    numa_nodes = host["numa_nodes"]
    for numa in numa_nodes:
        index = numa["id"]
        cpu, memory, fabric_node = f"cpu{index}", f"host{index}", f"numa{index}"
        platform.nodes[cpu] = {
            "kind": "compute",
            "identity": {
                "architecture": host["architecture"],
                "name": host["model"],
                "numa_node": index,
                "cpu_ids": numa["cpu_ids"],
            },
            "compute": {
                "class": "cpu",
                "memory": memory,
                "capabilities": {"modmul": {"int32": None, "int64": None}},
                "cpu": {
                    "physical_cores": numa["physical_cores"],
                    "threads": len(numa["cpu_ids"]),
                    "cpu_ids": numa["cpu_ids"],
                    "socket_ids": numa["socket_ids"],
                    "simd": host["simd"],
                    "caches": numa["caches"],
                },
            },
        }
        platform.nodes[memory] = {
            "kind": "memory",
            "memory_kind": "host",
            "numa_node": index,
            "identity": platform.nodes[cpu]["identity"].copy(),
            "capacity_bytes": numa["memory_bytes"],
            "read_bandwidth": None,
            "write_bandwidth": None,
            "copy_bandwidth": None,
            "reuse_capacity_bytes": None,
            "latency_seconds": None,
        }
        platform.nodes[fabric_node] = {
            "kind": "fabric",
            "fabric": "host-interconnect",
            "numa_node": index,
        }
        for name in (cpu, memory, fabric_node):
            platform.sources.update(
                (path, "device")
                for path in _leaves(platform.nodes[name], f"nodes.{name}")
            )

    def fabric(name: str, kind: str) -> None:
        platform.nodes.setdefault(name, {"kind": "fabric", "fabric": kind})

    def segment(
        source: str,
        target: str,
        bandwidth: float | None,
        kind: str = "pcie",
        *,
        ports: list[dict[str, Any]] | None = None,
    ) -> str:
        port = (
            source.removesuffix(".dram")
            + (".nvlink" if kind == "nvlink" else ".pcie")
            if source.endswith(".dram")
            else source
        )
        name = f"{port}--{target}"
        if name not in platform.links:
            platform.links[name] = {
                "source": source,
                "target": target,
                "kind": kind,
                "capacity": {
                    "forward": bandwidth,
                    "reverse": bandwidth,
                    "total": 2 * bandwidth if bandwidth is not None else None,
                },
                "latency_seconds": 0.0,
            }
            if ports is not None:
                platform.links[name]["ports"] = ports
            platform.sources.update(
                (path, "nominal")
                for path in _leaves(platform.links[name], f"links.{name}")
            )
        return name

    def group(index: int, limit: str) -> int:
        return min(
            [index]
            + [
                other["physical_index"]
                for other in devices
                if other["physical_index"] != index
                and _ANCESTORS[
                    peers[index, other["physical_index"]]["topology"]
                ]
                <= _ANCESTORS[limit]
            ]
        )

    for numa in numa_nodes:
        io = f"io{numa['id']}"
        fabric(io, "host-io")
        platform.nodes[io]["numa_node"] = numa["id"]
        segment(io, f"numa{numa['id']}", None, "host-interconnect")

    for device in devices:
        index = device["physical_index"]
        node = gpu_nodes[index]
        numa = device["numa_node"]
        if numa not in {entry["id"] for entry in numa_nodes}:
            numa = numa_nodes[0]["id"]
        platform.nodes[node].update(
            pci_bus_id=device["pci_bus_id"], numa_node=numa, host=f"host{numa}"
        )
        parents = device["pci_ancestors"]
        if parents:
            names = [
                f"rc{p[3:]}" if p.startswith("pci") else f"pci:{p}"
                for p in parents
            ]
        else:
            names = [f"rc{group(index, 'PHB')}"]
            if any(
                peer["topology"] in ("PIX", "PXB")
                for (source, _), peer in peers.items()
                if source == index
            ):
                names.append(f"switch{group(index, 'PXB')}")
        for name in names:
            fabric(name, "pcie")
        chain = [f"{node}.dram", *reversed(names), f"io{numa}"]
        for source, destination in zip(chain, chain[1:]):
            attachment = source.startswith("rc") or (
                destination.startswith("rc") and source.startswith("pci:")
            )
            segment(
                source,
                destination,
                None if attachment else device["pcie_bandwidth"],
                "attachment" if attachment else "pcie",
            )
    for numa in numa_nodes:
        segment(f"numa{numa['id']}", f"host{numa['id']}", None, "host-memory")
        segment(f"cpu{numa['id']}", f"numa{numa['id']}", None, "cpu-memory")
    for i, first in enumerate(numa_nodes):
        for second in numa_nodes[i + 1 :]:
            segment(
                f"numa{first['id']}",
                f"numa{second['id']}",
                None,
                "socket-interconnect",
            )

    for nic in host["network_devices"]:
        node = f"nic:{nic['name']}"
        platform.nodes[node] = {"kind": "fabric", "fabric": "network", **nic}
        parents = nic["pci_ancestors"]
        chain = [
            node,
            *reversed(
                [
                    f"rc{p[3:]}" if p.startswith("pci") else f"pci:{p}"
                    for p in parents
                ]
            ),
            f"numa{nic['numa_node'] if nic['numa_node'] is not None and nic['numa_node'] >= 0 else numa_nodes[0]['id']}",
        ]
        for parent in chain[1:-1]:
            fabric(parent, "pcie")
        for source, target in zip(chain, chain[1:]):
            segment(source, target, None)

    pci_nodes = {
        device[
            "pci_bus_id"
        ].lower(): f"{gpu_nodes[device['physical_index']]}.dram"
        for device in devices
    }
    nvlink_paths: dict[tuple[str, str], list[str]] = {}
    switch_paths: dict[str, dict[str, str]] = defaultdict(dict)
    for device in devices:
        source = f"{gpu_nodes[device['physical_index']]}.dram"
        bundles: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for port in device["nvlinks"]:
            if port["active"]:
                bundles[
                    port["remote_type"], port["remote_pci_bus_id"].lower()
                ].append(port)
        for (kind, bus), ports in bundles.items():
            if kind == "gpu" and bus in pci_nodes:
                target = pci_nodes[bus]
                if (target, source) in nvlink_paths:
                    nvlink_paths[source, target] = list(
                        reversed(nvlink_paths[target, source])
                    )
                else:
                    nvlink_paths[source, target] = [
                        segment(source, target, None, "nvlink", ports=ports)
                    ]
            elif kind == "switch":
                target = f"nvswitch:{bus}"
                fabric(target, "nvlink-switch")
                switch_paths[target][source] = segment(
                    source, target, None, "nvlink", ports=ports
                )
            elif kind == "cpu":
                segment(
                    source,
                    f"numa{platform.nodes[source.removesuffix('.dram')]['numa_node']}",
                    None,
                    "nvlink",
                    ports=ports,
                )
    for connections in switch_paths.values():
        for source, first in connections.items():
            for target, last in connections.items():
                if source != target:
                    nvlink_paths[source, target] = [first, last]

    def route(
        source: str,
        target: str,
        modes: dict[str, dict[str, Any]],
        path: list[str] | None = None,
        **fields: Any,
    ) -> None:
        name = f"{source}->{target}"
        platform.routes[name] = {
            "path": platform._path(source, target) if path is None else path,
            "fixed_seconds": 0.0,
            "modes": modes,
            **fields,
        }
        platform.sources.update(
            (key, "nominal")
            for key in _leaves(platform.routes[name], f"routes.{name}")
        )

    for device, target in zip(devices, targets):
        gpu = f"{gpu_nodes[device['physical_index']]}.dram"
        for numa in numa_nodes:
            memory = f"host{numa['id']}"
            for source, destination, direction in (
                (memory, gpu, ("host", "device")),
                (gpu, memory, ("device", "host")),
            ):
                link = target.link(*direction)
                route(
                    source,
                    destination,
                    {mode: dict(value) for mode, value in link.modes.items()},
                )
                platform.routes[f"{source}->{destination}"]["fixed_seconds"] = (
                    link.fixed_seconds
                )
    for (i, j), peer in peers.items():
        source, target = f"{gpu_nodes[i]}.dram", f"{gpu_nodes[j]}.dram"
        mode = "p2p" if peer["access"] else "host-staged"
        staging = platform.host(gpu_nodes[min(i, j)])
        path = (
            nvlink_paths[source, target]
            if (source, target) in nvlink_paths
            else platform._path(source, target)
            if peer["access"]
            else platform._path(source, staging)
            + platform._path(staging, target)
        )
        fields = {"staging_memory": staging} if mode == "host-staged" else {}
        route(
            source,
            target,
            {mode: {"rate": None}},
            path,
            topology=peer["topology"],
            **fields,
        )
        platform.sources[f"routes.{source}->{target}.topology"] = "device"
    for source in numa_nodes:
        for target in numa_nodes:
            route(
                f"cpu{source['id']}",
                f"host{target['id']}",
                {mode: {"rate": None} for mode in ("read", "write", "copy")},
            )

    apply_pci_redirects(platform, machine)
    add_transfer_stages(platform, list(gpu_nodes.values()))


def add_transfer_stages(
    platform: Platform, selected: Sequence[str] | None = None
) -> None:
    """Add GPU copy-engine and incoming P2P resources to transfer routes."""
    nodes = (
        list(selected)
        if selected is not None
        else [
            name
            for name in platform.nodes
            if platform.instance(name).get("compute", {}).get("class") == "gpu"
        ]
    )
    memories = {f"{node}.dram": node for node in nodes}
    for node in nodes:
        for suffix, kind, direction in (
            ("ce-out", "copy-engine", "out"),
            ("ce-in", "copy-engine", "in"),
            ("p2p-write", "p2p-write", "in"),
        ):
            name = f"{node}.{suffix}"
            if name not in platform.links:
                platform.links[name] = {
                    "source": f"{node}.dram",
                    "target": f"{node}.dram",
                    "kind": kind,
                    "owner": node,
                    "direction": direction,
                    "capacity": dict.fromkeys(("forward", "reverse", "total")),
                    "latency_seconds": 0.0,
                }
                if kind == "copy-engine":
                    platform.links[name]["serial"] = None
    for name, route in platform.routes.items():
        source, target = name.split("->")
        path = [
            segment
            for segment in route["path"]
            if platform.links[segment]["kind"]
            not in ("copy-engine", "p2p-write")
        ]
        if source in memories:
            path.insert(0, f"{memories[source]}.ce-out")
        if target in memories:
            suffix = (
                "p2p-write"
                if source in memories and "p2p" in route["modes"]
                else "ce-in"
            )
            path.append(f"{memories[target]}.{suffix}")
        route["path"] = path


def populate_topologies(platform: Platform, machine: dict[str, Any]) -> None:
    """Attach native peer path categories to an existing physical platform."""
    nodes = {
        device["physical_index"]: platform.node_for_pci(device["pci_bus_id"])
        for device in machine["physical_devices"]
    }
    for peer in machine["physical_peers"]:
        name = f"{nodes[peer['source']]}.dram->{nodes[peer['target']]}.dram"
        platform.routes[name]["topology"] = peer["topology"]
        platform.sources[f"routes.{name}.topology"] = "device"


def apply_pci_redirects(platform: Platform, machine: dict[str, Any]) -> None:
    """Route isolated switch peers through their PCI root complex."""
    devices = {}
    for device in machine["physical_devices"]:
        node = platform.node_for_pci(device["pci_bus_id"])
        devices[f"{node}.dram"] = device
        platform.nodes[node]["iommu_group"] = device.get("iommu_group")
        if device.get("iommu_group") is not None:
            platform.sources[f"nodes.{node}.iommu_group"] = "device"
        for bridge, control in device.get("pci_acs", {}).items():
            platform.nodes[f"pci:{bridge}"]["acs_control"] = control
            if control is not None:
                platform.sources[f"nodes.pci:{bridge}.acs_control"] = "device"
    for name, route in platform.routes.items():
        if (
            route.get("topology") not in ("PIX", "PXB")
            or "p2p" not in route["modes"]
        ):
            continue
        source, target = name.split("->")
        a, b = devices[source], devices[target]
        common = 0
        for left, right in zip(a["pci_ancestors"], b["pci_ancestors"]):
            if left != right:
                break
            common += 1
        controls = [
            device.get("pci_acs", {}).get(bridge)
            for device in (a, b)
            for bridge in device["pci_ancestors"][common:]
            if not bridge.startswith("pci")
        ]
        known_redirect = any(
            control is not None and control & 0x0C for control in controls
        )
        if known_redirect or (
            controls and all(control is not None for control in controls)
        ):
            enabled, basis = known_redirect, "acs_control"
        else:
            enabled = (
                a.get("iommu_group") is not None
                and b.get("iommu_group") is not None
                and a["iommu_group"] != b["iommu_group"]
            )
            basis = "iommu_groups"
        route["path"] = platform._path(source, target)
        route.pop("redirect_basis", None)
        platform.sources.pop(f"routes.{name}.redirect_basis", None)
        if enabled:
            root = "rc" + a["pci_ancestors"][0][3:]
            route["path"] = platform._path(source, root) + platform._path(
                root, target
            )
            route["redirect_basis"] = basis
            platform.sources[f"routes.{name}.redirect_basis"] = "device"
        platform.sources[f"routes.{name}.path"] = "device"
