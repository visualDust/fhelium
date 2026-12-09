"""Communicator observations and physical routes for collective peer transfers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ._collective_observations import pci_bus_id

RateKey = tuple[str, str, str]


def _pci(platform: Any, memory: str) -> str | None:
    address = platform.nodes[memory.removesuffix(".dram")].get("pci_bus_id")
    return pci_bus_id(address) if address is not None else None


def collective_group(
    platform: Any, memories: Sequence[str], transports: Mapping[str, Any]
) -> dict[str, Any] | None:
    """The observed communicator with these physical devices, when calibrated."""
    devices = [_pci(platform, memory) for memory in memories]
    if any(device is None for device in devices):
        return None
    members = set(devices)
    return next(
        (
            group
            for group in transports.get("groups", [])
            if set(group["pci_bus_ids"]) == members
        ),
        None,
    )


def collective_ring(
    platform: Any, memories: Sequence[str], group: Mapping[str, Any] | None
) -> list[str]:
    """The common channel ring, or communicator rank order when unobserved."""
    if group is None or not group["rings"]:
        return list(memories)
    (ring,) = group["rings"]
    by_pci = {_pci(platform, memory): memory for memory in memories}
    return [by_pci[device] for device in ring]


def collective_transport(
    platform: Any,
    source: str,
    target: str,
    transports: Mapping[str, Any],
    group: Mapping[str, Any] | None = None,
) -> tuple[str, bool]:
    """Transport and whether it is inferred for this communicator.

    A calibrated communicator's directed edge takes precedence. Unobserved edges use an unordered W2 device-pair observation, then the majority transport of their topology class, then P2P. These fallbacks are marked inferred even when the W2 pair itself was measured.
    """
    a, b = _pci(platform, source), _pci(platform, target)
    if group is not None:
        for edge in group["edges"]:
            if (edge["source"], edge["target"]) == (a, b):
                return edge["transport"], False
    if a is not None and b is not None:
        for pair in transports.get("pairs", []):
            if set(pair["pci_bus_ids"]) == {a, b}:
                return pair["transport"], True
    topology = platform.route(source, target).get("topology")
    return transports.get("topologies", {}).get(topology, "p2p"), True


def collective_route(
    platform: Any,
    source: str,
    target: str,
    transports: Mapping[str, Any],
    group: Mapping[str, Any] | None = None,
) -> tuple[tuple[RateKey, ...], float, float | None]:
    """Payload routes, startup seconds and transport rate limit of one peer transfer.

    Shared-memory transport stages through the receiving GPU's local host memory. Its pinned D2H and H2D legs carry the same bytes concurrently as a pipeline; their shared allocation limits its payload rate. Startup is the sum of their fixed intervals. Other transports use the peer route.
    """
    transport, _ = collective_transport(
        platform, source, target, transports, group
    )
    if transport == "shm":
        host = platform.host(target.removesuffix(".dram"))
        legs = ((source, host, "pinned"), (host, target, "pinned"))
    else:
        route = platform.route(source, target)
        legs = ((source, target, next(iter(route["modes"]))),)
    fixed = sum(platform.route(a, b)["fixed_seconds"] for a, b, _ in legs)
    return legs, fixed, transports.get("rate_limits", {}).get(transport)
