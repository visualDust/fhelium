"""NCCL communicator observations indexed by physical PCI addresses."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any


def pci_bus_id(value: str) -> str:
    """Format a PCI address with lowercase hexadecimal fields."""
    domain, bus, function = value.split(":")
    slot, index = function.split(".")
    return f"{int(domain, 16):04x}:{int(bus, 16):02x}:{int(slot, 16):02x}.{int(index, 16):x}"


def transport_edges(
    logs: Sequence[str], devices: Sequence[str]
) -> list[dict[str, str]]:
    """Parse directed transport choices using communicator rank order."""
    edges = {}
    for text in logs:
        for match in re.finditer(
            r"(\d+)\[[^\]]+\]\s*->\s*(\d+)\[[^\]]+\]\s+via\s+(P2P|SHM)(?:/|\s|$)",
            text,
        ):
            source, target = devices[int(match[1])], devices[int(match[2])]
            transport = match[3].lower()
            edges[source, target, transport] = {
                "source": source,
                "target": target,
                "transport": transport,
            }
    return list(edges.values())


def collective_observation(
    platform: Any, memories: Sequence[str], logs: Sequence[str]
) -> dict[str, Any]:
    """Collect physical membership, channel rings and directed transports."""
    devices = [
        pci_bus_id(platform.nodes[memory.removesuffix(".dram")]["pci_bus_id"])
        for memory in memories
    ]
    channels = {}
    for text in logs:
        for match in re.finditer(
            r"Channel\s+(\d+)/(\d+)\s*:\s*((?:\d+\s+)*\d+)\s*$",
            text,
            re.MULTILINE,
        ):
            channels[int(match[1])] = [
                devices[int(rank)] for rank in match[3].split()
            ]
    rings = [channels[channel] for channel in sorted(channels)]
    if rings and all(ring == rings[0] for ring in rings):
        rings = rings[:1]
    return {
        "pci_bus_ids": sorted(devices),
        "rings": rings,
        "edges": transport_edges(logs, devices),
    }


def transport_table(
    platform: Any, observations: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    """Aggregate normal communicator observations and topology majorities."""
    pairs = []
    choices: dict[str, Counter[str]] = defaultdict(Counter)
    edges = {
        (edge["source"], edge["target"], edge["transport"])
        for group in observations
        for edge in group["edges"]
    }
    for source, target, transport in sorted(edges):
        a, b = platform.node_for_pci(source), platform.node_for_pci(target)
        topology = platform.route(f"{a}.dram", f"{b}.dram")["topology"]
        choices[topology][transport] += 1
    topologies = {}
    for topology, counts in choices.items():
        ranked = counts.most_common()
        if len(ranked) == 1 or ranked[0][1] > ranked[1][1]:
            topologies[topology] = ranked[0][0]
    for group in observations:
        transports = {edge["transport"] for edge in group["edges"]}
        if len(group["pci_bus_ids"]) == 2 and len(transports) == 1:
            pairs.append(
                {
                    "pci_bus_ids": group["pci_bus_ids"],
                    "transport": next(iter(transports)),
                }
            )
    return {
        "groups": list(observations),
        "pairs": pairs,
        "topologies": topologies,
        "rate_limits": {},
    }
