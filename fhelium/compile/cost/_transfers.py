"""Shared max-min allocation of directed routes over physical link capacities."""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Mapping
from math import inf
from typing import Any, TypeVar

Flow = TypeVar("Flow", bound=Hashable)


class TransferRates:
    """Allocate bytes/s to active transfers by progressive filling.

    A transfer is ``(source_node, target_node, mode)``. Each route's mode rate is
    its own upper bound. Every traversed link contributes its directional and
    total capacities; total applies only while both directions carry active transfers, and ``None`` adds no constraint. Repeated traversal consumes
    the corresponding capacity once per traversal. Calls are stateless: the
    scheduler supplies its current payload transfers after each start or finish.
    Construct a new allocator after changing platform capacities for a what-if.
    """

    def __init__(self, platform: Any) -> None:
        self.ce_stages = {
            name
            for name, link in platform.links.items()
            if link.get("kind") == "copy-engine"
        }
        self.serial_stages = {
            name
            for name in self.ce_stages
            if platform.links[name].get("serial") is True
        }
        self.route_stages: dict[tuple[str, str, str], set[str]] = {}
        self.capacities: dict[tuple[str, str], float] = {}
        self.directions: dict[tuple[str, str, str], dict[str, set[str]]] = {}
        self.routes: dict[
            tuple[str, str, str], tuple[float, dict[tuple[str, str], int]]
        ] = {}
        for name, link in platform.links.items():
            for direction, capacity in link["capacity"].items():
                if capacity is not None:
                    self.capacities[name, direction] = capacity
        for name, route in platform.routes.items():
            source, target = name.split("->")
            here = source
            use: Counter[tuple[str, str]] = Counter()
            directions: dict[str, set[str]] = {}
            for segment in route["path"]:
                link = platform.links[segment]
                forward = here == link["source"]
                here = link["target"] if forward else link["source"]
                directions.setdefault(segment, set()).add(
                    "forward" if forward else "reverse"
                )
                for direction in ("forward" if forward else "reverse", "total"):
                    resource = segment, direction
                    if resource in self.capacities:
                        use[resource] += 1
            for mode, fields in route["modes"].items():
                self.route_stages[source, target, mode] = (
                    set(route["path"]) & self.serial_stages
                )
                self.directions[source, target, mode] = directions
                self.routes[source, target, mode] = (
                    fields["rate"] if fields["rate"] is not None else inf,
                    dict(use),
                )

    def rate(
        self, source: str, target: str, mode: str, *, ce: bool = True
    ) -> float:
        """The isolated route rate under both endpoint and segment limits."""
        limit, use = self.routes[source, target, mode]
        return min(
            [
                limit,
                *(
                    self.capacities[key] / count
                    for key, count in use.items()
                    if key[1] != "total"
                    and (ce or key[0] not in self.ce_stages)
                ),
            ]
        )

    def rates(
        self,
        active: Mapping[Flow, tuple[str, str, str]],
        *,
        ce_flows: set[Flow] | None = None,
    ) -> dict[Flow, float]:
        """Allocate active flows; CE serial stages admit one flow in issue order.

        Mapping order is payload issue order. A waiting flow receives zero rate. With ce_flows=None all flows use copy engines; otherwise only the supplied keys use CE stages. SM transfers obey physical-link and P2P-write limits.
        """
        result = dict.fromkeys(active, 0.0)
        admitted = {}
        occupied: set[str] = set()
        for key, route in active.items():
            stages = (
                self.route_stages[route]
                if ce_flows is None or key in ce_flows
                else set()
            )
            if stages & occupied:
                continue
            occupied.update(stages)
            admitted[key] = route
        active = admitted
        remaining = set(active)
        limits = {key: self.routes[route][0] for key, route in active.items()}
        resources: dict[tuple[str, str], dict[Flow, int]] = {}
        active_directions: dict[str, set[str]] = {}
        for route in active.values():
            for segment, directions in self.directions[route].items():
                active_directions.setdefault(segment, set()).update(directions)
        for key, route in active.items():
            for resource, count in self.routes[route][1].items():
                if (
                    ce_flows is not None
                    and key not in ce_flows
                    and resource[0] in self.ce_stages
                ):
                    continue
                if resource[1] == "total" and (
                    len(active_directions[resource[0]]) < 2
                ):
                    continue
                resources.setdefault(resource, {})[key] = count
        while remaining:
            candidates = [
                (limits[key] - result[key], {key}) for key in remaining
            ]
            for resource, users in resources.items():
                growing = remaining.intersection(users)
                if growing:
                    available = self.capacities[resource] - sum(
                        result[key] * count for key, count in users.items()
                    )
                    candidates.append(
                        (
                            max(0.0, available)
                            / sum(users[key] for key in growing),
                            growing,
                        )
                    )
            delta = min(value for value, _ in candidates)
            for key in remaining:
                result[key] += delta
            # Freeze flows which reach a route or shared-resource limit. The
            # remaining flows continue filling the capacity still available.
            for value, users in candidates:
                if value <= delta:
                    remaining.difference_update(users)
        return result


def transfer_seconds(
    platform: Any,
    source: str,
    target: str,
    mode: str,
    size: float,
    *,
    rates: TransferRates | None = None,
) -> float:
    """Time an isolated transfer, including its route's fixed interval."""
    allocator = rates if rates is not None else TransferRates(platform)
    return platform.route(source, target)[
        "fixed_seconds"
    ] + size / allocator.rate(source, target, mode)
