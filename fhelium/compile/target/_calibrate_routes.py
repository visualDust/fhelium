"""Fit endpoint routes, identify shared capacities and validate held-out flows."""

from __future__ import annotations

import copy
import itertools
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from fhelium.native.runtime import measure_transfers
from ._platform import Platform, _leaves


def request(
    platform: Platform, route_name: str, mode: str, indices: dict[str, int]
) -> dict[str, Any]:
    source, target = route_name.split("->")
    host = (
        source
        if source.startswith("host")
        else target
        if target.startswith("host")
        else platform.routes[route_name].get("staging_memory")
    )
    return {
        "source": -1
        if source.startswith("host")
        else indices[source.removesuffix(".dram")],
        "target": -1
        if target.startswith("host")
        else indices[target.removesuffix(".dram")],
        "numa_node": platform.nodes[host]["numa_node"] if host else None,
        "mode": mode,
    }


def route_signature(platform: Platform, name: str) -> tuple[Any, ...]:
    source, target = name.split("->")
    route = platform.routes[name]
    # Components name the GPU model/power class. Path kinds and length distinguish
    # switched, root-complex and cross-socket paths without machine-specific IDs.
    endpoints = tuple(
        platform.nodes[endpoint.removesuffix(".dram")].get("component")
        if endpoint.endswith(".dram")
        else platform.nodes[endpoint]["memory_kind"]
        for endpoint in (source, target)
    )
    return (
        *endpoints,
        tuple(platform.links[segment]["kind"] for segment in route["path"]),
        tuple(route["modes"]),
    )


def gpu_routes(platform: Platform, selected: Sequence[str]) -> list[str]:
    allowed = set(selected)
    return [
        name
        for name in platform.routes
        if not name.startswith("cpu")
        and all(
            not endpoint.endswith(".dram")
            or endpoint.removesuffix(".dram") in allowed
            for endpoint in name.split("->")
        )
    ]


def calibrate_routes(
    platform: Platform,
    selected: Sequence[str],
    indices: dict[str, int],
    report: dict[str, Any],
    *,
    rounds: int = 2,
    all_routes: bool = False,
    sizes: Sequence[int] = (4096, 16 << 20, 256 << 20),
    log: Callable[[str], None] = lambda _: None,
) -> None:
    """Fit a representative per path class, or all selected routes, from size scans."""
    eligible = set(gpu_routes(platform, selected))
    classes: dict[tuple[Any, ...], list[str]] = defaultdict(list)
    for name in platform.routes:
        if not name.startswith("cpu"):
            classes[route_signature(platform, name)].append(name)
    reports = report.setdefault("routes", {})
    for names in classes.values():
        candidates = [name for name in names if name in eligible]
        if not candidates:
            continue
        representatives = candidates if all_routes else candidates[:1]
        for name in representatives:
            log(name)
            measurements = []
            best: dict[str, float] = {}
            fixed = float("inf")
            for mode in platform.routes[name]["modes"]:
                fits = []
                for iteration in range(rounds):
                    points = []
                    for size in sizes:
                        measured = measure_transfers(
                            [request(platform, name, mode, indices)], size, 5
                        )
                        measurements.append(
                            {"round": iteration, "mode": mode, **measured}
                        )
                        points.append(statistics.median(measured["seconds"][0]))
                    slope, intercept = np.polyfit(sizes, points, 1)
                    fits.append(
                        {
                            "rate": float(1 / slope),
                            "fixed_seconds": max(0.0, float(intercept)),
                        }
                    )
                best[mode] = max(fit["rate"] for fit in fits)
                fixed = min(fixed, *(fit["fixed_seconds"] for fit in fits))
                reports.setdefault(name, {})[mode] = {
                    "fits": fits,
                    "rate_spread_percent": (
                        max(fit["rate"] for fit in fits)
                        / min(fit["rate"] for fit in fits)
                        - 1
                    )
                    * 100,
                }
            values = {
                "modes": {mode: {"rate": rate} for mode, rate in best.items()},
                "fixed_seconds": fixed,
            }
            reports[name]["samples"] = measurements
            targets = [name] if all_routes else names
            for target in targets:
                platform.routes[target].update(copy.deepcopy(values))
                origin = "calibrated" if target == name else "class"
                platform.sources.update(
                    (path, origin)
                    for path in _leaves(values, f"routes.{target}")
                )


def segment_classes(platform: Platform) -> list[list[str]]:
    """Group segments with equal directional traffic, allowing orientation reversal."""
    incidence: dict[str, list[tuple[str, int, int]]] = defaultdict(list)
    for name in sorted(platform.routes):
        for segment, counts in directions(platform, name).items():
            if platform.links[segment].get("kind") == "attachment":
                continue
            incidence[segment].append(
                (name, counts["forward"], counts["reverse"])
            )
    classes: dict[tuple[tuple[str, int, int], ...], list[str]] = defaultdict(
        list
    )
    for segment, users in incidence.items():
        signature = tuple(users)
        reverse = tuple(
            (name, backward, forward) for name, forward, backward in users
        )
        classes[min(signature, reverse)].append(segment)
    return [sorted(group) for group in classes.values()]


def directions(platform: Platform, name: str) -> dict[str, Counter[str]]:
    here = name.split("->")[0]
    result: dict[str, Counter[str]] = defaultdict(Counter)
    for segment in platform.routes[name]["path"]:
        link = platform.links[segment]
        forward = here == link["source"]
        result[segment]["forward" if forward else "reverse"] += 1
        here = link["target"] if forward else link["source"]
    return result


def execution_pattern(
    measured: dict[str, Any], isolated: list[dict[str, Any]]
) -> dict[str, Any]:
    """Distinguish whole-sequence serialization from concurrent completion."""
    actual = [statistics.median(samples) for samples in measured["seconds"]]
    solo = [statistics.median(value["seconds"][0]) for value in isolated]
    spread = [max(samples) - min(samples) for samples in measured["seconds"]]
    noise = sum(
        max(value["seconds"][0]) - min(value["seconds"][0])
        for value in isolated
    )
    tolerance = [
        max(value + noise, 1e-6 / measured["copies_per_sample"])
        for value in spread
    ]
    expected = [0.0] * len(solo)
    elapsed = 0.0
    for index in sorted(range(len(solo)), key=actual.__getitem__):
        elapsed += solo[index]
        expected[index] = elapsed
    residuals = [
        [value - baseline for value, baseline in zip(actual, expected)]
    ]
    if any(
        all(abs(value) <= tolerance[i] for i, value in enumerate(residual))
        for residual in residuals
    ):
        status = "serialized"
    elif max(actual) < sum(solo) - max(tolerance) or all(
        value > baseline + uncertainty
        for value, baseline, uncertainty in zip(actual, solo, tolerance)
    ):
        status = "overlapping"
    else:
        status = "unidentified"
    return {
        "status": status,
        "serial_residual_seconds": residuals,
        "tolerance_seconds": tolerance,
        "isolated_seconds": solo,
        "completion_seconds": actual,
    }


def calibrate_shared(
    platform: Platform,
    selected: Sequence[str],
    indices: dict[str, int],
    report: dict[str, Any],
    *,
    rounds: int = 2,
    size: int = 256 << 20,
    log: Callable[[str], None] = lambda _: None,
) -> set[tuple[str, ...]]:
    """Measure shared transfers and identify uniquely constrained capacities."""
    routes = gpu_routes(platform, selected)
    paths = {name: set(platform.routes[name]["path"]) for name in routes}
    oriented = {name: directions(platform, name) for name in routes}
    physical_paths = {
        name: {
            segment
            for segment in path
            if platform.links[segment]["kind"]
            not in ("copy-engine", "p2p-write", "attachment")
        }
        for name, path in paths.items()
    }
    remote = {
        name: any(
            platform.links[segment]["kind"] == "socket-interconnect"
            for segment in paths[name]
        )
        for name in routes
    }
    all_groups = sorted(
        segment_classes(platform), key=lambda group: (len(group), group)
    )
    groups = [
        members
        for members in all_groups
        if sum(members[0] in paths[name] for name in routes) >= 2
        and any(
            platform.links[member]["kind"] not in ("copy-engine", "p2p-write")
            for member in members
        )
    ]
    shared = report.setdefault("shared_segments", [])
    for members in groups:
        representative = members[0]
        users = [name for name in routes if representative in paths[name]]
        group_report: dict[str, Any] = {
            "members": members,
            "representative": representative,
            "measurements": {},
        }
        for direction in ("forward", "reverse", "total"):
            combinations = [
                pair
                for pair in itertools.combinations(users, 2)
                if (
                    len(
                        set(oriented[pair[0]][representative])
                        | set(oriented[pair[1]][representative])
                    )
                    == 2
                    if direction == "total"
                    else all(
                        direction in oriented[name][representative]
                        for name in pair
                    )
                )
            ]
            # Select one best-isolated pair per mode combination. This keeps
            # measurement work proportional to segment classes and modes.
            candidates: dict[tuple[str, ...], tuple[str, str]] = {}

            def mode(name: str) -> str:
                return (
                    "pinned"
                    if "pinned" in platform.routes[name]["modes"]
                    else next(iter(platform.routes[name]["modes"]))
                )

            def transfer_kind(name: str) -> tuple[Any, ...]:
                transport = mode(name)
                if transport == "pinned":
                    return (transport,)
                source, target, kinds, _ = route_signature(platform, name)
                return (
                    transport,
                    tuple(sorted((source, target))),
                    min(kinds, kinds[::-1]),
                )

            endpoints = {
                platform.links[member][end]
                for member in members
                for end in ("source", "target")
            }
            memories = {f"{node}.dram" for node in selected} & endpoints

            def endpoint_fan(names: Sequence[str]) -> bool:
                ends = [name.split("->") for name in names]
                return (
                    all(mode(name) == "p2p" for name in names)
                    and all(
                        platform.links[member]["kind"] == "pcie"
                        for member in members
                    )
                    and any(
                        ends[0][side] in memories
                        and all(pair[side] == ends[0][side] for pair in ends)
                        for side in (0, 1)
                    )
                )

            def capacity_fit(names: Sequence[str]) -> bool:
                return (
                    len({transfer_kind(name) for name in names}) == 1
                    and len({remote[name] for name in names}) == 1
                ) or endpoint_fan(names)

            ordered_pairs = sorted(
                combinations,
                key=lambda pair: (
                    sum(remote[name] for name in pair),
                    len(paths[pair[0]] & paths[pair[1]]),
                ),
            )
            for pair in ordered_pairs:
                candidates.setdefault(
                    (
                        *sorted(mode(name) for name in pair),
                        str(capacity_fit(pair)),
                    ),
                    pair,
                )
            measured_groups: list[tuple[str, ...]] = list(candidates.values())
            if direction == "total":
                peer_classes = {}
                for pair in ordered_pairs:
                    if (
                        mode(pair[0]) == "p2p"
                        and capacity_fit(pair)
                        and pair[0].split("->") == pair[1].split("->")[::-1]
                    ):
                        peer_classes.setdefault(transfer_kind(pair[0]), pair)
                for pair in peer_classes.values():
                    if not any(
                        set(pair) == set(existing)
                        for existing in measured_groups
                    ):
                        measured_groups.append(pair)
                # Every selected GPU access link gets its local H2D+D2H pair,
                # even when another shared segment prevents assigning a capacity.
                for node in selected:
                    memory = f"{node}.dram"
                    if memory not in endpoints:
                        continue
                    host = platform.host(node)
                    pair = (f"{host}->{memory}", f"{memory}->{host}")
                    if all(name in users for name in pair) and not any(
                        set(pair) == set(existing)
                        for existing in measured_groups
                    ):
                        measured_groups.append(pair)
            if direction != "total":
                for memory in sorted(memories):
                    peers = [
                        name
                        for name in users
                        if memory in name.split("->")
                        and mode(name) == "p2p"
                        and direction in oriented[name][representative]
                    ]
                    peer_group = list(
                        min(
                            itertools.combinations(peers, 2),
                            key=lambda pair: (
                                len(
                                    (
                                        physical_paths[pair[0]]
                                        & physical_paths[pair[1]]
                                    )
                                    - set(members)
                                ),
                                len(paths[pair[0]]) + len(paths[pair[1]]),
                                pair,
                            ),
                            default=tuple(peers * 2),
                        )
                    )
                    host = platform.host(memory.removesuffix(".dram"))
                    host_routes = [
                        name
                        for name in (f"{host}->{memory}", f"{memory}->{host}")
                        if name in users
                        and direction in oriented[name][representative]
                    ]
                    for names in (peer_group, peer_group + host_routes):
                        if len(names) >= 2 and not any(
                            set(names) == set(existing)
                            for existing in measured_groups
                        ):
                            measured_groups.append(tuple(names))
            observations = []
            for pair in measured_groups:
                extra = set().union(
                    *(
                        paths[a] & paths[b]
                        for a, b in itertools.combinations(pair, 2)
                    )
                ) - set(members)
                log(f"shared {representative} {direction} {' + '.join(pair)}")
                specs = [
                    request(platform, name, mode(name), indices)
                    for name in pair
                ]
                isolated = [
                    measure_transfers([spec], size, 5) for spec in specs
                ]
                measurements = [
                    measure_transfers(specs, size, 5) for _ in range(rounds)
                ]
                patterns = [
                    execution_pattern(measured, isolated)
                    for measured in measurements
                ]
                for pattern in patterns:
                    saturated = all(
                        value > baseline + tolerance
                        for value, baseline, tolerance in zip(
                            pattern["completion_seconds"],
                            pattern["isolated_seconds"],
                            pattern["tolerance_seconds"],
                        )
                    )
                    pattern["saturated"] = saturated
                observation: dict[str, Any] = {
                    "routes": pair,
                    "samples": measurements,
                    "isolated": isolated,
                    "execution": patterns,
                    "other_shared_segments": sorted(extra),
                    "capacity_fit": capacity_fit(pair),
                    "capacity_basis": "endpoint_access_multi_path"
                    if endpoint_fan(pair)
                    and len({transfer_kind(name) for name in pair}) > 1
                    else "homogeneous"
                    if capacity_fit(pair)
                    else "lower_bound_only",
                }
                observations.append(observation)
            group_report["measurements"][direction] = {
                "observations": observations
            }
        shared.append(group_report)

    return _identify_shared(platform, report)


def _identify_shared(
    platform: Platform, report: dict[str, Any]
) -> set[tuple[str, ...]]:
    """Identify shared capacities from complete recorded transfer observations."""
    shared = report["shared_segments"]
    stage_observations: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for group in shared:
        for entry in group["measurements"].values():
            for observation in entry["observations"]:
                names = observation["routes"]
                sources = {name.split("->")[0] for name in names}
                if len(sources) != 1 or not all(
                    "p2p" in platform.routes[name]["modes"] for name in names
                ):
                    continue
                owner = next(iter(sources)).removesuffix(".dram")
                stage = f"{owner}.ce-out"
                if stage not in platform.links:
                    continue
                for index, pattern in enumerate(observation["execution"]):
                    if pattern["status"] == "serialized" or (
                        pattern["status"] == "overlapping"
                        and pattern["saturated"]
                    ):
                        stage_observations[stage].append(
                            {
                                "routes": names,
                                "round": index,
                                "serial": pattern["status"] == "serialized",
                            }
                        )
    report["transfer_stages"] = {}
    for stage, observations in stage_observations.items():
        values = {entry["serial"] for entry in observations}
        serial = next(iter(values)) if len(values) == 1 else None
        platform.links[stage]["serial"] = serial
        if serial is not None:
            platform.sources[f"links.{stage}.serial"] = "calibrated"
        report["transfer_stages"][stage] = {
            "serial": serial,
            "sources": observations,
        }
    routes = list(
        dict.fromkeys(
            name
            for group in shared
            for entry in group["measurements"].values()
            for observation in entry["observations"]
            for name in observation["routes"]
        )
    )
    paths = {name: set(platform.routes[name]["path"]) for name in routes}
    oriented = {name: directions(platform, name) for name in routes}
    all_groups = segment_classes(platform)
    representatives = {
        member: members[0] for members in all_groups for member in members
    }
    fitted: set[tuple[str, ...]] = set()
    measured_resources = {
        member for group in shared for member in group["members"]
    }
    measured_resources.update(
        segment
        for path in paths.values()
        for segment in path
        if platform.links[segment].get("kind") in ("copy-engine", "p2p-write")
    )
    for member in measured_resources:
        for side in ("forward", "reverse", "total"):
            platform.links[member]["capacity"][side] = None
            platform.sources.pop(f"links.{member}.capacity.{side}", None)
    for group in shared:
        for entry in group["measurements"].values():
            entry.pop("rate", None)
            entry.pop("sources", None)
            for observation in entry["observations"]:
                observation.pop("rate", None)
                for pattern in observation["execution"]:
                    pattern.pop("candidates", None)

    def resource_bytes(
        names: Sequence[str], amounts: Sequence[int]
    ) -> dict[tuple[str, str], int]:
        counts: dict[tuple[str, str], int] = defaultdict(int)
        for name, amount in zip(names, amounts):
            for representative in {
                representatives[segment]
                for segment in paths[name]
                if segment in representatives
            }:
                for side, multiplicity in oriented[name][
                    representative
                ].items():
                    counts[representative, side] += amount * multiplicity
                    counts[representative, "total"] += amount * multiplicity
        return counts

    lower_bounds: dict[tuple[str, str], tuple[float, float]] = {}
    lower_bound_sources: dict[tuple[str, str], dict[str, Any]] = {}
    p2p_lower_bounds: dict[tuple[str, str], tuple[float, float]] = {}
    p2p_lower_bound_sources: dict[tuple[str, str], dict[str, Any]] = {}

    def span_tolerance(measured: dict[str, Any]) -> float:
        spans = measured["span_seconds"]
        return max(
            max(spans) - min(spans),
            1e-6 / measured["copies_per_sample"],
        )

    def observe(
        names: Sequence[str], measured: dict[str, Any], source: dict[str, Any]
    ) -> None:
        aggregate = statistics.median(measured["aggregate_rates"])
        tolerance = span_tolerance(measured)
        source["span_tolerance_seconds"] = tolerance
        for resource, amount in resource_bytes(
            names, measured["bytes"]
        ).items():
            evidence = (
                aggregate * amount / sum(measured["bytes"]),
                tolerance / amount,
            )
            if evidence[0] > lower_bounds.get(resource, (0.0, 0.0))[0]:
                lower_bounds[resource] = evidence
                lower_bound_sources[resource] = source
            if (
                all("p2p" in platform.routes[name]["modes"] for name in names)
                and evidence[0] > p2p_lower_bounds.get(resource, (0.0, 0.0))[0]
            ):
                p2p_lower_bounds[resource] = evidence
                p2p_lower_bound_sources[resource] = source

    # All measured traffic proves throughput along its complete path, including
    # single routes and combinations that cannot identify a capacity.
    for group in shared:
        for direction, entry in group["measurements"].items():
            for observation in entry["observations"]:
                location = {
                    "measured_segment": group["representative"],
                    "measured_direction": direction,
                }
                for name, baseline in zip(
                    observation["routes"], observation["isolated"]
                ):
                    observe(
                        [name],
                        baseline,
                        {**location, "kind": "isolated", "routes": [name]},
                    )
                for round_index, (measured, pattern) in enumerate(
                    zip(observation["samples"], observation["execution"])
                ):
                    pattern["capacity_tolerance_seconds"] = span_tolerance(
                        measured
                    )
                    observe(
                        observation["routes"],
                        measured,
                        {
                            **location,
                            "kind": "concurrent",
                            "routes": observation["routes"],
                            "round": round_index,
                        },
                    )

    identified: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for group in shared:
        for direction, entry in group["measurements"].items():
            for observation in entry["observations"]:
                names = observation["routes"]
                assigned = False
                for round_index, (measured, pattern) in enumerate(
                    zip(observation["samples"], observation["execution"])
                ):
                    if not (
                        observation["capacity_fit"]
                        and pattern["status"] == "overlapping"
                        and pattern["saturated"]
                    ):
                        continue
                    aggregate = statistics.median(measured["aggregate_rates"])
                    counts = resource_bytes(names, measured["bytes"])
                    bottlenecks = []
                    for (segment, side), amount in counts.items():
                        stage = platform.links[segment]
                        if stage.get("kind") == "copy-engine" and (
                            stage.get("serial") is True
                            or (
                                stage.get("direction") == "out"
                                and not all(
                                    "p2p" in platform.routes[name]["modes"]
                                    for name in names
                                )
                            )
                        ):
                            continue
                        # Total constrains simultaneous traffic in both directions.
                        if side == "total" and not (
                            counts.get((segment, "forward"))
                            and counts.get((segment, "reverse"))
                        ):
                            continue
                        rate = aggregate * amount / sum(measured["bytes"])
                        bound, uncertainty = lower_bounds[segment, side]
                        global_excluded = (
                            rate < bound
                            and amount / rate - amount / bound
                            > pattern["capacity_tolerance_seconds"]
                            + amount * uncertainty
                        )
                        p2p_fabric = all(
                            "p2p" in platform.routes[name]["modes"]
                            for name in names
                        ) and (
                            stage.get("kind") == "socket-interconnect"
                            or any(
                                platform.nodes.get(stage[end], {}).get("fabric")
                                == "host-io"
                                for end in ("source", "target")
                            )
                        )
                        if p2p_fabric:
                            bound, uncertainty = p2p_lower_bounds[segment, side]
                        if (
                            rate < bound
                            and amount / rate - amount / bound
                            > pattern["capacity_tolerance_seconds"]
                            + amount * uncertainty
                        ):
                            continue
                        bottlenecks.append(
                            {
                                "segment": segment,
                                "direction": side,
                                "rate": rate,
                                "capacity_eligible": not global_excluded,
                            }
                        )
                    pattern["candidates"] = bottlenecks
                    if (
                        len(bottlenecks) != 1
                        or not bottlenecks[0]["capacity_eligible"]
                    ):
                        continue
                    candidate = bottlenecks[0]
                    identified[
                        candidate["segment"], candidate["direction"]
                    ].append(
                        {
                            "routes": names,
                            "round": round_index,
                            "rate": candidate["rate"],
                            "capacity_basis": observation.get(
                                "capacity_basis", "homogeneous"
                            ),
                            "measured_segment": group["representative"],
                            "measured_direction": direction,
                        }
                    )
                    assigned = True
                    fitted.add(tuple(sorted(names)))
                observation["status"] = (
                    "identified" if assigned else "unidentified"
                )

    group_reports = {group["representative"]: group for group in shared}
    for representative in dict.fromkeys(
        resource[0] for resource in lower_bounds
    ):
        if representative not in group_reports:
            group = {
                "members": next(
                    members
                    for members in all_groups
                    if members[0] == representative
                ),
                "representative": representative,
                "measurements": {
                    side: {"observations": []}
                    for side in ("forward", "reverse", "total")
                },
            }
            group_reports[representative] = group
            shared.append(group)
    for (representative, direction), sources in identified.items():
        bound = lower_bounds[representative, direction][0]
        for source in sources:
            source["capacity_rate"] = max(source["rate"], bound)
            source["selection"] = (
                "lower_bound_within_tolerance"
                if source["rate"] < bound
                else "saturated_observation"
            )
        rate = min(source["capacity_rate"] for source in sources)
        entry = group_reports[representative]["measurements"][direction]
        entry.update(rate=rate, sources=sources)
        platform.links[representative]["capacity"][direction] = rate
        platform.sources[f"links.{representative}.capacity.{direction}"] = (
            "calibrated"
        )
    for group in shared:
        for direction, entry in group["measurements"].items():
            resource = group["representative"], direction
            entry["lower_bound"] = lower_bounds.get(resource, (None, 0.0))[0]
            entry["lower_bound_source"] = lower_bound_sources.get(resource)
            entry["p2p_lower_bound"] = p2p_lower_bounds.get(
                resource, (None, 0.0)
            )[0]
            entry["p2p_lower_bound_source"] = p2p_lower_bound_sources.get(
                resource
            )
        group["status"] = (
            "calibrated"
            if any("rate" in entry for entry in group["measurements"].values())
            else "unidentified"
        )
    from ..cost._transfers import TransferRates

    allocator = TransferRates(platform)
    for group in shared:
        for entry in group["measurements"].values():
            for observation in entry["observations"]:
                if "samples" not in observation:
                    continue
                flows = {
                    i: (
                        name.split("->")[0],
                        name.split("->")[1],
                        "pinned"
                        if "pinned" in platform.routes[name]["modes"]
                        else next(iter(platform.routes[name]["modes"])),
                    )
                    for i, name in enumerate(observation["routes"])
                }
                observation["predicted_initial_rates"] = list(
                    allocator.rates(flows).values()
                )
    return fitted


def validate_routes(
    platform: Platform,
    selected: Sequence[str],
    indices: dict[str, int],
    report: dict[str, Any],
    fitted: set[tuple[str, ...]],
    *,
    size: int = 64 << 20,
) -> None:
    """Compare independent concurrency combinations with the shared-flow model."""
    from ..cost._transfers import TransferRates

    names = gpu_routes(platform, selected)
    combinations: list[tuple[str, ...]] = []
    # Exercise mixed host/peer traffic and a four-flow combination separately
    # from the two-flow capacity fits.
    pairs = list(itertools.combinations(names, 2))
    mixed = next(
        (
            pair
            for pair in pairs
            if tuple(sorted(pair)) not in fitted
            and any("host" in name for name in pair)
            and any(
                all(endpoint.endswith(".dram") for endpoint in name.split("->"))
                for name in pair
            )
        ),
        None,
    )
    if mixed:
        combinations.append(mixed)
    if len(names) >= 4:
        combinations.append(tuple(names[:4]))
    elif len(names) >= 2:
        pair = next(
            (pair for pair in pairs if tuple(sorted(pair)) not in fitted), None
        )
        if pair:
            combinations.append(pair)
    opposite = next(
        (
            pair
            for pair in pairs
            if any("host" in name for name in pair)
            and any(
                all(endpoint.endswith(".dram") for endpoint in name.split("->"))
                for name in pair
            )
            and any(
                len(
                    set(directions(platform, pair[0])[segment])
                    | set(directions(platform, pair[1])[segment])
                )
                == 2
                for segment in set(platform.routes[pair[0]]["path"])
                & set(platform.routes[pair[1]]["path"])
            )
        ),
        None,
    )
    if opposite and opposite not in combinations:
        combinations.append(opposite)
    allocator = TransferRates(platform)
    results = report.setdefault("validation", [])
    experiments = [
        (combination, [size] * len(combination), "held-out")
        for combination in combinations
    ]
    if opposite:
        experiments.append((opposite, [size, size * 3], "asymmetric"))
    for combination, sizes, kind in experiments:
        flows = {
            i: (
                name.split("->")[0],
                name.split("->")[1],
                "pinned"
                if "pinned" in platform.routes[name]["modes"]
                else next(iter(platform.routes[name]["modes"])),
            )
            for i, name in enumerate(combination)
        }
        specs = [
            request(platform, name, flows[i][2], indices)
            for i, name in enumerate(combination)
        ]
        for spec, amount in zip(specs, sizes):
            spec["bytes"] = amount
        measured = measure_transfers(specs, size, 5)
        remaining = {i: float(amount) for i, amount in enumerate(sizes)}
        finished: dict[int, float] = {}
        now = 0.0
        while remaining:
            rates = allocator.rates({i: flows[i] for i in remaining})
            delta = min(
                remaining[i] / rates[i] for i in remaining if rates[i] > 0
            )
            now += delta
            for i in list(remaining):
                remaining[i] -= rates[i] * delta
                if remaining[i] <= size * 1e-12:
                    finished[i] = (
                        now + platform.routes[combination[i]]["fixed_seconds"]
                    )
                    del remaining[i]
        actual = [statistics.median(values) for values in measured["seconds"]]
        results.append(
            {
                "routes": combination,
                "bytes": sizes,
                "validation_kind": kind,
                "samples": measured,
                "predicted_seconds": [finished[i] for i in flows],
                "actual_seconds": actual,
                "relative_error_percent": [
                    (finished[i] / actual[i] - 1) * 100 for i in flows
                ],
            }
        )
