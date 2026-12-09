"""Multi-rank calibration of the collective implementations emitted by Runner.

Each collective kind has a route efficiency, an optional implementation rate limit and one fixed overhead per call. Rank count determines payload bytes and the group's competing routes.
"""

from __future__ import annotations

import functools
import itertools
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from typing import Any

from ._collective_observations import (
    collective_observation,
    pci_bus_id,
    transport_edges as transport_edges,
)

import numpy as np
import torch

COLLECTIVE_KINDS = ("all_gather", "broadcast", "reduce_scatter", "gather")
_SIZES = (4 << 10, 64 << 10, 1 << 20, 4 << 20, 16 << 20, 64 << 20)


def _call(
    kind: str, size: int, rank: int, world_size: int
) -> Callable[[], Any]:
    import torch.distributed as dist

    count = size // 4
    source = torch.ones(
        count * (world_size if kind == "reduce_scatter" else 1),
        dtype=torch.int32,
        device="cuda",
    )
    if kind == "broadcast":
        return functools.partial(dist.broadcast, source, src=0)
    if kind == "reduce_scatter":
        output = torch.empty(count, dtype=torch.int32, device="cuda")
        return functools.partial(dist.reduce_scatter_tensor, output, source)
    if kind == "all_gather":
        output = torch.empty(
            world_size * count, dtype=torch.int32, device="cuda"
        )
        return functools.partial(dist.all_gather_into_tensor, output, source)
    chunks = (
        [torch.empty_like(source) for _ in range(world_size)]
        if rank == 0
        else None
    )
    return functools.partial(dist.gather, source, chunks, dst=0)


def _worker(rank: int, config: dict[str, Any]) -> None:
    import torch.distributed as dist

    torch.set_num_threads(config["threads"]["intra_op"])
    torch.set_num_interop_threads(config["threads"]["inter_op"])
    torch.cuda.set_device(config["devices"][rank])
    directory = Path(config["directory"])
    world_size = len(config["devices"])
    dist.init_process_group(
        "nccl",
        init_method=(directory / "rendezvous").as_uri(),
        rank=rank,
        world_size=world_size,
        device_id=torch.device("cuda", config["devices"][rank]),
    )
    ready = time.perf_counter()
    rows = []
    try:
        for kind in COLLECTIVE_KINDS:
            for size in config["sizes"]:
                started = time.perf_counter()
                call = _call(kind, size, rank, world_size)
                for _ in range(3):
                    call()
                torch.cuda.synchronize()
                start = torch.cuda.Event(enable_timing=True)
                stop = torch.cuda.Event(enable_timing=True)
                seconds = []
                for _ in range(config["repeats"]):
                    dist.barrier()
                    torch.cuda.synchronize()
                    start.record()
                    call()
                    stop.record()
                    stop.synchronize()
                    seconds.append(start.elapsed_time(stop) * 1e-3)
                rows.append(
                    {
                        "kind": kind,
                        "block_bytes": size,
                        "bytes": size * (world_size - 1)
                        if kind in ("all_gather", "reduce_scatter")
                        else size,
                        "seconds": seconds,
                        "wall_seconds": time.perf_counter() - started,
                    }
                )
        (directory / f"rank{rank}.json").write_text(
            json.dumps({"ready": ready, "samples": rows})
        )
    finally:
        dist.destroy_process_group()


def _launch() -> None:
    from torch.multiprocessing.spawn import spawn

    config = json.loads(Path(sys.argv[1]).read_text())
    spawn(_worker, args=(config,), nprocs=len(config["devices"]))


def measure_collectives(
    devices: Sequence[int],
    *,
    sizes: Sequence[int] = _SIZES,
    repeats: int = 7,
    report: dict[str, Any] | None = None,
    environment: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Measure integer collectives with one fresh rank per selected device.

    ``sizes`` are per-rank block bytes, multiples of four: the all-gather input, reduce-scatter output, or broadcast/gather block. All-gather and reduce-scatter payload bytes equal block bytes times ranks minus one. Each sample times one call with CUDA events after a barrier; its duration is the slowest rank's interval. The launcher owns its process group, so the caller may already belong to another group. The report separates startup from rank-zero case wall times and total launcher time.
    """
    world_size = len(devices)
    with tempfile.TemporaryDirectory(
        prefix="fhelium-collectives-"
    ) as temporary:
        directory = Path(temporary)
        config = directory / "config.json"
        config.write_text(
            json.dumps(
                {
                    "devices": list(devices),
                    "threads": {
                        "intra_op": torch.get_num_threads(),
                        "inter_op": torch.get_num_interop_threads(),
                    },
                    "sizes": list(sizes),
                    "repeats": repeats,
                    "directory": temporary,
                }
            )
        )
        started = time.perf_counter()
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "from fhelium.compile.cost._collectives import _launch; _launch()",
                str(config),
            ],
            capture_output=True,
            text=True,
            env={
                **os.environ,
                **(environment or {}),
                "NCCL_DEBUG": "INFO",
                "NCCL_DEBUG_SUBSYS": "GRAPH,INIT",
                "NCCL_DEBUG_FILE": str(directory / "nccl.%h.%p.log"),
            },
        )
        elapsed = time.perf_counter() - started
        logs = [
            path.read_text() for path in sorted(directory.glob("nccl.*.log"))
        ]
        if report is not None:
            report["nccl_logs"] = logs
            env = {**os.environ, **(environment or {})}
            report["environment"] = {
                key: env.get(key)
                for key in ("NCCL_ALGO", "NCCL_PROTO", "NCCL_P2P_DISABLE")
            }
        if result.returncode:
            raise RuntimeError(
                f"Collective calibration failed:\n{result.stderr}"
            )
        ranks = [
            json.loads((directory / f"rank{rank}.json").read_text())
            for rank in range(world_size)
        ]
    if report is not None:
        report.update(
            elapsed_seconds=elapsed, startup_seconds=ranks[0]["ready"] - started
        )
    rows = []
    for measurements in zip(*(rank["samples"] for rank in ranks), strict=True):
        first = measurements[0]
        rank_samples = [row["seconds"] for row in measurements]
        samples = [
            max(intervals) for intervals in zip(*rank_samples, strict=True)
        ]
        rows.append(
            {
                "kind": first["kind"],
                "ranks": world_size,
                "block_bytes": first["block_bytes"],
                "bytes": first["bytes"],
                "wall_seconds": first["wall_seconds"],
                "seconds": statistics.median(samples),
                "samples": samples,
                "rank_samples": rank_samples,
            }
        )
    return rows


def fit_collectives(
    samples: Sequence[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Fit overhead + bytes / min(rate_limit, efficiency * shared_rate).

    Samples of each kind share one family across rank counts. The fit minimizes squared duration residuals after subtracting route_fixed_seconds. A route-rate threshold partitions the samples into implementation-limited and route-limited sets; each partition is linear in the inverse rates. With one route speed, the implementation limit is unidentifiable and remains null.
    """
    grouped: dict[str, list[dict[str, Any]]] = {}
    for sample in samples:
        grouped.setdefault(f"collective.{sample['kind']}", []).append(sample)
    result = {}
    for name, rows in grouped.items():
        sizes = np.array([row["bytes"] for row in rows])
        routes = np.array([row["shared_rate"] for row in rows])
        seconds = np.array(
            [
                row["seconds"] - row.get("route_fixed_seconds", 0.0)
                for row in rows
            ]
        )

        def solve(*columns: np.ndarray) -> tuple[np.ndarray, float]:
            matrix = np.column_stack((np.ones_like(seconds), *columns))
            parameters = np.linalg.lstsq(matrix, seconds, rcond=None)[0]
            if parameters[0] < 0:
                parameters = np.concatenate(
                    (
                        [0.0],
                        np.linalg.lstsq(matrix[:, 1:], seconds, rcond=None)[0],
                    )
                )
            return parameters, float(
                np.sum((matrix @ parameters - seconds) ** 2)
            )

        parameters, loss = solve(sizes / routes)
        fitted = {
            "overhead_seconds": float(parameters[0]),
            "efficiency": float(1 / parameters[1]),
            "rate_limit": None,
        }
        speeds = np.unique(routes)
        base = speeds[-1]
        for speed in speeds[1:]:
            limited = routes >= speed
            parameters, candidate_loss = solve(
                sizes / base * limited, sizes / routes * ~limited
            )
            overhead, inverse_limit, inverse_efficiency = parameters
            if (
                inverse_limit > 0
                and inverse_efficiency > 0
                and inverse_efficiency * base / speed <= inverse_limit
                and inverse_limit
                <= inverse_efficiency * base / routes[~limited].max()
                and candidate_loss < loss
            ):
                fitted = {
                    "overhead_seconds": float(overhead),
                    "efficiency": float(1 / inverse_efficiency),
                    "rate_limit": float(base / inverse_limit),
                }
                loss = candidate_loss
        # Include minima where the rate limit meets an observed route speed.
        for speed in speeds[:-1]:
            parameters, candidate_loss = solve(
                sizes / np.minimum(routes, speed)
            )
            if parameters[1] > 0 and candidate_loss < loss:
                fitted = {
                    "overhead_seconds": float(parameters[0]),
                    "efficiency": float(1 / parameters[1]),
                    "rate_limit": float(speed / parameters[1]),
                }
                loss = candidate_loss
        result[name] = fitted
    return result


def _references(platform, memories, transports, allocator, observation=None):
    """Initial shared payload rates and startup for each collective's peer flows."""
    from ._collective_routes import (
        collective_group,
        collective_ring,
        collective_route,
        collective_transport,
    )

    observation = (
        observation
        if observation is not None
        else collective_group(platform, memories, transports)
    )
    ring = collective_ring(platform, memories, observation)
    root = ring.index(memories[0])
    chain = ring[root:] + ring[:root]
    references = {}
    for kind in COLLECTIVE_KINDS:
        if kind in ("all_gather", "reduce_scatter"):
            pairs = list(zip(ring, ring[1:] + ring[:1], strict=True))
        elif kind == "broadcast":
            pairs = list(zip(chain[:-1], chain[1:], strict=True))
        else:
            pairs = [(peer, memories[0]) for peer in memories[1:]]
        plans = [
            collective_route(platform, a, b, transports, observation)
            for a, b in pairs
        ]
        modes = [
            collective_transport(platform, a, b, transports, observation)
            for a, b in pairs
        ]
        allocated = allocator.rates(
            {
                (i, j): key
                for i, (legs, _, _) in enumerate(plans)
                for j, key in enumerate(legs)
            },
            ce_flows=set(),
        )
        shared = {
            i: min(allocated[i, j] for j in range(len(legs)))
            for i, (legs, _, _) in enumerate(plans)
        }
        references[kind] = {
            "route_fixed_seconds": max(fixed for _, fixed, _ in plans),
            "shared_rate": min(shared.values()),
            "shared_rates": shared,
            "plans": plans,
            "transports": sorted({mode for mode, _ in modes}),
            "inferred": any(inferred for _, inferred in modes)
            or observation is None
            or not observation["rings"],
        }
    return references


def fit_transport_rate(samples, families) -> float | None:
    """Fit one transport ceiling with fixed kind factors and route allocations.

    The least-squares model is max(bytes / transport_limit, bytes / kind_route_rate), after subtracting the route startup and kind overhead. Candidate inverse limits are fitted on each interval between the observed inverse route rates. An unconstrained optimum leaves the limit null.
    """
    rows = [s for s in samples if f"collective.{s['kind']}" in families]
    if not rows:
        return None
    sizes = np.array([s["bytes"] for s in rows], dtype=float)
    ceilings = []
    times = []
    for sample in rows:
        family = families[f"collective.{sample['kind']}"]
        ceiling = family["efficiency"] * sample["shared_rate"]
        if family["rate_limit"] is not None:
            ceiling = min(ceiling, family["rate_limit"])
        ceilings.append(ceiling)
        times.append(
            sample["seconds"]
            - sample["route_fixed_seconds"]
            - family["overhead_seconds"]
        )
    thresholds = 1.0 / np.array(ceilings)
    observed = np.array(times)
    baseline = sizes * thresholds
    best_inverse = 0.0
    loss = float(np.sum((baseline - observed) ** 2))
    points = np.unique(thresholds)
    for lower, upper in zip(points, np.append(points[1:], np.inf), strict=True):
        limited = thresholds <= lower
        inverse = float(
            np.sum(sizes[limited] * observed[limited])
            / np.sum(sizes[limited] ** 2)
        )
        inverse = min(max(inverse, lower), upper)
        candidate = float(
            np.sum((np.maximum(sizes * inverse, baseline) - observed) ** 2)
        )
        if candidate < loss:
            loss, best_inverse = candidate, inverse
    return 1.0 / best_inverse if best_inverse else None


def calibrate_collectives(
    platform: Any,
    devices: Sequence[int],
    *,
    report: dict[str, Any] | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, dict[str, Any]]:
    """Calibrate W2 implementations and reserve W4/W8 durations for validation.

    Normal communicators provide their physical membership, channel ring and directed transport observations. Confirmed W2 P2P samples fit kind factors. If a normal W4/W8 group uses SHM, its first SHM pair also runs a controlled W2 sweep with P2P disabled, solely to fit the transport ceiling. Controlled observations do not enter the normal communicator table. Per-kind SHM ceilings remain in the report for assessing the shared ceiling.
    """
    from ._collective_observations import transport_table
    from ._transfers import TransferRates
    from ..target import Platform

    if isinstance(platform, str):
        platform = Platform.parse(platform)
    say = log or (lambda _: None)
    nodes = platform.device_nodes()
    ordered = sorted(
        devices, key=lambda index: platform.nodes[nodes[index]]["pci_bus_id"]
    )
    allocator = TransferRates(platform)
    groups: list[dict[str, Any]] = []
    transports: dict[str, Any] = {}
    if report is not None:
        report.update(
            devices=ordered,
            dtype="int32",
            groups=groups,
            transports=transports,
            threads={
                "intra_op": torch.get_num_threads(),
                "inter_op": torch.get_num_interop_threads(),
            },
            environment={
                key: os.environ.get(key)
                for key in ("NCCL_ALGO", "NCCL_PROTO", "NCCL_P2P_DISABLE")
            },
        )
    pairs = list(itertools.combinations(ordered, 2))
    if any(
        "topology" not in platform.route(f"{nodes[a]}.dram", f"{nodes[b]}.dram")
        for a, b in pairs
    ):
        from fhelium.native.runtime import query_machine
        from ..target._topology import populate_topologies

        populate_topologies(platform, query_machine(runtime_devices=False))
    representatives = {}
    for a, b in pairs:
        topology = platform.route(f"{nodes[a]}.dram", f"{nodes[b]}.dram")[
            "topology"
        ]
        representatives.setdefault(topology, [a, b])
    selections = list(representatives.values()) + [
        ordered[:size] for size in (4, 8) if size <= len(ordered)
    ]

    def measure(selected, *, controlled=False):
        memories = [f"{nodes[index]}.dram" for index in selected]
        group = {
            "ranks": len(selected),
            "devices": selected,
            "nodes": memories,
            "pci_bus_ids": [
                pci_bus_id(platform.nodes[nodes[index]]["pci_bus_id"])
                for index in selected
            ],
            "purpose": "transport" if controlled else "normal",
        }
        groups.append(group)
        say(
            f"{len(selected)}-rank collective calibration on CUDA devices {selected}"
            + (" with P2P disabled" if controlled else "")
        )
        group["samples"] = measure_collectives(
            selected,
            report=group,
            environment={"NCCL_P2P_DISABLE": "1"} if controlled else None,
        )
        group["observation"] = collective_observation(
            platform, memories, group["nccl_logs"]
        )
        return group

    observations = [measure(selected)["observation"] for selected in selections]
    transports.update(transport_table(platform, observations))
    shm_pair = next(
        (
            (edge["source"], edge["target"])
            for observation in observations
            if len(observation["pci_bus_ids"]) > 2
            for edge in observation["edges"]
            if edge["transport"] == "shm"
        ),
        None,
    )
    if shm_pair is not None:
        by_pci = {
            pci_bus_id(platform.nodes[nodes[index]]["pci_bus_id"]): index
            for index in ordered
        }
        measure(sorted(by_pci[device] for device in shm_pair), controlled=True)
    for group in groups:
        references = _references(
            platform,
            group["nodes"],
            transports,
            allocator,
            group["observation"],
        )
        group["references"] = references
        group["shared_rates"] = {
            kind: ref["shared_rates"] for kind, ref in references.items()
        }
        for sample in group["samples"]:
            reference = references[sample["kind"]]
            sample.update(
                {
                    key: reference[key]
                    for key in (
                        "route_fixed_seconds",
                        "shared_rate",
                        "transports",
                        "inferred",
                    )
                }
            )
    training = [
        sample
        for group in groups
        if group["ranks"] == 2
        for sample in group["samples"]
        if not sample["inferred"]
    ]
    families = fit_collectives(
        [s for s in training if s["transports"] == ["p2p"]]
    )
    shm = [s for s in training if s["transports"] == ["shm"]]
    limit = fit_transport_rate(shm, families)
    if limit is not None:
        transports["rate_limits"]["shm"] = limit
    if report is not None:
        report["transport_limits_by_kind"] = {
            kind: fit_transport_rate(
                [s for s in shm if s["kind"] == kind], families
            )
            for kind in COLLECTIVE_KINDS
        }
    from ._schedule import schedule

    for group in groups:
        for sample in group["samples"]:
            factors = families.get(f"collective.{sample['kind']}")
            if factors is None:
                continue
            plans = group["references"][sample["kind"]]["plans"]
            flows = {}
            coupled = sample["kind"] != "gather"
            for i, (keys, fixed, _) in enumerate(plans):
                mode = "shm" if len(keys) == 2 else "p2p"
                limits = [
                    factors["rate_limit"],
                    transports["rate_limits"].get(mode),
                ]
                flows[i] = (
                    keys,
                    (sample["route_fixed_seconds"] if coupled else fixed)
                    + factors["overhead_seconds"],
                    sample["bytes"],
                    factors["efficiency"],
                    min(
                        (limit for limit in limits if limit is not None),
                        default=None,
                    ),
                )
            starts, ends, _, _ = schedule(
                [[] for _ in plans],
                [0.0] * len(plans),
                flows,
                allocator,
                rate_groups=[list(flows)] if coupled else [],
                ce_flows=set(),
            )
            predicted = float(max(ends) - min(starts))
            payload_seconds = (
                predicted
                - sample["route_fixed_seconds"]
                - factors["overhead_seconds"]
            )
            sample.update(
                fitted_rate=sample["bytes"] / payload_seconds,
                predicted_seconds=predicted,
                error_percent=(predicted / sample["seconds"] - 1) * 100,
            )
    if report is not None:
        report["families"] = families
    return families
