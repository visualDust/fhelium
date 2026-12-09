"""Descriptions list the launches that execution runs, without executing them, and the cost model estimates them."""

from __future__ import annotations

import gc
import re

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from fhelium import Preset
from fhelium import compile as fc
from fhelium.compile.cost import (
    CostModel,
    KernelRecord,
    Provenance,
    Stream,
    describe,
    describe_program,
    kernel_families,
    save_kernel_families,
)
from fhelium._mlir._mlir_libs import _fhelium_cost
from fhelium.compile.mlir._provider import provider
from fhelium.eager import Engine
from fhelium.compile.target import Target

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def test_provider_creation_and_registration_without_cuda():
    from fhelium._mlir import ir

    def lower(module):
        raise AssertionError("Creating a provider must not lower an operation")

    estimator = _fhelium_cost.cached_provider(
        lower,
        _fhelium_cost.Prices(),
        {},
        4,
        3.19,
        "radix2_compact",
        "test",
        calibrated=True,
    )
    assert estimator.calibrated
    assert estimator.statistics()["lowered"] == 0
    with ir.Context() as context:
        _fhelium_cost.set_provider(context, estimator)
        _fhelium_cost.set_provider(context, None)


def _program(target=None, device="cuda:0"):
    engine = Engine(Preset.slots8192_scale40_levels7, rng_seed=17)
    secret = engine.create_secret_key(device=device)
    public = engine.create_public_key(secret, device=device)
    rotation = engine.create_rotation_key(1, secret, device=device)
    relinearization = engine.create_relinearization_key(secret, device=device)
    message = torch.linspace(-0.4, 0.4, engine.num_slots, dtype=torch.float64)
    x = engine.encrypt_message(message, public, device=device)

    def body(x):
        ntt = engine.coefficient_domain_to_ntt_domain(x)
        squared = engine.relinearize(
            engine.multiply(ntt, ntt), relinearization, rescale=True
        )
        return engine.add(squared, engine.rotate_with_key(squared, rotation))

    return (
        fc.compile(
            body,
            engine=engine,
            cache=False,
            graph=False,
            target=target,
            on_miss="compile",
        ),
        x,
        rotation,
    )


def _short(name: str) -> str:
    return re.split(r"[<(]", re.sub(r"^void ", "", name), maxsplit=1)[0]


@cuda
def test_description_lists_the_executed_kernels_without_executing():
    compiled, x, _ = _program()
    compiled(x)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as trace:
        compiled(x)
        torch.cuda.synchronize()
    executed = [
        _short(event.name)
        for event in trace.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
        and not event.name.startswith(("Memcpy", "Memset"))
    ]

    with profile(activities=[ProfilerActivity.CUDA]) as quiet:
        description = describe_program(compiled, x)
        torch.cuda.synchronize()
    assert not [
        event
        for event in quiet.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
        and not event.name.startswith(("Memcpy", "Memset"))
    ]
    described = [
        _short(name)
        for name, kind in zip(
            description.names(),
            description.kind[description.signature],
            strict=True,
        )
        if kind == 0
    ]
    assert described == executed
    assert description.signatures <= len(description)


@cuda
def test_cost_model_estimates_time_and_peak_per_launch():
    compiled, x, rotation = _program()
    compiled(x)
    description = describe_program(compiled, x, roles={"key": rotation})
    estimate = CostModel(Target.local()).program(description)
    seconds = estimate.breakdown["seconds"]
    assert len(seconds) == len(description)
    assert estimate.seconds == pytest.approx(float(seconds.sum()))
    assert (seconds > 0).all()
    assert estimate.peak_bytes >= estimate.breakdown["persistent_bytes"] > 0
    record = description.record(0)
    assert CostModel(Target.local()).kernel(record) > 0


@cuda
def test_fusion_estimates_agree_with_the_described_program():
    target = Target.local()
    compiled, x, rotation = _program(target)
    compiled(x)
    (specialization,) = compiled.specializations
    captured = specialization.compiled.captured
    estimator = provider(
        captured,
        compiled.engine,
        torch.device("cuda:0"),
        target,
        specialization.compiled.materials,
    )
    regions = sum(
        _fhelium_cost.estimate(op.operation, estimator)[0]
        for function in captured.module.body.operations
        for op in function.regions[0].blocks[0].operations
        if op.name == "fhelium_rns.fused"
    )
    description = describe_program(compiled, x, roles={"key": rotation})
    seconds = CostModel(target).program(description).breakdown["seconds"]
    generated = [
        "fhelium_endpoint_" in name or "fhelium_fused_" in name
        for name in description.names()
    ]
    described = float(seconds[generated].sum())
    assert regions > 0
    assert regions == pytest.approx(described, rel=0.25)


@cuda
def test_compiled_functions_called_from_python_are_described():
    compiled, x, rotation = _program(Target.local())
    compiled(x)
    gc.freeze()
    try:
        description = describe_program(
            lambda value: compiled(value), x, roles={"key": rotation}
        )
    finally:
        gc.unfreeze()
    assert not description.unresolved
    assert any(
        "fhelium_endpoint_" in name or "fhelium_fused_" in name
        for name in description.names()
    )


@cuda
def test_work_that_needs_execution_cannot_be_described():
    value = torch.ones(4, device="cuda:0")
    with pytest.raises(RuntimeError):
        describe(lambda v: (v * 2).sum().item(), value)


def test_collective_fit_separates_route_efficiency_and_implementation_limit():
    from fhelium.compile.cost import fit_collectives

    expected = {
        "reduce_scatter": (2e-5, 0.8, 20e9),
        "broadcast": (1e-5, 0.9, None),
        "gather": (3e-5, 0.7, None),
    }
    samples = [
        {
            "kind": kind,
            "ranks": ranks,
            "bytes": size,
            "seconds": 3e-6
            + overhead
            + size / min(limit or float("inf"), efficiency * route),
            "route_fixed_seconds": 3e-6,
            "shared_rate": route,
        }
        for kind, (overhead, efficiency, limit) in expected.items()
        for ranks, route in ((2, 50e9), (4, 50e9 if kind == "gather" else 10e9))
        for size in (4096, 1 << 20, 16 << 20)
    ]
    fitted = fit_collectives(samples)
    for kind, (overhead, efficiency, limit) in expected.items():
        assert fitted[f"collective.{kind}"] == pytest.approx(
            {
                "overhead_seconds": overhead,
                "efficiency": efficiency,
                "rate_limit": limit,
            }
        )


def test_collective_calibration_selects_pci_prefixes_and_uses_every_rank(
    monkeypatch,
):
    import json
    import time
    from pathlib import Path
    from types import SimpleNamespace
    from fhelium.compile.cost import _collectives, _transfers

    monkeypatch.delenv("NCCL_P2P_DISABLE", raising=False)
    nodes = {
        f"gpu{i}": {"pci_bus_id": f"0000:{16 + i:02x}:00.0"} for i in range(8)
    }
    platform = SimpleNamespace(
        nodes=nodes,
        device_nodes=lambda: {i: f"gpu{i}" for i in range(8)},
        host=lambda _: "host",
        node_for_pci=lambda address: next(
            node
            for node, value in nodes.items()
            if value["pci_bus_id"] == address
        ),
        route=lambda source, target: {
            "fixed_seconds": 1e-6,
            "topology": "HOST"
            if "host" in (source, target)
            else "PIX"
            if int(source[3:-5]) // 2 == int(target[3:-5]) // 2
            else "NODE"
            if int(source[3:-5]) // 4 == int(target[3:-5]) // 4
            else "SYS",
            "modes": {"p2p": {"rate": 50e9}},
        },
    )
    monkeypatch.setattr(
        _transfers,
        "TransferRates",
        lambda _: SimpleNamespace(
            rates=lambda flows, **kwargs: {i: 50e9 for i in flows}
        ),
    )
    launched = []

    def run(command, **kwargs):
        config = json.loads(Path(command[-1]).read_text())
        devices = config["devices"]
        launched.append(devices)
        controlled = kwargs["env"].get("NCCL_P2P_DISABLE") == "1"
        lines = ["Channel 00/04 : " + " ".join(map(str, range(len(devices))))]
        for source in range(len(devices)):
            for target in range(len(devices)):
                if source != target:
                    shm = controlled or (
                        len(devices) > 2
                        and {devices[source], devices[target]} == {1, 2}
                    )
                    mode = "SHM/direct" if shm else "P2P/CUMEM"
                    lines.append(
                        f"Channel 00/0 : {source}[{devices[source]}] -> {target}[{devices[target]}] via {mode}"
                    )
        (Path(config["directory"]) / "nccl.test.0.log").write_text(
            "\n".join(lines) + "\n"
        )
        for rank in range(len(devices)):
            rows = []
            for kind in _collectives.COLLECTIVE_KINDS:
                for block in config["sizes"]:
                    payload = (
                        block * (len(devices) - 1)
                        if kind in ("all_gather", "reduce_scatter")
                        else block
                    )
                    seconds = (
                        2e-5
                        + payload / (10e9 if controlled else 20e9)
                        + rank * 1e-7
                    )
                    rows.append(
                        {
                            "kind": kind,
                            "block_bytes": block,
                            "bytes": payload,
                            "seconds": [
                                seconds * 0.99,
                                seconds,
                                seconds * 1.01,
                            ],
                            "wall_seconds": 0.01,
                        }
                    )
            (Path(config["directory"]) / f"rank{rank}.json").write_text(
                json.dumps({"ready": time.perf_counter(), "samples": rows})
            )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(_collectives.subprocess, "run", run)
    report = {}
    fitted = _collectives.calibrate_collectives(
        platform, list(reversed(range(8))), report=report
    )
    assert launched == [
        [0, 1],
        [0, 2],
        [0, 4],
        list(range(4)),
        list(range(8)),
        [1, 2],
    ]
    assert set(fitted) == {
        f"collective.{kind}" for kind in _collectives.COLLECTIVE_KINDS
    }
    controlled = report["groups"][-1]
    assert controlled["environment"]["NCCL_P2P_DISABLE"] == "1"
    assert {
        edge["transport"] for edge in controlled["observation"]["edges"]
    } == {"shm"}
    assert controlled["observation"] not in report["transports"]["groups"]
    assert all(
        pair["transport"] == "p2p" for pair in report["transports"]["pairs"]
    )
    assert all(
        family["efficiency"] == pytest.approx(0.4) for family in fitted.values()
    )
    assert 0 < report["transports"]["rate_limits"]["shm"] < 20e9
    group = next(group for group in report["groups"] if group["ranks"] == 8)
    assert group["pci_bus_ids"] == [
        nodes[f"gpu{i}"]["pci_bus_id"] for i in range(8)
    ]
    sample = group["samples"][0]
    assert sample["bytes"] == 7 * 4096
    assert len(sample["rank_samples"]) == 8
    assert sample["seconds"] == pytest.approx(2e-5 + 7 * 4096 / 20e9 + 7e-7)


def test_local_cost_table_overrides_roofline_defaults(
    platform_fixture, monkeypatch, tmp_path
):
    monkeypatch.setenv("FHELIUM_CACHE_DIR", str(tmp_path))
    target = Target.parse(platform_fixture("rtx-a6000").view("gpu0").dumps())
    assert kernel_families(target) == {}
    local = {
        "kernel": {
            "compute": 2.0,
            "memory": 1.0,
            "inflight_bytes": 4.0,
            "floor_seconds": 0.0,
        },
        "collective.reduce_scatter": {
            "overhead_seconds": 2e-5,
            "efficiency": 0.6,
            "rate_limit": 20e9,
        },
    }
    save_kernel_families(target, local)
    assert kernel_families(target) == local


@pytest.mark.skipif(
    torch.cuda.device_count() < 2, reason="requires two CUDA devices"
)
def test_description_runs_on_the_device_of_its_arguments():
    compiled, x, rotation = _program(device="cuda:1")
    compiled(x)
    with torch.cuda.device(1):
        expected = describe_program(compiled, x, roles={"key": rotation})
    with torch.cuda.device(0):
        described = describe_program(compiled, x, roles={"key": rotation})
        assert torch.cuda.current_device() == 0
    assert len(described) == len(expected) > 0
    assert described.names() == expected.names()


def test_launch_estimates_use_the_family_of_their_variant(
    platform_fixture,
):
    target = platform_fixture("rtx-a6000").view("gpu0")
    record = KernelRecord(
        kind="kernel",
        kernel="k",
        variant="slow",
        grid=(1024, 1, 1),
        block=(256, 1, 1),
        registers_per_thread=32,
        shared_bytes=0,
        modmuls={"int32": 1 << 32},
        other_ops=0,
        streams=(Stream("ciphertext", 0, 1 << 20, 1 << 20),),
        provenance=Provenance(None, None),
    )
    factors = {"compute": 4.0, "memory": 1.0, "floor_seconds": 0.0}
    plain = CostModel(target, families={})
    slow = CostModel(target, families={"k/slow": factors})
    assert slow.kernel(record) == pytest.approx(
        4 * plain.kernel(record), rel=0.05
    )


@pytest.mark.parametrize("transport_limit", [None, 16.0])
def test_transport_ceiling_preserves_fixed_kind_factors(transport_limit):
    from fhelium.compile.cost._collectives import fit_transport_rate

    families = {
        "collective.broadcast": {
            "overhead_seconds": 2.0,
            "efficiency": 0.5,
            "rate_limit": 32.0,
        }
    }
    samples = [
        {
            "kind": "broadcast",
            "bytes": size,
            "shared_rate": route,
            "route_fixed_seconds": 1.0,
            "seconds": 3.0
            + size / min(32.0, 0.5 * route, transport_limit or float("inf")),
        }
        for route in (16.0, 128.0)
        for size in (64.0, 256.0)
    ]
    assert fit_transport_rate(samples, families) == transport_limit
