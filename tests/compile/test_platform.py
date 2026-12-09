"""Platforms preserve single-device views and price directed transfer routes."""

from __future__ import annotations

import copy
import json

import pytest
import torch

from fhelium import compile as fc
from fhelium.compile.cost import CostModel
from fhelium.compile.cost import _describe
from fhelium.compile.target import Platform, Target


def test_platform_round_trip_and_target_view(platform_fixture, tmp_path):
    target = platform_fixture("rtx-a6000").view("gpu0")
    platform = Platform.from_target(target)
    component = platform.nodes["gpu0"]["component"]
    platform.nodes["gpu1"] = {"component": component, "overrides": {}}
    platform.sources[f"components.{component}.compute.gpu.clock_hz"] = (
        "supplied"
    )
    path = tmp_path / "platform.json"
    path.write_text(json.dumps(platform.dumps()))
    restored = Platform.parse(path.read_text())
    assert restored.dumps() == platform.dumps()
    view = restored.view("gpu0")
    assert view == target
    assert view.system_spec() == target.system_spec()
    assert view.platform is restored
    changed = view.replace(
        memories__device__capacity_bytes=24 << 30,
        devices__gpu__l2_sector_rate=3.8e12,
        devices__gpu__l2_request_rate=250e9,
    )
    assert changed.memory("device").capacity_bytes == 24 << 30
    assert changed.platform.nodes["gpu1"] == restored.nodes["gpu1"]
    assert changed.get("devices.gpu.l2_sector_rate") == 3.8e12
    assert changed.get("devices.gpu.l2_request_rate") == 250e9
    assert restored.view("gpu0").get("devices.gpu.l2_request_rate") is None
    assert restored.view("gpu0").get("devices.gpu.l2_sector_rate") is None
    assert (
        changed.platform.instance("gpu0")["compute"]["capabilities"][
            "l2_sector_rate"
        ]
        == 3.8e12
    )
    assert (
        changed.platform.instance("gpu0")["compute"]["capabilities"][
            "l2_request_rate"
        ]
        == 250e9
    )
    assert restored.view("gpu0").memory("device").capacity_bytes != 24 << 30
    assert changed.sources["memories.device.capacity_bytes"] == "supplied"
    plain = Target.parse(json.loads(json.dumps(target.dumps())))
    assert plain.platform.view("gpu0").flat() == plain.flat()
    assert platform_fixture("rtx-a6000").view("gpu0") == target
    assert fc.Platform is Platform
    with pytest.raises(ValueError):
        Platform.parse(str(path))
    with pytest.raises(ValueError):
        Target.parse(str(path))


def test_copy_cost_uses_host_and_shared_peer_capacity(
    platform_fixture, monkeypatch
):
    monkeypatch.setattr(_describe, "_architecture", lambda: "sm_86")
    platform = platform_fixture("rtx-a6000").view("gpu0").platform
    component = platform.nodes["gpu0"]["component"]
    platform.nodes["gpu1"] = {"component": component, "overrides": {}}
    platform.links["gpu0.pcie--rc0"]["capacity"]["forward"] = 16e9
    platform.links["gpu0.pcie--rc0"]["latency_seconds"] = 1e-6
    platform.links["gpu1.pcie--rc0"] = {
        "source": "gpu1.dram",
        "target": "rc0",
        "kind": "pcie",
        "capacity": {"forward": 8e9, "reverse": 12e9, "total": None},
        "latency_seconds": 2e-6,
    }
    host = platform.routes["host0->gpu0.dram"]
    host.update(
        modes={"pinned": {"rate": 10e9}, "pageable": {"rate": 4e9}},
        fixed_seconds=5e-6,
    )
    platform.nodes["host1"] = {**platform.nodes["host0"], "numa_node": 1}
    platform.links["rc0--host1"] = {
        **platform.links["rc0--host0"],
        "target": "host1",
    }
    platform.routes["host1->gpu0.dram"] = {
        **host,
        "path": ["rc0--host1", "gpu0.pcie--rc0"],
        "modes": {"pinned": {"rate": 10e9}, "pageable": {"rate": 2e9}},
        "fixed_seconds": 7e-6,
    }
    download = platform.routes["gpu0.dram->host0"]
    download.update(
        modes={"pinned": {"rate": 9e9}, "pageable": {"rate": 3e9}},
        fixed_seconds=6e-6,
    )
    platform.routes["gpu0.dram->gpu1.dram"] = {
        "path": ["gpu0.pcie--rc0", "gpu1.pcie--rc0"],
        "fixed_seconds": 3e-6,
        "modes": {"p2p": {"rate": 20e9}},
    }
    nodes = torch.zeros((5, _describe._NODE_COLUMNS), dtype=torch.int64)
    nodes[:, 0] = 2
    nodes[:, 1] = -1
    nodes[:, 12] = 65536
    nodes[:, 13:15] = -1
    nodes[:, 15:20] = torch.tensor(
        [
            [1, -1, 0, 1, 0],
            [1, -1, 0, 0, 1],
            [2, 0, -1, 1, 0],
            [4, 0, 1, -1, -1],
            [3, 0, 0, -1, -1],
        ]
    )
    empty = torch.empty((0, 6), dtype=torch.int64)
    description = _describe._build(
        (
            nodes,
            empty,
            empty,
            empty,
            empty,
            empty[:, :4],
            empty[:, :2],
            empty,
            [],
        ),
        {},
        {},
        (),
    )
    model = CostModel(platform)
    identity = model.identity
    result = model.program(description)
    assert model.identity == identity
    expected = [
        5e-6 + 65536 / 10e9,
        7e-6 + 65536 / 2e9,
        6e-6 + 65536 / 9e9,
        3e-6 + 65536 / 12e9,
        131072 / model.dram_copy + model.graph_node_seconds,
    ]
    assert result.breakdown["seconds"] == pytest.approx(expected)
    assert [model.kernel(r) for r in description.records()] == pytest.approx(
        expected
    )
    changed = copy.deepcopy(platform)
    changed.links["gpu1.pcie--rc0"]["capacity"]["reverse"] = 6e9
    other = CostModel(changed)
    other.program(description)
    assert other.identity != model.identity
    assert other.program(description).breakdown["seconds"][3] == pytest.approx(
        3e-6 + 65536 / 6e9
    )
    implementation = CostModel(
        platform, families={"copy.PtoP": {"overhead_seconds": 7.5e-6}}
    )
    priced = implementation.program(description).breakdown["seconds"]
    assert priced[3] == pytest.approx(expected[3] + 7.5e-6)
    assert implementation.kernel(description.record(3)) == pytest.approx(
        expected[3] + 7.5e-6
    )
    assert implementation.program(description, families=False).breakdown[
        "seconds"
    ] == pytest.approx(expected)


def test_max_min_rates_share_direction_and_total_capacity():
    from fhelium.compile.cost._transfers import TransferRates

    platform = Platform(
        links={
            "bus": {
                "source": "a",
                "target": "b",
                "capacity": {
                    "forward": 100.0,
                    "reverse": 100.0,
                    "total": 120.0,
                },
            }
        },
        routes={
            "a->b": {
                "path": ["bus"],
                "fixed_seconds": 0,
                "modes": {"fast": {"rate": 100.0}, "slow": {"rate": 20.0}},
            },
            "b->a": {
                "path": ["bus"],
                "fixed_seconds": 0,
                "modes": {"fast": {"rate": 100.0}},
            },
        },
    )
    allocator = TransferRates(platform)
    flows = {
        0: ("a", "b", "fast"),
        1: ("a", "b", "slow"),
        2: ("b", "a", "fast"),
    }
    assert allocator.rates(flows) == pytest.approx({0: 50, 1: 20, 2: 50})
    del flows[1]
    assert allocator.rates(flows) == pytest.approx({0: 60, 2: 60})
    del flows[2]
    assert allocator.rates(flows) == pytest.approx({0: 100})

    platform.links["bus"]["capacity"]["total"] = 40.0
    allocator = TransferRates(platform)
    assert allocator.rate("a", "b", "fast") == 100.0
    assert allocator.rates({0: ("a", "b", "fast")}) == {0: 100.0}
    assert allocator.rates(
        {0: ("a", "b", "fast"), 1: ("b", "a", "fast")}
    ) == pytest.approx({0: 20.0, 1: 20.0})


def test_cpu_cost_uses_remote_numa_route():
    from fhelium.compile.cost import KernelRecord, Provenance, Stream

    platform = Platform(
        nodes={
            "cpu0": {
                "compute": {
                    "class": "cpu",
                    "memory": "host0",
                    "capabilities": {"modmul": {"int32": 1e9, "int64": 5e8}},
                }
            },
            "host0": {
                "read_bandwidth": 10e9,
                "write_bandwidth": 10e9,
                "copy_bandwidth": 20e9,
            },
            "host1": {
                "read_bandwidth": 10e9,
                "write_bandwidth": 10e9,
                "copy_bandwidth": 20e9,
            },
        },
        links={
            "remote": {
                "source": "cpu0",
                "target": "host1",
                "capacity": {"forward": 2e9, "reverse": None, "total": None},
            }
        },
        routes={
            "cpu0->host0": {
                "path": [],
                "fixed_seconds": 0,
                "modes": {"read": {"rate": 10e9}, "write": {"rate": 10e9}},
            },
            "cpu0->host1": {
                "path": ["remote"],
                "fixed_seconds": 0,
                "modes": {"read": {"rate": 8e9}, "write": {"rate": 8e9}},
            },
        },
    )
    record = KernelRecord(
        "kernel",
        "cpu_modmul",
        "",
        (1, 1, 1),
        (1, 1, 1),
        0,
        0,
        {"int32": 1000},
        0,
        (Stream("workspace", None, 16000, 8000),),
        Provenance(None, None),
    )
    model = CostModel(platform, node="cpu0")
    assert model.kernel(record) == pytest.approx(2.4e-6)
    assert model.kernel(record, memory_node="host1") == pytest.approx(12e-6)


@pytest.mark.parametrize(
    "durations, capacity",
    [([2.0, 2.0], 100.0), ([1.0, 1.0], None), ([2.0, 1.0], None)],
)
def test_shared_capacity_requires_saturation_and_respects_lower_bound(
    monkeypatch, durations, capacity
):
    from fhelium.compile.target import _calibrate_routes as calibration

    platform = Platform(
        nodes={
            "gpu0": {"component": "gpu", "host": "host0"},
            "host0": {"memory_kind": "host", "numa_node": 0},
        },
        links={
            "bus": {
                "source": "host0",
                "target": "gpu0.dram",
                "kind": "pcie",
                "capacity": {
                    "forward": 1000.0,
                    "reverse": 1000.0,
                    "total": 2000.0,
                },
            }
        },
        routes={
            name: {
                "path": ["bus"],
                "fixed_seconds": 0.0,
                "modes": {"pinned": {"rate": 100.0}},
            }
            for name in ("host0->gpu0.dram", "gpu0.dram->host0")
        },
    )
    concurrent = iter(durations)

    def measure(requests, size, repeats):
        elapsed = 1.0 if len(requests) == 1 else next(concurrent)
        return {
            "seconds": [[elapsed] * repeats for _ in requests],
            "span_seconds": [elapsed] * repeats,
            "aggregate_rates": [len(requests) * size / elapsed] * repeats,
            "copies_per_sample": 5,
            "bytes": [size] * len(requests),
        }

    monkeypatch.setattr(calibration, "measure_transfers", measure)
    report = {}
    calibration.calibrate_shared(
        platform, ["gpu0"], {"gpu0": 0}, report, size=100, rounds=2
    )
    assert platform.links["bus"]["capacity"] == {
        "forward": None,
        "reverse": None,
        "total": capacity,
    }
    observed = report["shared_segments"][0]["measurements"]["total"]
    assert observed["lower_bound"] == 200.0 / min(durations)
    if capacity is None:
        assert "rate" not in observed
        assert "links.bus.capacity.total" not in platform.sources


def test_ineligible_pair_still_bounds_every_segment_of_its_isolated_routes(
    monkeypatch,
):
    from fhelium.compile.target import _calibrate_routes as calibration

    nodes = {
        "host0": {"memory_kind": "host", "numa_node": 0},
        "host1": {"memory_kind": "host", "numa_node": 1},
        **{
            f"gpu{i}": {
                "component": "gpu",
                "host": "host0" if i == 2 else "host1",
            }
            for i in (2, 4, 6)
        },
    }
    links = {
        name: {
            "source": source,
            "target": target,
            "kind": kind,
            "capacity": dict.fromkeys(("forward", "reverse", "total")),
        }
        for name, source, target, kind in (
            ("host0", "host0", "numa0", "host-memory"),
            ("host1", "host1", "numa1", "host-memory"),
            ("socket", "numa1", "numa0", "socket-interconnect"),
            ("bus", "numa0", "gpu2.dram", "pcie"),
            ("gpu4", "gpu4.dram", "numa1", "pcie"),
            ("gpu6", "gpu6.dram", "numa1", "pcie"),
        )
    }
    routes = {
        name: {
            "path": path,
            "fixed_seconds": 0.0,
            "modes": {mode: {"rate": rate}},
        }
        for name, path, mode, rate in (
            ("host0->gpu2.dram", ["host0", "bus"], "pinned", 56.0),
            ("host1->gpu2.dram", ["host1", "socket", "bus"], "pinned", 40.0),
            ("gpu4.dram->gpu2.dram", ["gpu4", "socket", "bus"], "p2p", 16.0),
            ("gpu6.dram->gpu2.dram", ["gpu6", "socket", "bus"], "p2p", 16.0),
            ("gpu2.dram->gpu4.dram", ["bus", "socket", "gpu4"], "p2p", 16.0),
            ("gpu2.dram->gpu6.dram", ["bus", "socket", "gpu6"], "p2p", 16.0),
            ("gpu4.dram->gpu6.dram", ["gpu4", "gpu6"], "p2p", 56.0),
            ("gpu6.dram->gpu4.dram", ["gpu6", "gpu4"], "p2p", 56.0),
        )
    }
    platform = Platform(nodes=nodes, links=links, routes=routes)

    def measure(requests, size, repeats):
        if len(requests) == 1:
            spec = requests[0]
            rate = (
                (56.0 if spec["numa_node"] == 0 else 40.0)
                if spec["source"] == -1
                else 16.0
            )
        else:
            rate = 16.0
        elapsed = len(requests) * size / rate
        return {
            "seconds": [[elapsed] * repeats for _ in requests],
            "span_seconds": [elapsed] * repeats,
            "aggregate_rates": [rate] * repeats,
            "copies_per_sample": 5,
            "bytes": [size] * len(requests),
        }

    monkeypatch.setattr(calibration, "measure_transfers", measure)
    report = {}
    indices = {f"gpu{i}": i for i in (2, 4, 6)}
    calibration.calibrate_shared(
        platform, list(indices), indices, report, size=560, rounds=1
    )
    group = next(
        group
        for group in report["shared_segments"]
        if group["representative"] == "bus"
    )
    entry = group["measurements"]["forward"]
    assert entry["lower_bound"] == 56.0
    assert platform.links["bus"]["capacity"]["forward"] is None
    peer_pair = next(
        observation
        for observation in entry["observations"]
        if all(name.startswith("gpu") for name in observation["routes"])
    )
    assert peer_pair["capacity_fit"]
    assert peer_pair["status"] == "unidentified"
    assert "rate" not in peer_pair

    peer_group = next(
        group
        for group in report["shared_segments"]
        if group["representative"] == "gpu4"
    )
    paired_routes = {
        frozenset(observation["routes"])
        for observation in peer_group["measurements"]["total"]["observations"]
    }
    assert (
        frozenset(("gpu2.dram->gpu4.dram", "gpu4.dram->gpu2.dram"))
        in paired_routes
    )
    assert (
        frozenset(("gpu4.dram->gpu6.dram", "gpu6.dram->gpu4.dram"))
        in paired_routes
    )


@pytest.mark.parametrize("elapsed, capacity", [(1.02, 200.0), (1.25, None)])
def test_capacity_uses_span_noise_and_keeps_observed_lower_bound(
    elapsed, capacity
):
    from fhelium.compile.target import _calibrate_routes as calibration

    names = ["a->b", "b->a"]
    platform = Platform(
        links={
            "bus": {
                "source": "a",
                "target": "b",
                "capacity": dict.fromkeys(("forward", "reverse", "total")),
            }
        },
        routes={
            name: {
                "path": ["bus"],
                "fixed_seconds": 0.0,
                "modes": {"p2p": {"rate": 1000.0}},
            }
            for name in names
        },
    )

    def measured(spans, flows):
        return {
            "seconds": [spans] * flows,
            "span_seconds": spans,
            "aggregate_rates": [flows * 100 / value for value in spans],
            "bytes": [100] * flows,
            "copies_per_sample": 5,
        }

    observations = []
    for index, (spans, baseline) in enumerate(
        (
            ([elapsed - 0.01, elapsed, elapsed + 0.01], [0.55] * 3),
            ([0.99, 1.0, 1.01], [0.2, 0.6, 1.0]),
        )
    ):
        sample = measured(spans, 2)
        isolated = [measured(baseline, 1)] * 2
        pattern = calibration.execution_pattern(sample, isolated)
        pattern["saturated"] = index == 0
        observations.append(
            {
                "routes": names,
                "isolated": isolated,
                "samples": [sample],
                "execution": [pattern],
                "capacity_fit": True,
            }
        )
    report = {
        "shared_segments": [
            {
                "members": ["bus"],
                "representative": "bus",
                "measurements": {"total": {"observations": observations}},
            }
        ]
    }
    calibration._identify_shared(platform, report)
    entry = report["shared_segments"][0]["measurements"]["total"]
    assert entry["lower_bound"] == 200.0
    assert platform.links["bus"]["capacity"]["total"] == capacity
    if capacity is not None:
        assert entry["sources"][0]["rate"] < capacity
        assert entry["sources"][0]["capacity_rate"] == capacity
        assert (
            entry["sources"][0]["selection"] == "lower_bound_within_tolerance"
        )
    else:
        assert "sources" not in entry


def test_endpoint_fan_identifies_capacity_across_independent_peer_paths(
    monkeypatch,
):
    from fhelium.compile.target import _calibrate_routes as calibration

    nodes = {"host0": {"memory_kind": "host", "numa_node": 0}}
    nodes.update(
        {f"gpu{i}": {"component": "gpu", "host": "host0"} for i in (4, 5, 6, 7)}
    )
    links = {
        name: {
            "source": source,
            "target": target,
            "kind": kind,
            "capacity": dict.fromkeys(("forward", "reverse", "total")),
        }
        for name, source, target, kind in (
            ("ingress", "root", "gpu4.dram", "pcie"),
            ("peer5", "gpu5.dram", "root", "pcie"),
            ("peer6", "gpu6.dram", "socket", "pcie"),
            ("peer7", "gpu7.dram", "socket", "pcie"),
            ("socket", "socket", "root", "socket-interconnect"),
            ("host", "host0", "root", "host-memory"),
        )
    }
    routes = {}
    for peer, path, mode in (
        ("gpu5.dram", ["peer5", "ingress"], "p2p"),
        ("gpu6.dram", ["peer6", "socket", "ingress"], "p2p"),
        ("gpu7.dram", ["peer7", "socket", "ingress"], "p2p"),
        ("host0", ["host", "ingress"], "pinned"),
    ):
        for source, target, segments in (
            (peer, "gpu4.dram", path),
            ("gpu4.dram", peer, path[::-1]),
        ):
            routes[f"{source}->{target}"] = {
                "path": segments,
                "fixed_seconds": 0.0,
                "modes": {mode: {"rate": 1000.0}},
            }
    platform = Platform(nodes=nodes, links=links, routes=routes)

    def measure(requests, size, repeats):
        endpoint = any(
            all(request[end] == 4 for request in requests)
            for end in ("source", "target")
        )
        rate = (
            1500.0
            if len(requests) >= 2 and endpoint
            else len(requests) * 1000.0
        )
        elapsed = len(requests) * size / rate
        return {
            "seconds": [[elapsed] * repeats for _ in requests],
            "span_seconds": [elapsed] * repeats,
            "aggregate_rates": [rate] * repeats,
            "copies_per_sample": 5,
            "bytes": [size] * len(requests),
        }

    monkeypatch.setattr(calibration, "measure_transfers", measure)
    indices = {f"gpu{i}": i for i in (4, 5, 6, 7)}
    report = {}
    calibration.calibrate_shared(
        platform, list(indices), indices, report, size=100, rounds=1
    )
    group = next(
        group
        for group in report["shared_segments"]
        if group["representative"] == "ingress"
    )
    for direction in ("forward", "reverse"):
        entry = group["measurements"][direction]
        assert platform.links["ingress"]["capacity"][
            direction
        ] == pytest.approx(1500.0)
        assert any(
            source["capacity_basis"] == "endpoint_access_multi_path"
            for source in entry["sources"]
        )
        mixed = next(
            observation
            for observation in entry["observations"]
            if len(observation["routes"]) == 3
        )
        assert not mixed["capacity_fit"]
        assert not any("gpu7" in route for route in mixed["routes"])


def test_acs_redirect_shares_uplink_and_counts_both_traversals():
    from fhelium.compile.cost._transfers import TransferRates
    from fhelium.compile.target._topology import apply_pci_redirects
    from fhelium.compile.target import _calibrate_routes as calibration

    ports = ['pci:0000:02:00.0', 'pci:0000:02:01.0']
    switch, root = 'pci:0000:01:00.0', 'rc0000:00'
    platform = Platform(
        components={'gpu': {}},
        nodes={
            **{
                f'gpu{i}': {
                    'component': 'gpu',
                    'pci_bus_id': f'0000:0{i + 3}:00.0',
                }
                for i in range(2)
            },
            **{node: {'kind': 'fabric'} for node in [*ports, switch, root]},
        },
    )
    for name, source, target in [
        ('uplink', switch, root),
        *[(f'leaf{i}', f'gpu{i}.dram', ports[i]) for i in range(2)],
        *[(f'port{i}', ports[i], switch) for i in range(2)],
    ]:
        platform.links[name] = {
            'source': source,
            'target': target,
            'kind': 'pcie',
            'capacity': {'forward': 100.0, 'reverse': 100.0, 'total': None},
        }
    names = ['gpu0.dram->gpu1.dram', 'gpu1.dram->gpu0.dram']
    for name in names:
        platform.routes[name] = {
            'path': [],
            'topology': 'PIX',
            'fixed_seconds': 0.0,
            'modes': {'p2p': {'rate': 100.0}},
        }
    machine = {
        'physical_devices': [
            {
                'pci_bus_id': f'0000:0{i + 3}:00.0',
                'pci_ancestors': ['pci0000:00', switch[4:], ports[i][4:]],
                'iommu_group': i,
                'pci_acs': {ports[i][4:]: None},
            }
            for i in range(2)
        ]
    }
    flows = {i: (*name.split('->'), 'p2p') for i, name in enumerate(names)}
    apply_pci_redirects(platform, machine)
    assert TransferRates(platform).rate(*flows[0]) == 100.0
    assert TransferRates(platform).rates(flows) == {0: 50.0, 1: 50.0}

    def sample(count, seconds):
        return {
            'bytes': [100] * count,
            'seconds': [[seconds] * 3] * count,
            'span_seconds': [seconds] * 3,
            'aggregate_rates': [count * 100 / seconds] * 3,
            'copies_per_sample': 5,
        }

    isolated, concurrent = [sample(1, 1.0)] * 2, sample(2, 2.0)
    pattern = calibration.execution_pattern(concurrent, isolated)
    pattern['saturated'] = True
    report = {
        'shared_segments': [
            {
                'representative': 'uplink',
                'members': ['uplink'],
                'measurements': {
                    'total': {
                        'observations': [
                            {
                                'routes': names,
                                'isolated': isolated,
                                'samples': [concurrent],
                                'execution': [pattern],
                                'capacity_fit': True,
                            }
                        ]
                    }
                },
            }
        ]
    }
    calibration._identify_shared(copy.deepcopy(platform), report)
    assert (
        report['shared_segments'][0]['measurements']['total']['lower_bound']
        == 200.0
    )

    for device in machine['physical_devices']:
        device['pci_acs'] = {key: 0 for key in device['pci_acs']}
    apply_pci_redirects(platform, machine)
    assert TransferRates(platform).rates(flows) == {0: 100.0, 1: 100.0}
    for device in machine['physical_devices']:
        device['pci_acs'] = {key: None for key in device['pci_acs']}
        device['iommu_group'] = None
    apply_pci_redirects(platform, machine)
    assert TransferRates(platform).rates(flows) == {0: 100.0, 1: 100.0}
    machine['physical_devices'][0]['pci_acs'] = {ports[0][4:]: 4}
    apply_pci_redirects(platform, machine)
    assert TransferRates(platform).rates(flows) == {0: 50.0, 1: 50.0}
