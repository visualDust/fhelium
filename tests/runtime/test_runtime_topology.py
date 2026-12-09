"""Native observations feed platform topology and benchmark hardware records."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest
import torch

from fhelium.benchmarks.suite.runner import collect_platform
from fhelium.compile import Platform
from fhelium.native.runtime import query_machine


def test_local_platform_uses_native_hardware_and_peer_routes():
    machine = query_machine()
    platform = Platform.local()
    assert machine["host"]["logical_processors"] > 0
    for numa in machine["host"]["numa_nodes"]:
        host = platform.nodes[f"host{numa['id']}"]
        cpu = platform.nodes[f"cpu{numa['id']}"]
        assert host["capacity_bytes"] == numa["memory_bytes"]
        assert cpu["compute"]["cpu"]["cpu_ids"] == numa["cpu_ids"]
    names = platform.device_nodes()
    for device in machine["devices"]:
        target = platform.view(names[device["index"]])
        assert target.identity.name == device["name"]
        assert target.memory("device").capacity_bytes == device[
            "memory_bytes"
        ] // (1 << 30) * (1 << 30)
    for peer in machine["peers"]:
        route = platform.routes[
            f"{names[peer['source']]}.dram->{names[peer['target']]}.dram"
        ]
        assert ("p2p" in route["modes"]) == peer["access"]
        assert ("host-staged" in route["modes"]) == (not peer["access"])


def test_benchmark_platform_observes_selected_execution_device():
    machine = query_machine()
    snapshot = collect_platform(torch.device("cpu"))
    assert (
        snapshot["logical_processors"] == machine["host"]["logical_processors"]
    )
    assert snapshot["name"] == machine["host"]["model"]
    assert snapshot["device"] == "cpu"
    assert snapshot["compute_capability"] is None


def test_management_discovery_preserves_parametersurable_cuda_visibility():
    machine = query_machine()
    if (
        len(machine["devices"]) < 2
        or machine["devices"][0]["backend"] != "cuda"
    ):
        pytest.skip("requires multiple visible NVIDIA GPUs")
    chosen = machine["devices"][-1]
    result = subprocess.check_output(
        [
            sys.executable,
            "-c",
            "import json, os, sys; from fhelium.compile import Platform; "
            "from fhelium.native.runtime import query_machine; "
            "inventory=query_machine(runtime_devices=False); "
            "assert not inventory['devices']; "
            "os.environ['CUDA_VISIBLE_DEVICES']=sys.argv[1]; "
            "p=Platform.local(calibrated=False); "
            "print(json.dumps({'gpus': sorted(n['pci_bus_id'] for n in p.nodes.values() if 'component' in n), 'visible': p.device_nodes()}))",
            chosen["uuid"],
        ],
        text=True,
    )
    observed = json.loads(result)
    assert observed["gpus"] == sorted(
        device["pci_bus_id"] for device in machine["physical_devices"]
    )
    assert observed["visible"] == {"0": f"gpu{chosen['physical_index']}"}
