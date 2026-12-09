"""Targets record consumed fields; passes receive the complete application Requirement."""

from __future__ import annotations

import json

import pytest
import torch

from fhelium import compile as fc
from fhelium.compile.mlir._compile import Options, resolve_target
from fhelium.compile.cost import save_kernel_families
from fhelium.compile.target import Target


def test_local_target_prefers_calibration_then_device_then_defaults(
    tmp_path, monkeypatch
):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    monkeypatch.setenv("FHELIUM_CACHE_DIR", str(tmp_path))
    plain = Target.local(0)
    path = tmp_path / "targets" / f"{plain.key}.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps({"values": {"devices.gpu.launch_seconds": 1.5e-6}})
    )
    target = Target.local(0)
    assert target.device.launch_seconds == 1.5e-6
    assert target.sources["devices.gpu.launch_seconds"] == "calibrated"
    capacity = torch.cuda.get_device_properties(0).total_memory >> 30 << 30
    assert target.memory("device").capacity_bytes == capacity
    assert target.sources["memories.device.capacity_bytes"] == "device"
    assert plain.sources["devices.gpu.launch_seconds"] == "nominal"


def test_parse_target_and_replace(
    platform_fixture,
):
    target = platform_fixture("rtx-a6000").view("gpu0")
    assert target.memory("l2").reuse_capacity_bytes == 6 << 20
    assert target.sources["memories.device.read_bandwidth"] == "class"
    assert set(
        platform_fixture("rtx-pro-6000-workstation-600w")
        .view("gpu0")
        .sources.values()
    ) == {"nominal"}
    smaller = target.replace(memories__device__capacity_bytes=24 << 30)
    assert smaller.memory("device").capacity_bytes == 24 << 30
    assert smaller.sources["memories.device.capacity_bytes"] == "supplied"
    assert smaller.device == target.device
    assert target.memory("device").capacity_bytes != 24 << 30
    with pytest.raises(KeyError):
        target.replace({"memories.device.capacity": 1})


def test_requirement_reaches_pipeline_passes(
    platform_fixture,
):
    from fhelium import CkksParameters, Preset
    from fhelium._mlir import ir
    from fhelium.compile.mlir import CapturedFunction
    from fhelium.compile.mlir._ir import create_context
    from fhelium.compile.mlir._compile import _system_spec

    target = platform_fixture("rtx-a6000").view("gpu0")
    parameters = CkksParameters.parse(Preset.slots8192_scale40_levels7)
    for requirement in (
        fc.Requirement(tile_width=7),
        fc.Requirement(device_memory=0.5, tile_width=7),
    ):
        seen = []

        def inspect(op, pass_):
            seen.append((pass_.target, pass_.requirement.get("tile_width")))
            assert pass_.requirement is requirement
            assert (
                ir.IntegerAttr(
                    ir.DictAttr(op.attributes["fhelium.requirement"])[
                        "tile_width"
                    ]
                ).value
                == 7
            )

        with create_context() as context:
            module = ir.Module.parse("module { func.func @entry() { return } }")
            module.operation.attributes["dlti.target_system_spec"] = (
                _system_spec(target, context)
            )
            captured = CapturedFunction(context, module, parameters, {}, ())
            fc.Pipeline((inspect, "fhelium-select-key-layouts")).run(
                captured, target=target, requirement=requirement
            )
        assert seen == [(target, 7)]
    assert hash(fc.Requirement(a=1, b="x")) == hash(fc.Requirement(b="x", a=1))


def test_cache_identity_follows_the_target_and_its_cost_data(
    platform_fixture, monkeypatch, tmp_path
):
    monkeypatch.setenv("FHELIUM_CACHE_DIR", str(tmp_path))

    def key(target, requirement=None):
        options = Options(
            pipeline=None,
            graph=False,
            registry=None,
            names={},
            root=None,
            cache=None,
            target=target,
            requirement=requirement,
        )
        resolve_target(options, torch.device("cpu"))
        return options.key

    target = Target.parse(platform_fixture("rtx-a6000").view("gpu0").dumps())
    before = key(target)
    assert key(target.replace({"memories.l2.capacity_bytes": 1})) != before
    assert key(target, fc.Requirement(custom_tile=7)) != key(
        target, fc.Requirement(custom_tile=8)
    )
    save_kernel_families(
        target,
        {
            "kernel": {
                "compute": 2.0,
                "memory": 1.0,
                "inflight_bytes": 16.0,
                "floor_seconds": 0.0,
            }
        },
    )
    assert key(target) != before
