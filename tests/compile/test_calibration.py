"""Local calibration, portable imports and named what-if models."""

import copy
import json
import warnings

import pytest
from click.testing import CliRunner

from fhelium import compile as fc
from fhelium._cli.platform import platform_group
from fhelium.compile.cost import CostModel
from fhelium.compile.cost._records import KernelRecord, Provenance
from fhelium.compile.cost import _tables
from fhelium.compile.target import Platform, Target, calibration_directory
from fhelium.compile.target._calibration import (
    export_calibration,
    import_calibration,
)


FAMILIES = {
    "kernel": {
        "compute": 2.0,
        "memory": 1.0,
        "inflight_bytes": 16.0,
        "floor_seconds": 0.0,
    }
}


def test_uncalibrated_uses_roofline_and_warns_once_per_device(
    platform_fixture, monkeypatch, tmp_path
):
    monkeypatch.setenv("FHELIUM_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(_tables, "_warned_devices", set())
    target = Target.parse(
        json.dumps(platform_fixture("rtx-a6000").view("gpu0").dumps())
    )
    assert _tables.kernel_families(target) == {}
    assert _tables.collective_transports(target) == {}
    assert _tables.operation_uncertainty(target) == {}
    assert _tables.calibration_status(target) == {
        "calibrated": False,
        "build": None,
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for device in ("cuda:0", "cuda:0", "cuda:1"):
            _tables.warn_uncalibrated(target, device)
    assert len(caught) == 2
    assert all(
        isinstance(item.message, _tables.UncalibratedWarning) for item in caught
    )
    assert "fhelium platform calibrate" in str(caught[0].message)
    assert "fhelium platform import <file>" in str(caught[0].message)
    _tables.save_kernel_families(target, FAMILIES)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _tables.warn_uncalibrated(target, "cuda:2")
    assert not caught
    assert _tables.kernel_families(target) == FAMILIES


def test_export_and_checked_local_import(
    platform_fixture, monkeypatch, tmp_path
):
    platform = platform_fixture("rtx-a6000")
    platform.cost_tables.clear()
    monkeypatch.setattr(
        Platform,
        "local",
        classmethod(lambda cls, **kwargs: copy.deepcopy(platform)),
    )
    monkeypatch.setenv("FHELIUM_CACHE_DIR", str(tmp_path / "source"))
    target = platform.view("gpu0")
    _tables.save_kernel_families(target, FAMILIES)
    runner = CliRunner()
    file = tmp_path / "calibration.json"
    exported = runner.invoke(platform_group, ["export", str(file)])
    assert exported.exit_code == 0, exported.output
    record = json.loads(file.read_text())
    assert Target.parse(record["targets"][target.key]) == target
    assert record["cost_tables"][target.key]["kernel_families"] == FAMILIES
    monkeypatch.setenv("FHELIUM_CACHE_DIR", str(tmp_path / "receiver"))
    wrong_build = copy.deepcopy(record)
    wrong_build["build"] = {"different": "build"}
    with pytest.raises(ValueError, match="build identity"):
        import_calibration(wrong_build)
    wrong_device = copy.deepcopy(record)
    wrong_device["targets"][target.key]["values"]["identity.name"] = "Other GPU"
    with pytest.raises(ValueError, match="device identities"):
        import_calibration(wrong_device)
    assert not calibration_directory().exists()
    imported = runner.invoke(platform_group, ["import", str(file)])
    assert imported.exit_code == 0, imported.output
    assert _tables.kernel_families(target) == FAMILIES
    assert (calibration_directory() / "platform.json").is_file()
    assert target.key in runner.invoke(platform_group, ["list"]).output


def test_named_platform_retains_foreign_prices_and_build(
    platform_fixture, monkeypatch, tmp_path
):
    monkeypatch.setenv("FHELIUM_CACHE_DIR", str(tmp_path))
    fixture = platform_fixture("rtx-pro-6000-maxq-300w")
    record = export_calibration(fixture)
    target = fixture.view("gpu0")
    foreign_build = {"implementation": "exported-build"}
    record["build"] = foreign_build
    record["cost_tables"][target.key]["build"] = foreign_build
    # A same-device local table must not replace the named model's prices.
    _tables.save_kernel_families(Target.parse(target.dumps()), FAMILIES)
    file = tmp_path / "foreign.json"
    file.write_text(json.dumps(record))
    runner = CliRunner()
    imported = runner.invoke(
        platform_group, ["import", str(file), "--name", "comparison"]
    )
    assert imported.exit_code == 0, imported.output
    named = Platform.parse("comparison")
    view = Target.parse("comparison")
    assert (
        _tables.kernel_families(view)
        == record["cost_tables"][target.key]["kernel_families"]
    )
    assert _tables.calibration_status(view) == {
        "calibrated": True,
        "build": foreign_build,
    }
    assert Platform.parse(json.dumps(named.dumps())).dumps() == named.dumps()
    kernel = KernelRecord(
        kind="kernel",
        kernel="kernel",
        variant="",
        grid=(1024, 1, 1),
        block=(256, 1, 1),
        registers_per_thread=32,
        shared_bytes=0,
        modmuls={"int32": 1 << 32},
        other_ops=0,
        streams=(),
        provenance=Provenance(None, None),
    )
    assert CostModel(view).kernel(kernel) == CostModel(target).kernel(kernel)
    assert fc.compile(lambda x: x, target="comparison").target == view
    assert _tables.kernel_families("comparison") == _tables.kernel_families(
        view
    )
    assert _tables.cost_identity("comparison") == _tables.cost_identity(view)
    assert "named\tcomparison" in runner.invoke(platform_group, ["list"]).output


def test_local_target_layers_defaults_device_and_calibration(
    platform_fixture, monkeypatch, tmp_path
):
    from fhelium.compile.target import _device, save_calibration

    monkeypatch.setenv("FHELIUM_CACHE_DIR", str(tmp_path))
    template = platform_fixture("rtx-a6000").view("gpu0")
    defaults = {key: value for key, (value, _) in template.flat().items()}
    queried = {
        key: value
        for key, value in defaults.items()
        if key.startswith("identity.")
    }
    queried["memories.device.capacity_bytes"] = 32 << 30
    monkeypatch.setattr(_device, "query", lambda index: (queried, defaults))
    plain = Target.local("cuda:0")
    assert plain.sources["devices.gpu.launch_seconds"] == "nominal"
    assert plain.memory("device").capacity_bytes == 32 << 30
    save_calibration(
        plain.key, {"values": {"devices.gpu.launch_seconds": 1.5e-6}}
    )
    calibrated = Target.local("cuda:0")
    assert calibrated.device.launch_seconds == 1.5e-6
    assert calibrated.sources["devices.gpu.launch_seconds"] == "calibrated"
    assert calibrated.memory("device").capacity_bytes == 32 << 30
    with pytest.raises(FileNotFoundError):
        Platform.parse("rtx-a6000")


def test_parametersured_calibration_and_cache_root(
    platform_fixture, monkeypatch, tmp_path
):
    from pathlib import Path

    import torch

    from fhelium import knobs
    from fhelium.compile.mlir._compile import local_target
    from fhelium.compile.target._calibration import named_path

    monkeypatch.setattr(knobs, "_overrides", {})
    root = tmp_path / "cache"
    monkeypatch.setenv("FHELIUM_CACHE_DIR", str(root))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "unused"))
    live = platform_fixture("rtx-a6000")
    live.cost_tables.clear()
    monkeypatch.setattr(Platform, "device_nodes", lambda self: {0: "gpu0"})
    original_local = Platform.local
    monkeypatch.setattr(
        Platform,
        "local",
        classmethod(
            lambda cls, calibrated=True: (
                original_local(calibrated=True)
                if calibrated
                else copy.deepcopy(live)
            )
        ),
    )
    source = (
        live.view("gpu0")
        .replace({"devices.gpu.launch_seconds": 1.25e-6}, source="calibrated")
        .platform
    )
    target = source.view("gpu0")
    source.cost_tables[target.key] = _tables.table_record(target, FAMILIES)
    record = export_calibration(source)
    file = tmp_path / "shared.json"
    file.write_text(json.dumps(record))
    monkeypatch.setenv("FHELIUM_CALIBRATION", str(file))
    configured = Target.local(0)
    assert configured.device.launch_seconds == 1.25e-6
    assert Platform.local().view("gpu0").device.launch_seconds == 1.25e-6
    assert _tables.kernel_families(configured) == FAMILIES
    assert _tables.calibration_status(configured)["calibrated"]
    assert local_target(torch.device("cuda:0")).device.launch_seconds == 1.25e-6
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _tables.warn_uncalibrated(configured, "cuda:0")
    assert not caught
    assert not root.exists()
    assert calibration_directory() == root / "targets"
    assert _tables.cost_directory() == root / "cost"

    alternate = (
        source.view("gpu0")
        .replace({"devices.gpu.launch_seconds": 1.75e-6}, source="calibrated")
        .platform
    )
    import_calibration(export_calibration(alternate), name="cluster")
    assert named_path("cluster") == root / "platforms" / "cluster.json"
    knobs.calibration = "cluster"
    assert local_target(torch.device("cuda:0")).device.launch_seconds == 1.75e-6
    del knobs.calibration

    for field, error in (
        ("build", "build identity"),
        ("device", "device identities"),
    ):
        wrong = copy.deepcopy(record)
        if field == "build":
            wrong["build"] = {"different": "build"}
        else:
            wrong["targets"][target.key]["values"]["identity.name"] = (
                "Other GPU"
            )
        file.write_text(json.dumps(wrong))
        with pytest.raises(ValueError, match=error):
            Target.local(0)
        with pytest.raises(ValueError, match=error):
            Platform.local()

    _tables.save_kernel_families(Target.parse(target.dumps()), FAMILIES)
    record["cost_tables"] = {}
    file.write_text(json.dumps(record))
    configured = Target.local(0)
    assert _tables.kernel_families(configured) == {}
    assert _tables.calibration_status(configured)["calibrated"]
    monkeypatch.setenv("FHELIUM_CACHE_DIR", "off")
    monkeypatch.setattr(
        Path, "home", classmethod(lambda cls: tmp_path / "home")
    )
    assert (
        calibration_directory()
        == tmp_path / "home" / ".cache" / "fhelium" / "targets"
    )
