"""Portable calibration records and locally named platforms."""

from __future__ import annotations

import copy
import dataclasses
import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import Target, calibration_directory, save_calibration

if TYPE_CHECKING:
    from . import Platform

FORMAT = "fhelium-calibration-1"


def named_directory() -> Path:
    return calibration_directory().parent / "platforms"


def named_path(name: str) -> Path:
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("platform name must be a single file name")
    return named_directory() / f"{name}.json"


def load_named(name: str) -> dict[str, Any]:
    """Read one locally named calibration record."""
    return json.loads(named_path(name).read_text())


def export_calibration(platform: Any = None) -> dict[str, Any]:
    """Combine the machine graph, Target values and their cost tables."""
    from . import Platform
    from ..cost._tables import build_identity, cost_table

    platform = Platform.local() if platform is None else platform
    if isinstance(platform, str):
        platform = Platform.parse(platform)
    targets = {}
    tables = {}
    for node in platform.nodes:
        if platform.instance(node).get("compute", {}).get("class") != "gpu":
            continue
        target = platform.view(node)
        targets[target.key] = target.dumps()
        table = cost_table(target)
        if table is not None:
            tables[target.key] = table
    graph = platform.dumps()
    graph.pop("cost_tables")
    return {
        "format": FORMAT,
        "build": build_identity(),
        "platform": graph,
        "targets": targets,
        "cost_tables": tables,
    }


def _checked_targets(
    record: Mapping[str, Any], platform: Platform
) -> dict[str, Target]:
    """Check the device and build identities shared by import and configured data."""
    from ..cost._tables import build_identity

    local = {
        target.key: target
        for node in platform.nodes
        if platform.instance(node).get("compute", {}).get("class") == "gpu"
        for target in (platform.view(node),)
    }
    targets = {
        target.key: target
        for values in record["targets"].values()
        for target in (Target.parse(values),)
    }
    if {
        key: dataclasses.asdict(target.identity)
        for key, target in targets.items()
    } != {
        key: dataclasses.asdict(target.identity)
        for key, target in local.items()
    }:
        raise ValueError(
            "calibration device identities do not match this machine"
        )
    build = build_identity()
    if record["build"] != build or any(
        table["build"] != build for table in record["cost_tables"].values()
    ):
        raise ValueError(
            "calibration build identity does not match this installation"
        )
    return targets


def configured_platform() -> Platform | None:
    """Apply the configured record to discovered local resources without installing it."""
    from fhelium import knobs
    from . import Platform

    source = knobs.calibration
    if source is None:
        return None
    path = Path(source).expanduser()
    record = (
        json.loads(path.read_text())
        if path.is_file() or path.is_absolute() or len(path.parts) > 1
        else load_named(str(source))
    )
    if record["format"] != FORMAT:
        raise ValueError(f"unsupported calibration format {record['format']!r}")
    platform = Platform.local(calibrated=False)
    targets = _checked_targets(record, platform)
    for node in platform.nodes:
        if platform.instance(node).get("compute", {}).get("class") != "gpu":
            continue
        view = platform.view(node)
        changes = {
            path: value
            for path, (value, source) in targets[view.key].flat().items()
            if source in ("calibrated", "class")
        }
        platform = view.replace(changes, source="calibrated").platform
    platform._load_calibration(Platform.parse(record["platform"]))
    platform.cost_tables = copy.deepcopy(record["cost_tables"])
    # Selecting a record declares the calibration source, including unit
    # coefficients for a device whose record contains no fitted families.
    for key in targets:
        platform.cost_tables.setdefault(key, {"build": record["build"]})
    return platform


def import_calibration(
    record: Mapping[str, Any], *, name: str | None = None
) -> Path:
    """Install matching local calibration, or save an exported platform for what-if analysis.

    Local installation checks the device identities and native build before writing. Named records include the exporting build and the complete platform for prediction on another machine.
    """
    from . import Platform
    from ..cost._tables import table_path

    if record["format"] != FORMAT:
        raise ValueError(f"unsupported calibration format {record['format']!r}")
    if name is not None:
        path = named_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=2) + "\n")
        return path

    targets = _checked_targets(record, Platform.local(calibrated=False))
    for key, target in targets.items():
        save_calibration(
            key,
            {
                "values": {
                    path: value
                    for path, (value, source) in target.flat().items()
                    if source in ("calibrated", "class")
                }
            },
        )
    for key, target in targets.items():
        path = table_path(target)
        table = record["cost_tables"].get(key)
        if table is None:
            path.unlink(missing_ok=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(table, indent=1) + "\n")
    path = calibration_directory() / "platform.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record["platform"], indent=2) + "\n")
    return path
