"""Device cost tables for kernel families and collective transports.

A named platform carries its exported table. Other Targets load local calibration indexed by device identity and native build identity. Without a table, family coefficients are one and prediction uses the generic roofline model. Calibrated operation-error margins control whether price-based choices may increase memory.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..target import Target, calibration_directory

FORMAT = "fhelium-cost-table-1"


def build_identity() -> dict[str, str]:
    """The identity of the running FHElium build that local cost tables are keyed by."""
    from fhelium.native.artifact import native_identity

    return native_identity()


def cost_directory() -> Path:
    """The local cost-table directory: ``cost`` next to the Target calibration directory (``knobs.cache_dir / "cost"``, or ``~/.cache/fhelium/cost`` with persistence disabled)."""
    return calibration_directory().parent / "cost"


def table_path(target: Any) -> Path:
    """The local cost-table path of ``target`` for the running build."""
    digest = hashlib.sha256(
        json.dumps(build_identity(), sort_keys=True).encode()
    ).hexdigest()[:16]
    return cost_directory() / f"{target.key}-{digest}.json"


def cost_table(target: Any) -> dict[str, Any] | None:
    """The supplied platform table, or the local table for the running build."""
    if isinstance(target, str):
        target = Target.parse(target)
    platform = target._platform
    if platform is not None and target.key in platform.cost_tables:
        return platform.cost_tables[target.key]
    path = table_path(target)
    return json.loads(path.read_text()) if path.is_file() else None


def kernel_families(target: Any) -> dict[str, dict[str, Any]]:
    """Calibrated family coefficients; missing families use unit roofline factors."""
    return dict((cost_table(target) or {}).get("kernel_families", {}))


def collective_transports(target: Any) -> dict[str, Any]:
    """Observed NCCL transports and their implementation rate limits."""
    return dict((cost_table(target) or {}).get("collective_transports", {}))


def operation_uncertainty(target: Any) -> dict[str, float]:
    """Measured error margins for key-layout and conversion prices."""
    return dict((cost_table(target) or {}).get("operation_uncertainty", {}))


def calibration_status(target: Any) -> dict[str, Any]:
    """Whether cost data is available and the build that produced that data."""
    record = cost_table(target)
    return {
        "calibrated": record is not None,
        "build": record["build"] if record is not None else None,
    }


class UncalibratedWarning(UserWarning):
    """Compilation or prediction uses uncalibrated hardware prices."""


_warned_devices: set[str] = set()


def warn_uncalibrated(target: Any, device: object) -> None:
    """Prompt for calibration once per process and device."""
    if cost_table(target) is not None or str(device) in _warned_devices:
        return
    _warned_devices.add(str(device))
    warnings.warn(
        f"{device} ({target.identity.name}) needs calibration. "
        "Run fhelium platform calibrate (may take a few minutes).\n"
        "If you have a calibration file, run fhelium platform import <file>.",
        UncalibratedWarning,
        stacklevel=3,
    )


def cost_identity(target: Any) -> str:
    """The identity of the cost data that prices decisions on ``target``: a hash of its kernel-family factors, operation uncertainties and collective transport choices and limits."""
    if isinstance(target, str):
        target = Target.parse(target)
    data = {
        "kernel_families": kernel_families(target),
        "operation_uncertainty": operation_uncertainty(target),
        "collective_transports": collective_transports(target),
        "calibration": calibration_status(target),
    }
    return hashlib.sha256(
        json.dumps(data, sort_keys=True).encode()
    ).hexdigest()[:16]


def table_record(
    target: Any,
    families: Mapping[str, Mapping[str, Any]],
    *,
    transports: Mapping[str, Any] | None = None,
    uncertainty: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """The cost-table record of fitted ``families`` on ``target`` for the running build."""
    return {
        "format": FORMAT,
        **(
            {"collective_transports": dict(transports)}
            if transports is not None
            else {}
        ),
        **(
            {"operation_uncertainty": dict(uncertainty)}
            if uncertainty is not None
            else {}
        ),
        "target": dataclasses.asdict(target.identity),
        "build": build_identity(),
        "kernel_families": {
            name: (
                {"overhead_seconds": float(f"{value['overhead_seconds']:.4g}")}
                if name.startswith("copy.")
                else {
                    "overhead_seconds": float(
                        f"{value['overhead_seconds']:.4g}"
                    ),
                    "efficiency": float(f"{value['efficiency']:.4g}"),
                    "rate_limit": float(f"{value['rate_limit']:.4g}")
                    if value["rate_limit"] is not None
                    else None,
                }
                if name.startswith("collective.")
                else {
                    "compute": round(float(value["compute"]), 4),
                    "memory": round(float(value["memory"]), 4),
                    "inflight_bytes": float(f"{value['inflight_bytes']:.4g}"),
                    "floor_seconds": float(f"{value['floor_seconds']:.4g}"),
                }
            )
            for name, value in sorted(families.items())
        },
    }


def save_kernel_families(
    target: Any,
    families: Mapping[str, Mapping[str, Any]],
    *,
    transports: Mapping[str, Any] | None = None,
    uncertainty: Mapping[str, float] | None = None,
) -> Path:
    """Store fitted ``families`` as the local cost table of ``target`` for the running build."""
    if isinstance(target, str):
        target = Target.parse(target)
    path = table_path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}")
    temporary.write_text(
        json.dumps(
            table_record(
                target,
                families,
                transports=collective_transports(target)
                if transports is None
                else transports,
                uncertainty=operation_uncertainty(target)
                if uncertainty is None
                else uncertainty,
            ),
            indent=1,
        )
    )
    temporary.replace(path)
    return path
