"""``fhelium platform``: inspect and calibrate machine models."""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path
from typing import Any

import click
from rich.console import Console
from rich.table import Table

console = Console()


@click.group(name="platform")
def platform_group() -> None:
    """Inspect and calibrate machine components, topology and transfer routes.

    Calibrate this machine with `fhelium platform calibrate`.
    Install exported data with `fhelium platform import calibration.json`.
    In clusters, containers, CI or a read-only home, use
    FHELIUM_CALIBRATION=/shared/calibration.json (or an imported name),
    or assign fhelium.knobs.calibration in Python to override the environment.
    FHELIUM_CACHE_DIR sets the root of targets/, cost/ and platforms/;
    off disables compile-cache persistence and leaves calibration at
    ~/.cache/fhelium.
    """


@platform_group.command(name="calibrate")
@click.option(
    "--devices",
    default=None,
    help="Comma-separated PCI bus IDs or NVML indices; all visible GPUs by default.",
)
@click.option(
    "--all-routes",
    is_flag=True,
    help="Measure every selected route instead of one representative per path class.",
)
@click.option(
    "--rounds", type=click.IntRange(min=1), default=2, show_default=True
)
@click.option(
    "--threads",
    type=click.IntRange(min=1),
    default=None,
    help="CPU threads per NUMA node, restricted to current affinity.",
)
@click.option(
    "--output",
    type=click.Path(dir_okay=False),
    default="platform.json",
    show_default=True,
)
@click.option(
    "--report",
    type=click.Path(dir_okay=False),
    default=None,
    help="Raw samples and held-out errors; defaults to OUTPUT.report.json.",
)
@click.option(
    "--no-store",
    is_flag=True,
    help="Write the output and report without updating the local calibration cache.",
)
def platform_calibrate(
    devices: str | None,
    all_routes: bool,
    rounds: int,
    threads: int | None,
    output: str,
    report: str | None,
    no_store: bool,
) -> None:
    """Calibrate hardware and operation prices, saving each completed stage."""
    import torch
    from fhelium.compile.target.calibrate import calibrate_platform
    from fhelium.native.runtime import query_machine

    selected = devices.split(",") if devices is not None else None
    if selected is not None and torch.version.hip is None:

        def identity(value: str) -> int | tuple[int, ...]:
            return (
                tuple(
                    int(part, 16) for part in value.replace(".", ":").split(":")
                )
                if ":" in value
                else int(value)
            )

        inventory = query_machine(runtime_devices=False)["physical_devices"]
        identities = {
            identity(value): entry["uuid"]
            for entry in inventory
            for value in (str(entry["physical_index"]), entry["pci_bus_id"])
        }
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(
            identities[identity(value)] for value in selected
        )

    from fhelium.compile.cost._tables import UncalibratedWarning

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UncalibratedWarning)
        platform = calibrate_platform(
            output=output,
            report_path=report,
            devices=selected,
            all_routes=all_routes,
            rounds=rounds,
            threads=threads,
            store=not no_store,
            log=lambda step: console.print(f"[dim]{step}[/dim]"),
        )
    _show(platform)


@platform_group.command(name="show")
@click.option(
    "--name",
    default=None,
    help="Show a locally named platform instead of the local machine.",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    help="Print the platform JSON dictionary.",
)
def platform_show(name: str | None, as_json: bool) -> None:
    """Show components, instances, physical segments and routes with field sources."""
    from fhelium.compile.target import Platform

    platform = Platform.parse(name) if name else Platform.local()
    if as_json:
        click.echo(json.dumps(platform.dumps(), indent=2))
    else:
        _show(platform)


@platform_group.command(name="export")
@click.argument("file", type=click.Path(dir_okay=False, path_type=Path))
def platform_export(file: Path) -> None:
    """Export local Target, Platform and cost-table calibration to FILE."""
    from fhelium.compile.target._calibration import export_calibration

    file.write_text(json.dumps(export_calibration(), indent=2) + "\n")
    click.echo(str(file))


@platform_group.command(name="import")
@click.argument(
    "file", type=click.Path(exists=True, dir_okay=False, path_type=Path)
)
@click.option(
    "--name",
    help="Keep a named platform for what-if analysis instead of installing local calibration.",
)
def platform_import(file: Path, name: str | None) -> None:
    """Import FILE, replacing local calibration after device and build checks."""
    from fhelium.compile.target._calibration import import_calibration

    try:
        path = import_calibration(json.loads(file.read_text()), name=name)
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    click.echo(str(path))


@platform_group.command(name="list")
def platform_list() -> None:
    """List installed local calibration and named platforms."""
    from fhelium.compile.target import calibration_directory
    from fhelium.compile.target._calibration import named_directory
    from fhelium.compile.cost._tables import cost_directory

    for kind, directory in (
        ("target", calibration_directory()),
        ("cost", cost_directory()),
        ("named", named_directory()),
    ):
        for path in sorted(directory.glob("*.json")):
            click.echo(f"{kind}\t{path.stem}\t{path}")


def _show(platform: Any) -> None:
    from fhelium.compile.target._platform import _leaves

    for title, collection in (
        ("Components", "components"),
        ("Nodes", "nodes"),
        ("Physical segments", "links"),
        ("Routes", "routes"),
    ):
        table = Table(title=title, expand=False)
        table.add_column("name", style="cyan")
        table.add_column("field")
        table.add_column("value (source)")
        for name, fields in getattr(platform, collection).items():
            for path, value in _leaves(fields).items():
                if collection == "components" and not path.startswith(
                    (
                        "identity.",
                        "compute.class",
                        "compute.capabilities.",
                        "compute.gpu.multiprocessors",
                        "compute.gpu.clock_hz",
                        "compute.gpu.sustained_clock_hz",
                        "memories.",
                        "ports.",
                    )
                ):
                    continue
                source = platform.sources.get(
                    f"{collection}.{name}.{path}", "nominal"
                )
                table.add_row(name, path, f"{_format(path, value)} ({source})")
        console.print(table)


def _format(path: str, value: object) -> str:
    if value is None:
        return "unknown"
    if isinstance(value, (list, dict)):
        return json.dumps(value, separators=(",", ":"))
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if (
            "bandwidth" in path
            or path.startswith("capacity.")
            or path.endswith(".rate")
        ):
            return f"{value / 1e9:,.3f} GB/s"
        if path.endswith("seconds"):
            return f"{value * 1e6:,.3f} µs"
        if path.endswith("hz"):
            return f"{value / 1e6:,.1f} MHz"
        if path.endswith("bytes"):
            return f"{value / 2**20:,.2f} MiB"
        if "modmul" in path:
            return f"{value / 1e9:,.3f} G/s"
    return str(value)
