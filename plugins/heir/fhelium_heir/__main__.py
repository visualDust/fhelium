"""Command line: ``python -m fhelium_heir options|translate``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import sys

import fhelium as fh

from . import heir_options, translate


def _parameters(args: argparse.Namespace):
    if args.parameters_file:
        return fh.CkksParameters.parse(
            json.loads(Path(args.parameters_file).read_text())
        )
    if args.preset:
        return fh.Preset(args.preset)
    return None


def _plan(args: argparse.Namespace):
    if args.bootstrap_profile is None and args.intermediate_weight is None:
        return None
    plan: dict[str, object] = {}
    if args.bootstrap_profile is not None:
        plan["preset"] = args.bootstrap_profile
    if args.intermediate_weight is not None:
        plan["intermediate_weight"] = args.intermediate_weight
    return plan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m fhelium_heir")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("options", "translate"):
        sub = commands.add_parser(name)
        sub.add_argument(
            "--preset",
            help="FHElium preset name, e.g. slots8192-scale40-levels7",
        )
        sub.add_argument(
            "--parameters-file", help="JSON file of CkksParameters.dumps()"
        )
        sub.add_argument(
            "--bootstrap-profile",
            help="profile of fhelium.bootstrap.plan, e.g. 3/38",
        )
        sub.add_argument(
            "--intermediate-weight",
            type=int,
            help="intermediate_weight of fhelium.bootstrap.plan",
        )
        sub.add_argument(
            "--headroom-bits",
            type=float,
            default=20.0,
            help="modulus bits above the scale at HEIR level 0",
        )
        if name == "options":
            sub.add_argument(
                "--output-dir",
                default=".",
                help="directory of the parameter file",
            )
        else:
            sub.add_argument(
                "input", help="generic-form output of heir-opt --mlir-to-ckks"
            )
            sub.add_argument(
                "-o", "--output", help="generated Python file (default: stdout)"
            )
            sub.add_argument(
                "--no-compile",
                action="store_true",
                help="leave the server function undecorated",
            )
    args = parser.parse_args(argv)
    parameters = _parameters(args)
    plan = _plan(args)
    if args.command == "options":
        if parameters is None:
            parser.error("options requires --preset or --parameters-file")
        directory = Path(args.output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "fhelium-params.yaml"
        options = heir_options(
            parameters,
            plan,
            parameter_file=str(path),
            headroom_bits=args.headroom_bits,
        )
        path.write_text(options.parameters)
        print(shlex.join(options.arguments))
        return 0
    text = translate(
        args.input,
        parameters,
        plan=plan,
        headroom_bits=args.headroom_bits,
        compile=not args.no_compile,
        output=args.output,
    )
    if args.output is None:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
