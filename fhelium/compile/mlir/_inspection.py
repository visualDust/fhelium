"""Resolve MLIR containers and named functions for read-only inspection."""

from __future__ import annotations

from fhelium._mlir import ir

from ._capture import CapturedFunction


def root_operation(value) -> ir.Operation:
    if isinstance(value, CapturedFunction):
        return value.module.operation
    return value if isinstance(value, ir.Operation) else value.operation


def named_function(root: ir.Operation, name: str) -> ir.Operation:
    if (
        root.name == "func.func"
        and ir.StringAttr(root.attributes["sym_name"]).value == name
    ):
        return root
    for region in root.regions:
        for block in region.blocks:
            for view in block.operations:
                operation = view.operation
                if (
                    operation.name == "func.func"
                    and ir.StringAttr(operation.attributes["sym_name"]).value
                    == name
                ):
                    return operation
    raise ValueError(f"MLIR function {name!r} was not found")
