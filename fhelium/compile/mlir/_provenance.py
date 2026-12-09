"""Source operations and direct kernel launches of a linked program."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any, cast

from fhelium._mlir import ir


def program_operations(
    function: ir.Operation,
) -> Iterator[tuple[ir.Operation, tuple[str, ...]]]:
    """Yield linked operations, expanding ``func.call`` bodies in call order, each with the locations of the calls it was expanded from."""
    module = cast(ir.Operation, function.parent)
    functions = {
        ir.StringAttr(op.attributes["sym_name"]).value: op.operation
        for op in module.regions[0].blocks[0].operations
        if op.operation.name == "func.func"
    }

    def walk(body, calls):
        for view in body.regions[0].blocks[0].operations:
            op = view.operation
            if op.name == "func.call":
                callee = ir.FlatSymbolRefAttr(op.attributes["callee"]).value
                yield from walk(functions[callee], (*calls, str(op.location)))
            elif op.name not in {
                "func.return",
                "fhelium_ckks.material",
                "fhelium_rns.table",
                "fhelium_rns.alias",
            }:
                yield op, calls

    yield from walk(function, ())


def leaf_locations(location: ir.Location) -> list[str]:
    """The locations that ``location`` fuses (``rewriter.getFusedLoc`` of the operations a rewrite replaced), or ``location`` itself."""
    if isinstance(location, ir.FusedLoc):
        return [
            leaf
            for inner in location.locations
            for leaf in leaf_locations(cast(ir.Location, inner))
        ]
    return [str(location)]


def source_entries(function: ir.Operation) -> list[dict[str, Any]]:
    """Program entries and their ordered source members with the source locations of each member, with the locations of the calls, such as bootstraps, that an entry was expanded from. A member that a rewrite formed from several operations has the locations of all of them."""
    entries = []
    for op, calls in program_operations(function):
        members = (
            [
                inner.operation
                for inner in op.regions[0].blocks[0].operations
                if inner.operation.name != "fhelium_rns.yield"
            ]
            if op.name == "fhelium_rns.fused"
            else [op]
        )
        entry = {
            "op": op.name,
            "members": [
                {
                    "op": member.name,
                    "locations": leaf_locations(member.location),
                }
                for member in members
            ],
        }
        if "implementation" in op.attributes:
            entry["implementation"] = ir.StringAttr(
                op.attributes["implementation"]
            ).value
        if calls:
            entry["calls"] = list(calls)
        if op.name == "fhelium_ckks.call":
            entry["callee"] = ir.StringAttr(op.attributes["callee"]).value
        entries.append(entry)
    return entries


def kernel_provenance(
    entries: list[dict[str, Any]], program: Sequence[Any]
) -> dict[str, Any]:
    """Join each direct launch's device symbol to its program entry and ordinal.

    A shared kernel has one use record for each launch site. Native operators
    recorded as calls retain their entry's source members; their internal
    device launches are observed by a profiler rather than during linking.
    """
    kernels: dict[str, list[dict[str, int]]] = {}
    callees: dict[str, Any] = {}
    for index, (fragment, _, _) in enumerate(program):
        builder = getattr(fragment, "builder", None)
        if builder is None:
            callees[fragment.symbol] = fragment.kernel_provenance
            continue
        for launch, (kernel, signature) in enumerate(builder.launches):
            name = kernel.record(*signature).name
            kernels.setdefault(name, []).append(
                {"entry": index, "launch": launch}
            )
    return {"entries": entries, "kernels": kernels, "callees": callees}
