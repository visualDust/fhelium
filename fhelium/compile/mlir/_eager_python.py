"""Emit editable Eager Python from a CKKS MLIR function."""

from __future__ import annotations

import keyword
from typing import Any

from fhelium._mlir import ir

from ._capture import CapturedFunction
from ._eager_calls import eager_call
from ._inspection import named_function, root_operation
from ._ir import value_state


def _tuple(values):
    return f"({', '.join(values)},)" if values else "()"


def _outputs(structure, returned):
    if isinstance(structure, int):
        return returned[structure]
    contents = [_outputs(item, returned) for item in structure]
    return (
        "[" + ", ".join(contents) + "]"
        if isinstance(structure, list)
        else _tuple(contents)
    )


class _Emitter:
    def __init__(self):
        self.index = 0
        self.needs_copy = False
        self.materials: dict[str, str] = {}

    def body(self, function, arguments):
        if len(function.regions[0].blocks) != 1:
            raise ValueError("Eager Python requires a single-block func.func")
        block = function.regions[0].blocks[0]
        names = dict(zip(block.arguments, arguments, strict=True))
        lines = []
        for view in block.operations:
            op = view.operation
            operands = [names[value] for value in op.operands]
            if op.name == "func.return":
                return lines, operands
            if op.regions:
                raise ValueError(
                    f"Eager Python does not support operation {op.name!r} with regions"
                )
            results = [
                f"v{self.index + offset}" for offset in range(len(op.results))
            ]
            self.index += len(results)
            if op.name == "fhelium_ckks.material":
                symbol = op.attributes["symbol"].value
                kind = value_state(op.results[0].type).kind
                self.materials[symbol] = kind or str(op.results[0].type)
                lines.append(f"{results[0]} = materials[{symbol!r}]")
            elif op.name.startswith("fhelium_ckks."):
                call = eager_call(op)
                self.needs_copy |= call.method == "reinterpret_scale"
                lines.extend(call.statements(results, operands))
            else:
                raise ValueError(
                    f"Eager Python does not support operation {op.name!r}; emit after CKKS lowering and before RNS/NTT lowering"
                )
            names.update(zip(op.results, results, strict=True))
        raise ValueError("Eager Python requires func.return")


def emit_eager_python(
    value: Any,
    *,
    entry_point: str = "generated_eager",
    function: str | None = None,
) -> str:
    """Return Python source for the selected CKKS function.

    ``value`` is a CapturedFunction, Module or Operation. The generated function takes ``engine``, its IR arguments in order, and keyword-only ``materials``. CapturedFunction inputs preserve the captured Python result structure; bare MLIR functions return a tuple of IR results. Outlined preparation runs when its output materials are absent. Unsupported operations raise ValueError with the operation name.
    """

    if not entry_point.isidentifier() or keyword.iskeyword(entry_point):
        raise ValueError("entry_point must be a Python identifier")
    root = root_operation(value)
    selected = function or (
        value.name if isinstance(value, CapturedFunction) else "entry"
    )
    target = (
        root
        if root.name == "func.func" and function is None
        else named_function(root, selected)
    )
    arguments = [
        f"arg{index}"
        for index in range(len(target.regions[0].blocks[0].arguments))
    ]
    emitter = _Emitter()
    body = []
    if "fhelium_ckks.preparation" in target.attributes:
        preparation = named_function(
            root,
            ir.FlatSymbolRefAttr(
                target.attributes["fhelium_ckks.preparation"]
            ).value,
        )
        prepared_lines, prepared = emitter.body(preparation, [])
        symbols = tuple(f"prepared_{index}" for index in range(len(prepared)))
        body += [
            "materials = dict(materials)",
            f"if not all(symbol in materials for symbol in {symbols!r}):",
        ]
        body += [f"    {line}" for line in prepared_lines]
        body += [
            f"    materials[{symbol!r}] = {name}"
            for symbol, name in zip(symbols, prepared, strict=True)
        ]
    entry_lines, returned = emitter.body(target, arguments)
    body += entry_lines
    result = (
        _outputs(value.outputs, returned)
        if isinstance(value, CapturedFunction) and selected == value.name
        else _tuple(returned)
    )
    body.append(f"return {result}")
    parameters = ", ".join(["engine", *arguments, "*", "materials"])
    lines = [f"def {entry_point}({parameters}):"]
    if emitter.needs_copy:
        lines.append("    import copy")
    for symbol, kind in emitter.materials.items():
        lines.append(f"    # Material {symbol!r}: {kind.replace(chr(10), ' ')}")
    lines.extend(f"    {line}" for line in body)
    return "\n".join(lines) + "\n"
