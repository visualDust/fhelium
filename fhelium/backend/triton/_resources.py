"""Static resources of generated kernels, computed by the C++ fusion model (``fhelium/fusion.h``).

The same functions bound region partitioning in the compiler, so generated kernels and partitioning agree on the kernels of a region, their Montgomery call sites, coefficient loads, program size and warps. :data:`CAPABILITY` is the Triton code generator's capability declaration.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING

from fhelium._mlir._mlir_libs import _fhelium_cost

from ._expressions import Expr

if TYPE_CHECKING:
    import torch

    from fhelium.backend.fusion import FusedRegion, RegionOperation

CAPABILITY = _fhelium_cost.TRITON_CAPABILITY
MONTGOMERY_SITES: int = CAPABILITY["montgomery_sites"]

radix2_elements = _fhelium_cost.radix2_elements
radix2_program = _fhelium_cost.radix2_program
round_bits = _fhelium_cost.round_bits


def radix2_geometry(
    n: int, start: int, end: int, elements: int
) -> tuple[int, int]:
    """Return (programs, lanes) of the radix-2 stage interval ``[start, end)``."""
    return _fhelium_cost.radix2_geometry(n, end - start, elements)


def radix2_warps(
    n: int, start: int, end: int, elements: int, bits: int, loads: int
) -> int:
    """Return the warps of one program of the radix-2 stage interval ``[start, end)``."""
    return _fhelium_cost.radix2_warps(n, end - start, elements, bits, loads)


_OPS = {
    name: index
    for index, name in enumerate(
        (
            "input",
            "indexed_input",
            "table_input",
            "seeded",
            "gather",
            "compact",
            "loop",
            "carry",
            "select",
            "anchor",
            "multiply",
            "to_montgomery",
            "from_montgomery",
            "add_lazy",
            "add",
            "subtract",
            "negate",
        )
    )
}


class Nodes:
    """Expression nodes in the C++ form; equal expressions are one node."""

    def __init__(self) -> None:
        self.nodes: list[tuple[int, list[int], list[int]]] = []
        self._ids: dict[Expr, int] = {}
        self._objects: dict[int, int] = {}

    def __call__(self, expr: Expr) -> int:
        number = self._objects.get(id(expr))
        if number is not None:
            return number
        number = self._ids.get(expr)
        if number is None:
            args = [self(a) for a in expr.args]
            number = len(self.nodes)
            self.nodes.append(
                (_OPS[expr.op], args, [int(d) for d in expr.data])
            )
            self._ids[expr] = number
        self._objects[id(expr)] = number
        return number

    def roots(self, expressions: Iterable[Expr]) -> list[int]:
        return [self(e) for e in expressions]


def pointwise_sites(expressions: Iterable[Expr]) -> int:
    """Montgomery call sites of a pointwise kernel evaluating ``expressions``."""
    nodes = Nodes()
    roots = nodes.roots(expressions)
    return _fhelium_cost.fusion_pointwise(nodes.nodes, roots)[0]


def region_plan(
    region: FusedRegion,
    tensors: Sequence[torch.Tensor],
    itemsize: int,
    max_endpoints: int | None = None,
    ntt_backends: Mapping[RegionOperation, str] | None = None,
) -> tuple[str, list[dict], list[list[int]]]:
    """(error, kernels, stores) of the generated kernels of ``region`` with input Tensors ``tensors`` (``fhelium/fusion_plan.h``).

    Values are numbered inputs first, then operation results; ``stores`` lists the roots (operation ordinals) that the epilogue of every transform stores. ``ntt_backends`` gives the NTT algorithm of transforms whose attributes do not select it.
    """
    backends = ntt_backends or {}
    number: dict[int, int] = {}
    values: list[tuple[int, list[int], int, int]] = []
    for value, tensor in zip(region.inputs, tensors, strict=True):
        shape = tuple(tensor.shape)
        if len(shape) == 1:
            shape = (1, *shape)
        axis = value.component_axis
        number[id(value)] = len(values)
        values.append(
            (
                shape[0] if axis else 0,
                list(shape[1:-2] if axis else shape[:-2]),
                shape[-2],
                shape[-1],
            )
        )
    operations = []
    for operation in region.operations:
        results = []
        for result in operation.results:
            number[id(result)] = len(values)
            results.append(len(values))
            values.append((0, [], 0, 0))
        operations.append(
            (
                operation.name,
                {
                    k: v
                    for k, v in operation.attributes.items()
                    if isinstance(v, (str, int, tuple))
                },
                [number[id(v)] for v in operation.operands],
                results,
                backends.get(
                    operation, str(operation.attributes.get("ntt_backend", ""))
                ),
            )
        )
    return _fhelium_cost.fusion_plan(
        values,
        list(range(len(region.inputs))),
        operations,
        [number[id(v)] for v in region.outputs],
        itemsize,
        max_endpoints or 0,
        region.montgomery_sites,
    )
