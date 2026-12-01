"""Exec functions built from lowered fragments execute through native schedules."""

import pytest
import torch

from fhelium._mlir import ir
from fhelium.backend.lowering import compile_fragment
from fhelium.backend import schedule as ms


def test_instantiated_fragments_and_calls_match_torch():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    a = torch.arange(12, dtype=torch.int64, device="cuda").view(3, 4)
    b = torch.full((3, 4), 5, dtype=torch.int64, device="cuda")
    fragment = compile_fragment(
        lambda builder, values: (torch.ops.aten.mul.Tensor(*values),), (a, b)
    )
    table = ms.ObjectTable()
    context = ir.Context()
    ms.register_exec_dialects(context)
    with context:
        module = ir.Module.parse(fragment.to_mlir(table, "mul"))
        buffer = (
            '!exec.buffer<"input", [3, 4], [4, 1], "torch.int64", "cuda:0">'
        )
        # inner(x, y) = (x * y) * x; outer(x, y) = inner(x, y) * y
        ms.instantiate(
            module,
            "inner",
            [buffer, buffer],
            ["mul"],
            [0, 2, 0, 1, 1, 2, 0, 2, 2, 0, 1, 3],
            [3],
        )
        ms.instantiate(
            module,
            "outer",
            [buffer, buffer],
            ["mul"],
            [-1, 2, 0, 1, 1, 2, 0, 2, 2, 1, 1, 3],
            [3],
            callees=["inner"],
        )
        functions = ms.schedule_functions(module, table, names=["outer"])
    expected = a * b * a * b
    outer = functions["outer"]
    for function in (
        outer,
        outer.graphed(),
        outer.graphed("auto", adaptive=True),
    ):
        for _ in range(3):
            (result,) = function(a, b)
            assert isinstance(result, torch.Tensor)
            assert torch.equal(result, expected)


def test_fragment_recorded_in_inference_mode_keeps_conversions():
    """``Tensor.to`` and ``Tensor.contiguous`` recorded under inference mode run as recorded."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    with torch.inference_mode():
        a = torch.arange(12, dtype=torch.int32, device="cuda").view(3, 4).t()
        fragment = compile_fragment(
            lambda builder, values: (
                values[0].contiguous().to(torch.int64) * 2**31,
            ),
            (a,),
        )
        (result,) = fragment.function(a)
    assert torch.equal(result, a.to(torch.int64) * 2**31)
