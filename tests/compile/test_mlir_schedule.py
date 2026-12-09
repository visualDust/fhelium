"""Exec functions built from lowered fragments execute through native schedules."""

from array import array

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


def _buffer(storage, sizes, dtype="torch.int32"):
    return f'!exec.buffer<"{storage}", {list(sizes)}, [{sizes[1]}, 1], "{dtype}", "cuda:0">'


def _reduction(independent):
    """Reduce-scatter, a rank-dependent modular step and a gather, with ``independent`` multiplications between them that use neither."""
    group = '!exec.resource<"process-group">'
    x, chunk = _buffer("input", (4, 8)), _buffer("arena", (2, 8))
    rank = _buffer("internal", (1, 1), "torch.int64")
    reduced = _buffer("internal", (2, 8), "torch.int64")
    gathered = _buffer("arena", (4, 8), "torch.int64")
    product = _buffer("internal", (4, 8))
    lines = [
        f'%g = "exec.resource"() {{object = 0 : i64}} : () -> ({group})',
        f'%chunk = "exec.alloc"() : () -> ({chunk})',
        f'"exec.collective"(%g, %0, %chunk) {{kind = "reduce_scatter", options = [], input_count = 1 : i64}} : ({group}, {x}, {chunk}) -> ()',
    ]
    source, kind = "%0", x
    for i in range(independent):
        lines.append(
            f'%p{i} = "exec.call_op"({source}) {{schema = "aten::mul.Tensor", arguments = [#exec.ref<0>, 3 : i64]}} : ({kind}) -> ({product})'
        )
        source, kind = f"%p{i}", product
    lines += [
        f'%r = "exec.group_query"(%g) {{kind = "rank"}} : ({group}) -> (index)',
        f'%rank = "exec.call_op"(%r) {{schema = "aten::full.default", arguments = [[1 : i64, 1 : i64], #exec.ref<0>, #exec.torch<"dtype", "torch.int64">, unit, #exec.torch<"device", "cuda:0">, unit]}} : (index) -> ({rank})',
        f'%reduced = "exec.call_op"(%chunk, %rank) {{schema = "aten::add.Tensor", arguments = [#exec.ref<0>, #exec.ref<1>, 1 : i64]}} : ({chunk}, {rank}) -> ({reduced})',
        f'%gathered = "exec.alloc"() : () -> ({gathered})',
        f'"exec.collective"(%g, %reduced, %gathered) {{kind = "all_gather", options = [], input_count = 1 : i64}} : ({group}, {reduced}, {gathered}) -> ()',
        f'%out = "exec.call_op"(%gathered) {{schema = "aten::mul.Tensor", arguments = [#exec.ref<0>, 2 : i64]}} : ({gathered}) -> ({_buffer("internal", (4, 8), "torch.int64")})',
        f'"func.return"(%out, {source}) : ({_buffer("internal", (4, 8), "torch.int64")}, {kind}) -> ()',
    ]
    body = "\n  ".join(lines)
    results = f'{_buffer("internal", (4, 8), "torch.int64")}, {kind}'
    return f"func.func @f(%0: {x}) -> ({results}) {{\n  {body}\n}}"


def _planned(function):
    """(method, arguments) of each instruction of the planned schedule, decoded from its artifact encoding."""
    _, code, strings, _, _ = function._schedule().code.encode([], [])
    words = array("q", code)

    def value(i):
        tag = words[i]
        if tag == 0:
            return None, i + 1
        if tag == 5:
            items, i = [], i + 2
            for _ in range(words[i - 1]):
                item, i = value(i)
                items.append(item)
            return items, i
        return (strings[words[i + 1]] if tag == 4 else words[i + 1]), i + 2

    result, i = [], 1
    while i < len(words):
        method, count, i = strings[words[i]], words[i + 1], i + 2
        arguments = []
        for _ in range(count):
            item, i = value(i)
            arguments.append(item)
        result.append((method, arguments))
    return result


def test_planning_keeps_collective_order_and_register_definitions():
    """Ranks whose independent work differs issue their collectives in one order, compute waits for a collective only when work uses its result, and an operator reading a host register follows its definition."""

    class Group:
        size = 2

    table = ms.ObjectTable()
    table.index(Group())
    context = ir.Context()
    ms.register_exec_dialects(context)
    orders = []
    with context:
        for independent in (0, 4):
            module = ir.Module.parse(_reduction(independent))
            function = ms.schedule_functions(module, table, names=["f"])["f"]
            planned = _planned(function)
            orders.append(
                [
                    arguments[0]
                    for method, arguments in planned
                    if method == "collective"
                ]
            )
            methods = [
                (method, arguments[0] if arguments else None)
                for method, arguments in planned
            ]
            assert methods.index(("group_query", "rank")) < methods.index(
                ("call_op", "aten::full.default")
            )
            scattered = methods.index(("collective", "reduce_scatter"))
            waited = next(
                i
                for i in range(scattered, len(methods))
                if methods[i][0] == "wait"
                and planned[i][1][0] == planned[scattered + 1][1][0]
            )
            assert methods[waited + 1] == ("call_op", "aten::add.Tensor")
    assert orders[0] == orders[1] == ["reduce_scatter", "all_gather"]
