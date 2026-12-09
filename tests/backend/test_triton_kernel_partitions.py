"""Bounded Triton kernels preserve unrolled integer residues."""

from __future__ import annotations

_INTERPRETER = r'''
import sys
import torch
sys.meta_path[:] = [f for f in sys.meta_path if "editable" not in type(f).__module__]
sys.path.insert(0, sys.argv[1])
from fhelium.backend.fusion import FusedRegion, RegionValue
from fhelium.backend.ntt._stages import NttStages
from fhelium.backend.triton._expressions import ExpressionGraph, InputLayout
from fhelium.backend.triton._ntt import _plan_steps
from fhelium.backend.triton._pointwise import PointwisePlan
from fhelium.backend.triton import _pointwise
from fhelium.backend.triton._jit import function

n, groups, terms = 16, 8, 24

def bundle(components=None, domain="ntt", rows=None):
    shape = (*((components,) if components is not None else ()), *((rows,) if rows is not None else ()), 1, n)
    state = {
        "shape": shape,
        "ring_dimension": n,
        "dtype": "torch.int64",
        "device": "cuda:0",
        "polynomial_domain": domain,
        "residue_representation": "montgomery" if domain == "ntt" else "standard",
    }
    if components is not None:
        state["components"] = components
    return state

ct, plain, output = bundle(2), bundle(), bundle(2, "coefficient")

def region(inverse):
    arguments = [RegionValue("polynomial", t) for t in (ct, *((ct,) * groups), *((plain,) * (groups * terms)))]
    parameters, twiddle = RegionValue("parameters", {}), RegionValue("table", plain)
    fused = FusedRegion((*arguments, parameters, twiddle), (), (), "triton-fused", _pointwise.MONTGOMERY_SITES)
    shared = arguments[0]
    results = []
    for g in range(groups):
        value = arguments[1 + g]
        for j in range(terms):
            weight = arguments[1 + groups + g * terms + j]
            (product,) = fused.add("fhelium_rns.multiply_plaintext", (shared, weight, parameters), [("polynomial", ct)], {}).results
            (value,) = fused.add("fhelium_rns.add_standard", (value, product, parameters), [("polynomial", ct)], {}).results
        if inverse:
            (value,) = fused.add("fhelium_ntt.ntt_montgomery_to_coefficient_standard", (value, parameters, twiddle), [("polynomial", output)], {}).results
        results.append(value)
    fused.outputs = tuple(results)
    return fused

q, radix = 97, 1 << 62
k = (-pow(q, -1, radix)) % radix
parameters_data = torch.tensor((2*q, q, 0, k & 0x7fffffff, k >> 31,
                                radix*radix % q, 0, pow(n, -1, q)*radix % q), dtype=torch.int64).reshape(8, 1)
root = pow(5, (q-1)//(2*n), q)
bit_reverse = lambda i: int(f"{i:04b}"[::-1], 2)
twiddle_data = torch.tensor([pow(root, -bit_reverse(i), q)*radix % q for i in range(n)], dtype=torch.int64).reshape(1, n)
generator = torch.Generator().manual_seed(7)
operands = [torch.randint(0, q, (2, 1, n), dtype=torch.int64, generator=generator) for _ in range(1+groups)]
operands += [torch.randint(0, q, (1, n), dtype=torch.int64, generator=generator) for _ in range(groups*terms)]
operands += [parameters_data, twiddle_data]

# Kernels of fewer endpoints, as the fusion plan forms them under the
# Montgomery call-site limit, preserve every output.
expression = ExpressionGraph(region(True))
data_indices, _ = expression.input_indices
data = tuple(operands[i] for i in data_indices)
layouts = tuple(InputLayout(tuple(t.shape), tuple(t.stride()), i <= groups) for i,t in zip(data_indices,data,strict=True))
graph = expression.bind(layouts)
schedules = (NttStages(None, ((0, 4, True),)),) * groups
stores = tuple((value,) for value in graph.outputs)

def plan(parts):
    kernels = [
        {"endpoints": [(i, 0, 4, True, True, True) for i in part], "native": False, "scratch_reads": [], "scratch_writes": [], "elements": n, "loads": 0}
        for part in parts
    ]
    return _plan_steps(graph, schedules, kernels, stores, graph.outputs, 2)

(kernel,) = plan([range(groups)])[4]
outputs = tuple(torch.empty((2,1,n),dtype=torch.int64) for _ in range(groups))
arguments = [*(data[i] for i in kernel.inputs), *outputs]
for _ in range(groups):
    arguments.extend((twiddle_data, *twiddle_data.stride()))
arguments.extend((parameters_data, *parameters_data.stride(), 62, n, 128, *kernel.scalars))
function("endpoint", kernel.source)[(1,1,1)](*arguments, num_warps=4)
steps, writes, required, prior, kernels = plan([range(groups // 2), range(groups // 2, groups)])
bounded = tuple(torch.empty_like(t) for t in outputs)
for part, emitted in zip(steps, kernels, strict=True):
    arguments = [*(data[i] for i in emitted.inputs), *(bounded[e.anchor] for e in part.endpoints)]
    for _ in part.endpoints:
        arguments.extend((twiddle_data, *twiddle_data.stride()))
    arguments.extend((parameters_data, *parameters_data.stride(), 62, n, 128, *emitted.scalars))
    function("endpoint", emitted.source)[(1,1,1)](*arguments, num_warps=4)
assert all(torch.equal(a,b) for a,b in zip(outputs,bounded,strict=True))
# Pointwise partitions retain complete ordered reductions and every output.
expression = ExpressionGraph(region(False))
data_indices, _ = expression.input_indices
data = tuple(operands[i] for i in data_indices)
layouts = tuple(InputLayout(tuple(t.shape), tuple(t.stride()), i <= groups) for i,t in zip(data_indices,data,strict=True))
graph = expression.bind(layouts)
whole = PointwisePlan.build(graph, montgomery_sites=1 << 30)
plans = [whole, PointwisePlan.build(graph)]
assert plans[0].kernel_count == 1 and plans[1].kernel_count > 1

def leaves(plan):
    if plan.parts:
        for part in plan.parts:
            yield from leaves(part)
    else:
        yield plan

results = []
for plan in plans:
    storage = {}
    for part in leaves(plan):
        outputs = tuple(torch.empty(v.shape, dtype=torch.int64) for v in part.materialized)
        arguments = [*(data[i] for i in part.inputs), *outputs, parameters_data, *parameters_data.stride(), 62, 256, *part.scalars]
        part.kernel.function[(1,1,1)](*arguments, num_warps=4)
        storage.update((v.root,t) for v,t in zip(part.materialized,outputs,strict=True))
    results.append(tuple(storage[v.root] for v in graph.outputs))
assert all(torch.equal(a,b) for a,b in zip(*results,strict=True))
print("bounded-kernel residues equal")
'''


def test_bounded_kernels_preserve_unrolled_residues():
    import os

    import pytest

    pytest.importorskip("triton")
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    environment = dict(
        os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""
    )
    result = subprocess.run(
        [sys.executable, "-c", _INTERPRETER, str(root)],
        env=environment,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "bounded-kernel residues equal" in result.stdout
