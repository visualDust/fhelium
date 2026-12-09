"""`fhelium-fuse-rns` places operations left alone only where their dataflow allows."""

from __future__ import annotations

import pytest
import torch

from fhelium import Preset
from fhelium._mlir import ir
from fhelium._mlir._mlir_libs import _fhelium_cost
from fhelium._mlir.passmanager import PassManager
from fhelium.compile.cost import CostModel
from fhelium.compile.cost._tables import operation_uncertainty
from fhelium.compile.mlir._ir import (
    chain_attribute,
    primes_attribute,
    ciphertext_type,
    plaintext_type,
    create_context,
)
from fhelium.compile.mlir._link import register_backend
from fhelium.compile.mlir._provider import _ntt_policy, providing
from fhelium.compile.target import Target
from fhelium.eager import Engine


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_operation_left_alone_joins_a_region_only_ahead_of_its_readers():
    engine = Engine(Preset.slots8192_scale40_levels7, rng_seed=0)
    parameters, target = engine.parameters, Target.local()
    context = create_context()
    register_backend(context)
    with context, ir.Location.unknown():
        attributes = (
            f"fhelium_ckks.primes = {primes_attribute(context, parameters)}, "
            f"fhelium_ckks.chain = {chain_attribute(context, parameters)}"
        )
        t = str(
            ciphertext_type(
                context,
                prime_ids=parameters.chain[-1],
                scale=parameters.chain.scales[-1],
            )
        )
        primes = ", ".join(map(str, parameters.chain[-1]))
        table = "!fhelium_rns.table"
        # %s reads %x like the region {%a, %b} but its reader %c precedes the
        # region; %u reads %x and %c and its only reader is the return.
        module = ir.Module.parse(f"""
            module attributes {{{attributes}}} {{
            func.func @entry(%x: {t}) -> ({t}, {t}) {{
              %t = fhelium_rns.table {{kind = "rns_parameters", prime_ids = array<i64: {primes}>}}
              %g = fhelium_rns.table {{kind = "galois", step = 1 : i64}}
              %s = "fhelium_rns.add_standard"(%x, %x, %t) : ({t}, {t}, {table}) -> {t}
              %c = "fhelium_rns.coefficient_automorphism"(%s, %t, %g) : ({t}, {table}, {table}) -> {t}
              %a = "fhelium_rns.add_standard"(%x, %c, %t) : ({t}, {t}, {table}) -> {t}
              %b = "fhelium_rns.add_standard"(%a, %c, %t) : ({t}, {t}, {table}) -> {t}
              %u = "fhelium_rns.subtract_standard"(%x, %c, %t) : ({t}, {t}, {table}) -> {t}
              return %b, %u : {t}, {t}
            }}
            }}
        """)
        estimator = _fhelium_cost.cached_provider(
            lambda module: None,
            CostModel(target).prices,
            operation_uncertainty(target),
            engine.dtype.itemsize,
            parameters.ring.sigma,
            _ntt_policy(torch.device("cuda"), parameters.ring.N),
            "test",
        )
        with providing(context, estimator):
            PassManager.parse(
                "builtin.module(func.func(fhelium-fuse-rns))"
            ).run(module.operation)
    body = module.body.operations[0].regions[0].blocks[0].operations
    top = [op.name for op in body if op.name != "fhelium_rns.table"]
    assert top == [
        "fhelium_rns.add_standard",
        "fhelium_rns.coefficient_automorphism",
        "fhelium_rns.fused",
        "func.return",
    ]
    fused = body[len(body) - 2]
    assert [op.name for op in fused.regions[0].blocks[0].operations] == [
        "fhelium_rns.add_standard",
        "fhelium_rns.add_standard",
        "fhelium_rns.subtract_standard",
        "fhelium_rns.yield",
    ]


@pytest.mark.parametrize("shared", ["parameters", "material", "data"])
def test_only_shared_data_connects_independent_operations(shared):
    engine = Engine(Preset.slots8192_scale40_levels7, rng_seed=0)
    parameters = engine.parameters
    context = create_context()
    register_backend(context)
    with context, ir.Location.unknown():
        attributes = (
            f"fhelium_ckks.primes = {primes_attribute(context, parameters)}, "
            f"fhelium_ckks.chain = {chain_attribute(context, parameters)}"
        )
        t = str(
            ciphertext_type(
                context,
                prime_ids=parameters.chain[-1],
                scale=parameters.chain.scales[-1],
            )
        )
        primes = ", ".join(map(str, parameters.chain[-1]))
        rhs = {"parameters": "%y", "material": "%c", "data": "%x"}[shared]
        first = "%c" if shared == "material" else "%x"
        module = ir.Module.parse(f"""
            module attributes {{{attributes}}} {{
            func.func @entry(%x: {t}, %y: {t}) -> ({t}, {t}) {{
              %t = fhelium_rns.table {{kind = "rns_parameters", prime_ids = array<i64: {primes}>}}
              %c = fhelium_ckks.material "constant" : {t}
              %a = "fhelium_rns.add_standard"(%x, {first}, %t) : ({t}, {t}, !fhelium_rns.table) -> {t}
              %b = "fhelium_rns.subtract_standard"(%y, {rhs}, %t) : ({t}, {t}, !fhelium_rns.table) -> {t}
              return %a, %b : {t}, {t}
            }}
            }}
        """)
        estimator = _fhelium_cost.cached_provider(
            lambda module: None,
            _fhelium_cost.Prices(),
            {},
            4,
            parameters.ring.sigma,
            "radix2_compact",
            "shared-data",
        )
        with providing(context, estimator):
            PassManager.parse(
                "builtin.module(func.func(fhelium-fuse-rns))"
            ).run(module.operation)
        body = module.body.operations[0].regions[0].blocks[0].operations
        fused = [op for op in body if op.name == "fhelium_rns.fused"]
        assert len(fused) == (1 if shared == "data" else 0)


@pytest.mark.parametrize("limit, kernels", [(72, 2), (100, 1)])
def test_kernel_partition_uses_the_selected_site_limit(limit, kernels):
    values = [(2, [], 1, 8192)] * 3 + [(0, [], 1, 8192)] * 4
    operations = []
    outputs = []
    for group in range(3):
        value = group
        for _ in range(15):
            result = len(values)
            values.append((2, [], 1, 8192))
            operations.append(
                (
                    "fhelium_rns.multiply_plaintext",
                    {},
                    [value, 3 + group, 6],
                    [result],
                    "",
                )
            )
            value = result
        outputs.append(value)
    error, plan, _ = _fhelium_cost.fusion_plan(
        values,
        list(range(7)),
        operations,
        outputs,
        4,
        montgomery_sites=limit,
    )
    assert not error
    assert len(plan) == kernels
    assert all(kernel["sites"] <= limit for kernel in plan)


@pytest.mark.parametrize("sites, region_count", [(72, 2), (100, 1)])
def test_pass_sites_option_limits_region_growth(sites, region_count):
    parameters = Engine(Preset.slots8192_scale40_levels7).parameters
    context = create_context()
    register_backend(context)
    with context, ir.Location.unknown():
        attributes = (
            f"fhelium_ckks.primes = {primes_attribute(context, parameters)}, "
            f"fhelium_ckks.chain = {chain_attribute(context, parameters)}"
        )
        value_type = str(
            ciphertext_type(
                context,
                prime_ids=parameters.chain[-1],
                scale=parameters.chain.scales[-1],
            )
        )
        plain_type = str(
            plaintext_type(
                context,
                prime_ids=parameters.chain[-1],
                scale=1.0,
                representation="rns",
            )
        )
        prime_ids = ", ".join(map(str, parameters.chain[-1]))
        operations = []
        value = "%x"
        for index in range(45):
            result = f"%m{index}"
            operations.append(
                f'{result} = "fhelium_rns.multiply_plaintext"({value}, %plain, %table) '
                f': ({value_type}, {plain_type}, !fhelium_rns.table) -> {value_type}'
            )
            value = result
        body = "\n".join(operations)
        module = ir.Module.parse(f"""
            module attributes {{{attributes}}} {{
              func.func @entry(%x: {value_type}, %plain: {plain_type}) -> {value_type} {{
                %table = fhelium_rns.table {{kind = "rns_parameters", prime_ids = array<i64: {prime_ids}>}}
                {body}
                return {value} : {value_type}
              }}
            }}
        """)
        estimator = _fhelium_cost.cached_provider(
            lambda module: None,
            _fhelium_cost.Prices(),
            {},
            4,
            parameters.ring.sigma,
            "radix2_compact",
            "pass-sites",
        )
        with providing(context, estimator):
            PassManager.parse(
                f"builtin.module(func.func(fhelium-fuse-rns{{sites={sites}}}))"
            ).run(module.operation)
        operations = module.body.operations[0].regions[0].blocks[0].operations
        assert (
            sum(op.name == "fhelium_rns.fused" for op in operations)
            == region_count
        )
