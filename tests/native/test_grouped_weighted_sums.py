"""Grouped RNS products preserve component, group, and batch coordinates."""

import math

from typing import Any

import pytest
import torch

from fhelium import Ring, assemble_chain
from fhelium.backend.rns.context import RnsContext
from fhelium.native.wrapper import rns_ops


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_grouped_products_match_independent_groups(device, dtype):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    parameters = assemble_chain(
        ring=Ring(logN=8, enforce_security_budget=False),
        rescales=(25 if dtype == torch.int32 else 40,),
        terminal=25 if dtype == torch.int32 else 40,
        auxiliary=(1, 28 if dtype == torch.int32 else 60),
        scale=2.0 ** (25 if dtype == torch.int32 else 40),
        prime_logN=14,
    )
    context = RnsContext(parameters, device=device)
    terms, groups, rows, coefficients = 8, 8, 2, 256
    for batch_shape in ((), (2, 3)):
        shape = (2, *batch_shape, rows, coefficients)
        values = torch.arange(
            math.prod(shape), dtype=dtype, device=device
        ).reshape(shape)
        ciphertexts = [values + 3 * term for term in range(terms)]
        rns_parameters = context.rns_parameters_for(ciphertexts[0])
        for shared_plaintext in (True, False):
            plaintext_shape = (
                (1,) * len(batch_shape) + (rows, coefficients)
                if shared_plaintext
                else (*batch_shape, rows, coefficients)
            )
            weights = torch.arange(
                math.prod(plaintext_shape), dtype=dtype, device=device
            ).reshape(plaintext_shape)
            plaintexts = [
                weights + 11 * group + term + 1
                for group in range(groups)
                for term in range(terms)
            ]
            expected = torch.stack(
                [
                    rns_ops.montgomery_weighted_sum(
                        ciphertexts,
                        plaintexts[group * terms : (group + 1) * terms],
                        [],
                        [],
                        rns_parameters,
                    )
                    for group in range(groups)
                ],
                dim=1,
            )
            actual = rns_ops.montgomery_weighted_sums(
                ciphertexts, plaintexts, [], [], groups, rns_parameters
            )
            assert actual.shape == (2, groups, *batch_shape, rows, coefficients)
            assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    ("scale_bits", "p_bits"), [(25, 28), (25, 60), (50, 60)]
)
def test_compressed_weighted_sums_match_cpu_and_expanded_rows(
    scale_bits, p_bits
):
    """CUDA and CPU agree bitwise and equal the sums of expanded plaintext rows."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    parameters = assemble_chain(
        ring=Ring(logN=10, enforce_security_budget=False),
        rescales=(scale_bits,),
        terminal=scale_bits,
        auxiliary=(1, p_bits),
        scale=2.0**scale_bits,
        prime_logN=14,
    )
    context = RnsContext(parameters, device="cpu")
    terms, groups, rows, ring, unique = 70, 5, 2, 1024, 64
    generator = torch.Generator().manual_seed(0)
    rns_parameters = context.rns_parameters_for_prime_ids((0, 1))
    dtype = rns_parameters.dtype
    moduli = torch.tensor(
        parameters.moduli_of(parameters.chain[-1])[:2], dtype=torch.int64
    ).reshape(rows, 1)

    def residues(*shape, bound):
        return (torch.randint(0, 2**62, shape, generator=generator) % bound).to(
            dtype
        )

    ciphertexts = [
        residues(2, 3, rows, ring, bound=2 * moduli) for _ in range(terms)
    ]
    layouts = ["dense", "cyclic", "contiguous", "strided_sparse"]
    layouts = [
        layouts[(g + t) % 4] for g in range(groups) for t in range(terms)
    ]
    plaintexts, implicit, expanded = [], [], []
    for layout in layouts:
        extent = ring if layout == "dense" else unique
        rows_ = residues(3, rows, extent, bound=moduli)
        plaintexts.append(rows_)
        if layout == "dense":
            expanded.append(rows_)
        elif layout == "cyclic":
            expanded.append(rows_.repeat(1, 1, ring // unique))
        elif layout == "contiguous":
            expanded.append(rows_.repeat_interleave(ring // unique, dim=-1))
        else:
            fill = residues(3, rows, bound=moduli.reshape(rows))
            implicit.append(fill)
            sparse = fill.unsqueeze(-1).repeat(1, 1, ring).clone()
            sparse[..., :: ring // unique] = rows_
            expanded.append(sparse)
    cpu = rns_ops.montgomery_weighted_sums(
        ciphertexts, plaintexts, layouts, implicit, groups, rns_parameters
    )
    reference = rns_ops.montgomery_weighted_sums(
        ciphertexts, expanded, [], [], groups, rns_parameters
    )
    assert torch.equal(cpu, reference)
    cuda = rns_ops.montgomery_weighted_sums(
        [c.cuda() for c in ciphertexts],
        [p.cuda() for p in plaintexts],
        layouts,
        [i.cuda() for i in implicit],
        groups,
        rns_parameters.cuda(),
    )
    assert torch.equal(cuda.cpu(), cpu)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("layout", ["dense", "cyclic", "strided_sparse"])
def test_stacked_and_table_plaintexts_equal_plaintext_lists(device, layout):
    """One stacked plaintext and an item-address table give the bitwise sums of the plaintext list."""
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    parameters = assemble_chain(
        ring=Ring(logN=10, enforce_security_budget=False),
        rescales=(40,),
        terminal=40,
        auxiliary=(1, 60),
        scale=2.0**40,
        prime_logN=14,
    )
    rns_parameters = RnsContext(
        parameters, device=device
    ).rns_parameters_for_prime_ids((0, 1))
    terms, groups, rows, ring = 5, 3, 2, 1024
    extent = ring if layout == "dense" else 64
    moduli = torch.tensor(
        parameters.moduli_of(parameters.chain[-1])[:2], device=device
    ).reshape(rows, 1)
    generator = torch.Generator(device=device).manual_seed(0)

    def residues(*shape):
        values = torch.randint(
            0, 2**62, shape, generator=generator, device=device
        )
        return values % (moduli if shape[-1] != rows else moduli.reshape(rows))

    ciphertexts = [residues(2, 3, rows, ring) for _ in range(terms)]
    stacked = residues(groups, terms, 3, rows, extent)
    implicit = (
        residues(groups, terms, 3, rows) if layout == "strided_sparse" else None
    )
    items = list(stacked.flatten(0, 1).unbind(0))
    fills = [] if implicit is None else list(implicit.flatten(0, 1).unbind(0))
    expected = rns_ops.montgomery_weighted_sums(
        ciphertexts, items, [layout] * len(items), fills, groups, rns_parameters
    )
    assert torch.equal(
        rns_ops.montgomery_weighted_sums_stacked(
            ciphertexts, stacked, layout, implicit, rns_parameters
        ),
        expected,
    )
    # Members are whole plaintexts and batch items of a stacked value.
    members = [items[0], *[stacked.flatten(0, 1)] * (len(items) - 1)]
    indices = [-1, *range(1, len(items))]
    implicit_members = (
        []
        if implicit is None
        else [fills[0], *[implicit.flatten(0, 1)] * (len(items) - 1)]
    )
    table = rns_ops.weighted_sum_plaintext_table(
        members,
        indices,
        layout,
        implicit_members,
        groups,
    ).to(device)
    assert torch.equal(
        rns_ops.montgomery_weighted_sums_table(
            ciphertexts, table, layout, extent, 3, groups, rns_parameters
        ),
        expected,
    )
    if not device.startswith("cuda") or torch.version.hip is not None:
        return
    from fhelium.backend.implementation import OperationInvocation
    from fhelium.backend.lowering import LoweredCall
    from fhelium.backend.triton._weighted_sum import (
        TritonWeightedSumImplementation,
    )

    sparse = implicit is not None
    forms = {
        None: [t for k, p in enumerate(items) for t in (p, *fills[k : k + 1])],
        "stacked": [stacked, *([implicit] if sparse else [])],
        "table": [table],
    }
    for form, plaintexts in forms.items():
        # A term chunk smaller than the term count adds partial sums.
        for chunk in (terms, 2):
            attributes: dict[str, Any] = {
                "term_count": terms,
                "group_count": groups,
                "plaintext_layouts": (layout,) * len(items),
                "term_chunk_size": chunk,
            }
            if form is not None:
                attributes |= {
                    "plaintext_form": form,
                    "plaintext_extent": extent,
                    "plaintext_batch": 3,
                }
            operands = (*ciphertexts, *plaintexts, rns_parameters)
            invocation = OperationInvocation._from_eager(
                "fhelium_rns.montgomery_weighted_sums",
                len(operands),
                1,
                attributes,
            )
            call = LoweredCall(TritonWeightedSumImplementation(), invocation)
            assert torch.equal(call(operands)[0], expected), (form, chunk)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_represented_weighted_sums_preserve_mixed_layouts_and_strides(
    device, dtype
):
    from fhelium.eager import Engine
    from fhelium.runtime.signature import ValueSignature
    from fhelium.values import Ciphertext, CompressedPlaintext, Plaintext

    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    parameters = assemble_chain(
        ring=Ring(logN=8, enforce_security_budget=False),
        rescales=(25 if dtype == torch.int32 else 40,),
        terminal=25 if dtype == torch.int32 else 40,
        auxiliary=(1, 28 if dtype == torch.int32 else 60),
        scale=2.0 ** (25 if dtype == torch.int32 else 40),
        prime_logN=14,
    )
    engine = Engine(parameters)
    state: dict[str, Any] = dict(
        scale=16.0,
        prime_ids=(0, 1),
        polynomial_domain="ntt",
        residue_representation="montgomery",
        modulus_basis="Q",
    )
    storage = torch.arange(2 * 2 * 2 * 512, dtype=dtype, device=device).reshape(
        2, 2, 2, 512
    )
    ciphertexts = [
        Ciphertext(data=(storage + i)[..., ::2], **state) for i in range(4)
    ]
    rows = []
    for group in range(2):
        compact = (
            torch.arange(2 * 2 * 16, dtype=dtype, device=device).reshape(
                2, 2, 16
            )
            + 7
            + group
        )[..., ::2]
        implicit = (
            torch.arange(8, dtype=dtype, device=device).reshape(2, 4)
            + 3
            + group
        )[:, ::2]
        rows.append(
            [
                Plaintext(
                    message=None,
                    data=torch.ones(2, 2, 256, dtype=dtype, device=device)
                    * (group + 11),
                    representation="rns",
                    **state,
                ),
                CompressedPlaintext(
                    data=compact,
                    ring_dimension=256,
                    compression_layout="cyclic",
                    **state,
                ),
                CompressedPlaintext(
                    data=compact,
                    ring_dimension=256,
                    compression_layout="contiguous",
                    **state,
                ),
                CompressedPlaintext(
                    data=compact,
                    implicit_data=implicit,
                    ring_dimension=256,
                    compression_layout="strided_sparse",
                    **state,
                ),
            ]
        )
    expected_rows = [
        engine.sum_ciphertexts(
            [
                engine.multiply_plaintext(c, p)
                for c, p in zip(ciphertexts, row, strict=True)
            ]
        )
        for row in rows
    ]
    expected = Ciphertext.stack_batch(expected_rows)
    implementations = ["native-montgomery-weighted-sum"]
    if device.startswith("cuda") and torch.version.hip is None:
        implementations.append("triton-montgomery-weighted-sum")
    for implementation in implementations:
        actual = engine.sum_plaintext_product_groups(
            ciphertexts, rows, implementation=implementation, term_chunk_size=3
        )
        assert torch.equal(actual.data, expected.data)
        assert ValueSignature.from_value(actual) == ValueSignature.from_value(
            expected
        )
        single = engine.sum_plaintext_products(
            ciphertexts,
            rows[0],
            implementation=implementation,
            term_chunk_size=3,
        )
        assert torch.equal(single.data, expected_rows[0].data)
        # Numerical materials are live operands, not frozen inside the plan.
        rows[0][1].data.add_(1)
        changed = engine.sum_plaintext_products(
            ciphertexts,
            rows[0],
            implementation=implementation,
            term_chunk_size=3,
        )
        oracle = engine.sum_ciphertexts(
            [
                engine.multiply_plaintext(c, p)
                for c, p in zip(ciphertexts, rows[0], strict=True)
            ]
        )
        assert torch.equal(changed.data, oracle.data)
        rows[0][1].data.sub_(1)

        # A new parameter-table row stride changes the launch ABI, not its values.
        from fhelium.backend.implementation import OperationInvocation
        from fhelium.backend.lowering import LoweredCall

        dispatcher = engine._dispatcher_for(device)
        rns_parameters = dispatcher.rns_context.rns_parameters_for_prime_ids(
            (0, 1)
        )
        padded = torch.zeros(
            rns_parameters.size(0),
            rns_parameters.stride(0) + 1,
            dtype=rns_parameters.dtype,
            device=rns_parameters.device,
        )
        rebound = padded[:, : rns_parameters.size(1)]
        rebound.copy_(rns_parameters)
        plaintexts = [p for row in rows for p in row]
        layouts = tuple(
            p.compression_layout
            if isinstance(p, CompressedPlaintext)
            else "dense"
            for p in plaintexts
        )
        operands = tuple(
            [c.data for c in ciphertexts]
            + [
                tensor
                for p, layout in zip(plaintexts, layouts, strict=True)
                for tensor in (
                    (p.data, p.implicit_data)
                    if layout == "strided_sparse"
                    else (p.data,)
                )
            ]
            + [rebound]
        )
        invocation = OperationInvocation._from_eager(
            "fhelium_rns.montgomery_weighted_sums",
            len(operands),
            1,
            {
                "term_count": 4,
                "group_count": 2,
                "plaintext_layouts": layouts,
                "term_chunk_size": 3,
            },
        )
        consumer = dispatcher.backend.registry.resolve(
            "fhelium_rns.montgomery_weighted_sums",
            requested=implementation,
            in_place=False,
        )
        rebound_result = LoweredCall(consumer, invocation)(operands)[0]
        assert torch.equal(rebound_result, expected.data)

    if device.startswith("cuda"):
        # Compile links the same native kernel with every layout as operands.
        from fhelium import compile as fc

        def grouped(c0, c1, c2, c3, *plaintexts):
            return engine.sum_plaintext_product_groups(
                [c0, c1, c2, c3], [plaintexts[:4], plaintexts[4:]]
            )

        compiled = fc.compile(grouped, cache=False, on_miss="compile")
        actual = compiled(*ciphertexts, *(p for row in rows for p in row))
        assert torch.equal(actual.data, expected.data)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_compiled_weighted_sums_read_distinct_term_strides(device):
    from fhelium import compile as fc
    from fhelium.eager import Engine

    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    engine = Engine(
        assemble_chain(
            ring=Ring(logN=14),
            rescales=(40,) * 3,
            terminal=40,
            auxiliary=(1, 60),
            scale=2.0**40,
        ),
        rng_seed=23,
    )
    message = torch.linspace(
        -0.1, 0.1, engine.num_slots, dtype=torch.float64, device=device
    )
    source = engine.encrypt_message(message, scale=2.0**40, device=device)
    sources = (source, engine.mod_switch(source, engine.parameters.chain[-2]))
    groups = tuple(
        tuple(
            engine.prepare_compressed_plaintext(
                torch.full((4,), weight, dtype=torch.float64, device=device),
                basis=engine.parameters.chain[-3],
                scale=2.0**20,
                device=device,
            )
            for weight in row
        )
        for row in ((0.5, 0.25), (-0.5, 0.75))
    )

    def mix(left, right, plaintexts):
        terms = tuple(
            engine.mod_switch(
                engine.coefficient_domain_to_ntt_domain(source),
                engine.parameters.chain[-3],
            )
            for source in (left, right)
        )
        return engine.sum_plaintext_product_groups(terms, plaintexts)

    eager = mix(*sources, groups)
    compiled = fc.compile(
        mix, graph=device.startswith("cuda"), cache=False, on_miss="compile"
    )
    for _ in range(4):
        actual = compiled(*sources, groups)
    assert torch.equal(actual.data, eager.data)
    torch.testing.assert_close(
        engine.decrypt_message(actual, is_real=True),
        torch.stack((0.75 * message, 0.25 * message)),
        atol=1e-6,
        rtol=0,
    )


@pytest.mark.skipif(
    torch.cuda.device_count() < 2, reason="requires two CUDA devices"
)
def test_mixed_layout_weighted_sums_run_on_the_operand_device():
    """With cuda:0 current, operands and result of a mixed-layout sum on cuda:1 equal the CPU result."""
    parameters = assemble_chain(
        ring=Ring(logN=8, enforce_security_budget=False),
        rescales=(25,),
        terminal=25,
        auxiliary=(1, 28),
        scale=2.0**25,
        prime_logN=14,
    )
    rns_parameters = RnsContext(
        parameters, device="cpu"
    ).rns_parameters_for_prime_ids((0, 1))
    ciphertexts = [
        torch.arange(2 * 2 * 256, dtype=rns_parameters.dtype).reshape(2, 2, 256)
        + i
        for i in range(3)
    ]
    plaintexts = [
        torch.arange(2 * extent, dtype=rns_parameters.dtype).reshape(2, extent)
        + i
        for i, extent in enumerate((256, 64, 32, 256, 64, 32))
    ]
    layouts = ["dense", "cyclic", "contiguous"] * 2
    expected = rns_ops.montgomery_weighted_sums(
        ciphertexts, plaintexts, layouts, [], 2, rns_parameters
    )
    from fhelium import compile as fc
    from fhelium.eager import Engine
    from fhelium.values import Ciphertext, CompressedPlaintext, Plaintext

    engine = Engine(parameters)
    state = dict(
        scale=16.0,
        prime_ids=(0, 1),
        polynomial_domain="ntt",
        residue_representation="montgomery",
        modulus_basis="Q",
    )
    with torch.cuda.device(0):
        sources = [
            Ciphertext(data=value.to("cuda:1"), **state)
            for value in ciphertexts
        ]
        weights = [
            Plaintext(
                message=None,
                data=value.to("cuda:1"),
                representation="rns",
                **state,
            )
            if layout == "dense"
            else CompressedPlaintext(
                data=value.to("cuda:1"),
                ring_dimension=256,
                compression_layout=layout,
                **state,
            )
            for value, layout in zip(plaintexts, layouts, strict=True)
        ]

        def grouped(c0, c1, c2, *weights):
            return engine.sum_plaintext_product_groups(
                [c0, c1, c2], [weights[:3], weights[3:]]
            )

        compiled = fc.compile(
            grouped,
            graph=False,
            cache=False,
            requirement=fc.Requirement(numerics="bitwise"),
            on_miss="compile",
        )
        assert torch.cuda.current_device() == 0
        actual = compiled(*sources, *weights)
        assert actual.data.device == torch.device("cuda:1")
        assert torch.equal(actual.data.cpu(), expected)
