"""Hybrid digit extension preserves the represented integer across widths."""

import math

import pytest
import torch

from fhelium import CkksParameters, Preset
from fhelium.backend.rns.context import RnsContext
from fhelium.native.tables import table_slots
from fhelium.native.wrapper import rns_ops


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_modup_digit_matches_integer_reference_across_workspace_sizes(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    base = CkksParameters.parse(Preset.slots32768_scale40_levels34)
    for width in (16, 17, 18):
        parameters = CkksParameters.suffix_chain(
            ring=base.ring,
            groups=tuple((q,) for q in base.moduli_of(base.chain[-1])[:width]),
            auxiliary=(
                *base.moduli_of(base.chain[-1])[width:],
                *base.moduli_of(base.spare_prime_ids),
            ),
            scale=base.chain.scales[-1],
        )
        context = RnsContext(parameters, device=device)
        ids = tuple(range(width))
        assert context.rns_layout.digit_rows(ids) == (ids,)
        rns_parameters = context.row_parameters(ids)
        qp_ids = context.rns_layout.qp_prime_ids
        modulus = math.prod(parameters.moduli_of(parameters.chain[-1]))
        # Include negative centered integers and lazy input representatives.
        integers = [0, 1, modulus - 1, modulus // 2, 10**100]
        integers += [modulus - i**17 for i in range(1, 28)]
        source = torch.tensor(
            [
                [
                    value % q + (q if j % 2 else 0)
                    for j, value in enumerate(integers)
                ]
                for q in parameters.moduli_of(parameters.chain[-1])
            ],
            dtype=context.dtype,
            device=device,
        ).unsqueeze(0)
        original = source.clone()
        tables = {
            "qp_parameters": context.rns_parameters_for_prime_ids(qp_ids),
            "digit0_normalizers": rns_parameters.mixed_radix_normalizers,
            "digit0_propagation": rns_parameters.mixed_radix_propagation_coefficients,
            "digit0_extension": rns_parameters.basis_extension_coefficients,
            **{
                f"digit0_reduction{i}": tensor
                for i, tensor in enumerate(
                    rns_parameters.montgomery_reduction_parameters
                )
            },
        }
        result = rns_ops.hybrid_modup_digit(
            source, table_slots("key_switch", tables), 0, [0, width, 0]
        )
        radix = context.montgomery_parameters.R
        expected = torch.tensor(
            [
                [(value * radix) % parameters.primes[i] for value in integers]
                for i in qp_ids
            ],
            dtype=context.dtype,
            device=device,
        ).unsqueeze(0)
        primes = tables["qp_parameters"][0] // 2
        assert torch.equal(result % primes[:, None], expected)
        assert torch.equal(source, original)
