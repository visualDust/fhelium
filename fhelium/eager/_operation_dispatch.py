"""Select and cache Backend calls for graph-free Eager operations."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import copy
from threading import RLock
from typing import cast

import math
import torch

from fhelium.backend.ckks import (
    CkksDeviceResources,
)
from fhelium.backend.ckks.crypto import KeyGenerationResource
from fhelium.backend.ckks._key_switch_preparation import (
    key_switch_runtime_attributes,
)
from fhelium.backend.execution import OperationBackend
from fhelium.backend.lowering import (
    active_builder,
    compile_fragment,
    layout_key,
)
from fhelium.backend.implementation import (
    OperationImplementation,
    OperationInvocation,
)
from fhelium.backend.ntt.context import NttContext
from fhelium.backend.resources import (
    BoundResource,
)
from fhelium.backend.rns.context import RnsContext
from fhelium.backend.random.stream import RandomStream


class _EagerOperationDispatcher:
    """Dispatch graph-free Eager operations through one device's Backend."""

    def __init__(
        self,
        *,
        device_resources: CkksDeviceResources,
        backend: OperationBackend,
    ) -> None:
        self.device_resources = device_resources
        self.backend = backend
        self.random_lock = RLock()
        self._direct_calls: dict[
            tuple[object, ...],
            tuple[OperationImplementation, tuple[BoundResource, ...]],
        ] = {}
        self._invocations: dict[tuple[object, ...], OperationInvocation] = {}
        self._fragments: dict[tuple[object, ...], Callable] = {}

    @property
    def rns_context(self) -> RnsContext:
        return self.device_resources.rns_context

    @property
    def ntt_context(self) -> NttContext:
        return self.device_resources.ntt_context

    @property
    def rng(self) -> RandomStream:
        return self.device_resources.rng

    @property
    def key_generation(self) -> KeyGenerationResource:
        return self.device_resources.key_generation

    def materialize_all(self) -> None:
        """Make every built-in CKKS binding available to compiled functions."""

        self.backend = self.backend.with_named_resources(
            self.device_resources.bindings
        )

    def _invocation(
        self,
        operation: str,
        operand_count: int,
        result_count: int,
        attributes: Mapping[str, object] | None,
        bases: Sequence[str | None],
    ) -> tuple[OperationInvocation, tuple[object, ...]]:
        represented_bases = tuple(bases)
        represented_attributes = (
            () if attributes is None else tuple(attributes.items())
        )
        key = (
            operation,
            operand_count,
            result_count,
            represented_attributes,
            represented_bases,
        )
        invocation = self._invocations.get(key)
        if invocation is None:
            invocation = OperationInvocation._from_eager(
                operation,
                operand_count,
                result_count,
                {} if attributes is None else attributes,
                represented_bases,
            )
            self._invocations[key] = invocation
        return invocation, key

    def _prepare_call(
        self,
        invocation: OperationInvocation,
        *,
        implementation: str | None,
        in_place: bool,
    ) -> tuple[OperationImplementation, tuple[BoundResource, ...]]:
        """Resolve the implementation and resources for one uncached call."""

        selected = self.backend.registry.resolve(
            invocation.operation,
            requested=implementation,
            in_place=in_place,
        )
        requirements = selected.resource_requirements(invocation)
        available_symbols = set(self.backend.named_resources.symbols)
        missing = tuple(
            requirement
            for requirement in requirements
            if requirement.symbol not in available_symbols
        )
        if missing:
            self.backend = self.backend.with_named_resources(
                self.device_resources.materialize(missing)
            )
        effective = self.backend.named_resources
        required = effective.resolve_all(requirements)
        return selected, required

    def execute(
        self,
        operation: str,
        *inputs: torch.Tensor,
        attributes: Mapping[str, object] | None = None,
        bases: Sequence[str | None] = (),
        prime_ids: tuple[int, ...] = (),
        result_count: int = 1,
        implementation: str | None = None,
        in_place: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Execute one registered operation through this device's Backend.

        The selected implementation is lowered once per operation, attributes and operand layouts; later calls run the cached fragment. Real scalars of scalar arithmetic are fragment inputs, so their values do not select fragments.
        """

        operands = inputs
        host: tuple[float, ...] = ()
        if attributes is not None and operation in _HOST_SCALARS:
            host = tuple(
                float(cast(float, attributes[name]))
                for name in _HOST_SCALARS[operation]
            )
            attributes = {
                name: value
                for name, value in attributes.items()
                if name not in _HOST_SCALARS[operation]
            }
        invocation, invocation_key = self._invocation(
            operation,
            len(inputs),
            result_count,
            attributes,
            bases,
        )
        key = (invocation_key, implementation, in_place)
        prepared = self._direct_calls.get(key)
        if prepared is None:
            prepared = self._prepare_call(
                invocation,
                implementation=implementation,
                in_place=in_place,
            )
            self._direct_calls[key] = prepared
        selected, prepared_resources = prepared
        if operation in {"fhelium_ckks.encrypt", "fhelium_ckks.decrypt"}:
            context = self.rns_context
            basis = cast(tuple[int, ...], invocation.attributes["prime_ids"])
            ids = context.rns_layout.prime_ids(
                basis, include_p=invocation.attributes["modulus_basis"] == "QP"
            )
            tensors = {"parameters": context.rns_parameters_for_prime_ids(ids)}
            tensors.update(
                {
                    f"forward_{i}": value
                    for i, value in enumerate(
                        self.ntt_context.tensor_operands(ids, inverse=False)
                    )
                }
            )
            tensors.update(
                {
                    f"inverse_{i}": value
                    for i, value in enumerate(
                        self.ntt_context.tensor_operands(ids, inverse=True)
                    )
                }
            )
            if operation == "fhelium_ckks.decrypt":
                tensors.update(
                    zip(
                        (
                            "reconstruction_parameters",
                            "normalizers",
                            "propagation",
                            "half_digits",
                        ),
                        self.device_resources.reconstruction_operands(basis),
                        strict=True,
                    )
                )
            key_rows = tuple(
                context.rns_layout.qp_prime_ids.index(i) for i in ids
            )
            start = key_rows[0]
            if key_rows != tuple(range(start, start + len(key_rows))):
                # Gather the key rows of a basis that is not a row interval.
                key_data = inputs[1]
                rows = torch.tensor(key_rows, device=key_data.device)
                dimension = 1 if operation == "fhelium_ckks.encrypt" else 0
                inputs = (
                    inputs[0],
                    key_data.index_select(dimension, rows),
                    *inputs[2:],
                )
                start = 0
            inputs = (*inputs, *tensors.values())
            invocation = OperationInvocation._from_eager(
                operation,
                len(inputs),
                result_count,
                {
                    **invocation.attributes,
                    "parameter_names": tuple(tensors),
                    "key_row_start": start,
                    "ntt_backend": self.ntt_context.ntt_backend_name,
                },
            )
            if operation == "fhelium_ckks.decrypt":
                prepared_resources = ()
        elif operation == "fhelium_ckks.integer_coefficients_to_rns":
            context = self.rns_context
            ids = context.rns_layout.prime_ids(
                cast(tuple[int, ...], invocation.attributes["prime_ids"]),
                include_p=invocation.attributes["modulus_basis"] == "QP",
            )
            inputs = (*inputs, context.rns_parameters_for_prime_ids(ids)[0])
            invocation = OperationInvocation._from_eager(
                operation, len(inputs), result_count, invocation.attributes
            )
            prepared_resources = ()
        elif operation == "fhelium_ckks.prepare_compressed":
            tables = self.device_resources.periodic_encode_operands(
                inputs[0].size(-1),
                self.rns_context.rns_layout.prime_ids(
                    cast(tuple[int, ...], invocation.attributes["prime_ids"]),
                    include_p=invocation.attributes["modulus_basis"] == "QP",
                ),
            )
            inputs = (*inputs, *tables)
            prepared_resources = ()
        elif operation == "fhelium_ckks.encode":
            inputs = (*inputs, *self.device_resources.encode_operands())
            modulus = math.prod(
                self.rns_context.moduli_for_basis(
                    cast(tuple[int, ...], invocation.attributes["prime_ids"])
                )
            )
            # Rounded coefficients are determined by their Q_B residues below Q_B / 2.
            invocation = OperationInvocation._from_eager(
                operation,
                len(inputs),
                result_count,
                {
                    **invocation.attributes,
                    "coefficient_bound": float(modulus >> 1)
                    if modulus.bit_length() <= 1024
                    else math.inf,
                },
            )
            prepared_resources = ()
        elif operation == "fhelium_ckks.decode":
            inputs = (*inputs, *self.device_resources.decode_operands())
            prepared_resources = ()
        elif operation in {
            "fhelium_ckks.add_scalar",
            "fhelium_ckks.multiply_scalar",
            "fhelium_rns.multiply_integer_scalar",
        }:
            from fhelium.backend.ckks.scalar import scalar_operands

            context = self.rns_context
            integer = operation == "fhelium_rns.multiply_integer_scalar"
            tensors, facts = scalar_operands(
                context,
                prime_ids,
                cast(int, invocation.attributes["scalar"])
                if integer
                else cast(tuple[float, float], host)[0],
                None if integer else cast(tuple[float, float], host)[1],
                None if integer else self.rng.seed,
            )
            inputs = (*inputs, *tensors)
            invocation = OperationInvocation._from_eager(
                operation,
                len(inputs),
                result_count,
                {**invocation.attributes, **facts},
            )
            prepared_resources = ()
        elif operation == "fhelium_rns.rescale":
            tensors, facts = self.device_resources.rescale_operands(
                cast(
                    tuple[int, ...], invocation.attributes["source_prime_ids"]
                ),
                cast(
                    tuple[int, ...], invocation.attributes["target_prime_ids"]
                ),
                rounding=str(invocation.attributes.get("rounding", "nearest")),
                input_domain=str(
                    invocation.attributes.get("input_domain", "coefficient")
                ),
            )
            invocation = OperationInvocation._from_eager(
                operation,
                len(inputs) + len(tensors),
                result_count,
                {
                    **invocation.attributes,
                    **facts,
                    "parameter_names": tuple(tensors),
                },
            )
            inputs = (*inputs, *tensors.values())
            prepared_resources = ()
        elif operation in {
            "fhelium_ckks.rotate_many",
            "fhelium_ckks.grouped_rotation_weighted_sum",
            "fhelium_ckks.switch_key",
            "fhelium_ckks.conjugate",
            "fhelium_ckks.relinearize",
            "fhelium_ckks.rotate",
        }:
            basis = cast(tuple[int, ...], invocation.attributes["prime_ids"])
            rounding = str(
                invocation.attributes.get("moddown_rounding", "nearest")
            )
            if rounding not in {"floor", "nearest"}:
                raise ValueError(
                    "moddown_rounding must be 'floor' or 'nearest'"
                )
            tensors, facts = self.device_resources.key_switch_operands(
                basis,
                moddown_rounding=rounding,
                basis_conversion=str(
                    invocation.attributes.get("basis_conversion", "exact")
                ),
                rescale=operation == "fhelium_ckks.relinearize"
                and bool(invocation.attributes.get("rescale", False)),
                rescale_rounding=str(
                    invocation.attributes.get("rescale_rounding", "nearest")
                ),
                output_domain=str(
                    invocation.attributes.get("output_domain", "coefficient")
                ),
                key_prime_ids=cast(
                    tuple[int, ...] | None,
                    invocation.attributes.get("key_prime_ids"),
                ),
                digit_prime_ids=cast(
                    tuple[tuple[int, ...], ...] | None,
                    invocation.attributes.get("digit_prime_ids"),
                ),
            )
            # Automorphism tables precede the key-switch tables.
            inputs = (
                *inputs,
                *_galois_operands(
                    operation, invocation.attributes, self.device_resources
                ),
                *tensors.values(),
            )
            invocation = OperationInvocation._from_eager(
                operation,
                len(inputs),
                result_count,
                {
                    **{
                        name: value
                        for name, value in invocation.attributes.items()
                        if name not in {"key_prime_ids", "digit_prime_ids"}
                    },
                    **key_switch_runtime_attributes(facts),
                    "parameter_names": tuple(tensors),
                },
            )
            prepared_resources = ()
        elif operation in {
            "fhelium_rns.add_compressed_plaintext",
            "fhelium_rns.multiply_compressed_plaintext",
            "fhelium_rns.add_standard",
            "fhelium_rns.subtract_standard",
            "fhelium_rns.negate_standard",
            "fhelium_rns.sum_standard_batch",
            "fhelium_rns.add_plaintext",
            "fhelium_rns.multiply_plaintext",
            "fhelium_rns.montgomery_multiply",
            "fhelium_rns.montgomery_weighted_sum",
            "fhelium_rns.montgomery_weighted_sums",
            "fhelium_rns.sum_integer_scalar_products",
            "fhelium_rns.add_montgomery_lazy",
            "fhelium_rns.standard_to_montgomery",
            "fhelium_rns.montgomery_to_standard",
            "fhelium_ckks.multiply",
        }:
            context = self.rns_context
            parameters = context.rns_parameters_for_prime_ids(prime_ids)
            inputs = (*inputs, parameters)
            prepared_resources = ()
        elif operation in {
            "fhelium_ntt.coefficient_standard_to_ntt_montgomery",
            "fhelium_ntt.coefficient_montgomery_to_ntt_montgomery",
            "fhelium_ntt.ntt_montgomery_to_coefficient_standard",
            "fhelium_ntt.ntt_montgomery_to_coefficient_montgomery",
        }:
            context = self.ntt_context
            tables = context.tensor_operands(
                prime_ids,
                inverse=operation
                in {
                    "fhelium_ntt.ntt_montgomery_to_coefficient_standard",
                    "fhelium_ntt.ntt_montgomery_to_coefficient_montgomery",
                },
            )
            invocation = OperationInvocation._from_eager(
                operation,
                len(inputs) + len(tables),
                result_count,
                {
                    **invocation.attributes,
                    "ntt_backend": context.ntt_backend_name,
                },
            )
            inputs = (*inputs, *tables)
            prepared_resources = ()
        # Device tables follow from the key and the caller operands' layouts.
        builder = active_builder()
        fragment_key = (key, prime_ids, *map(layout_key, operands))
        fragment = (
            None if builder is not None else self._fragments.get(fragment_key)
        )
        if fragment is None:
            names = _HOST_SCALARS.get(operation, ())
            call = copy(invocation)
            object.__setattr__(call, "in_place", in_place)

            def lower(builder, values):
                tensors = values[: len(inputs)]
                if names:
                    object.__setattr__(
                        call,
                        "attributes",
                        {
                            **invocation.attributes,
                            **dict(zip(names, values[len(inputs) :])),
                        },
                    )
                return selected.lower(
                    call, tensors, prepared_resources, builder
                )

            if builder is not None:
                # A schedule being lowered, such as a preparation entry,
                # records the operation in place; the rounding stream stays
                # live state rather than a link-time constant.
                stream = self.rng
                inputs = tuple(
                    builder.state(stream, "seed")
                    if value is stream.seed
                    else value
                    for value in inputs
                )
                outputs = tuple(lower(builder, (*inputs, *host)))
                return outputs[0] if result_count == 1 else outputs
            fragment = compile_fragment(lower, (*inputs, *host)).function
            self._fragments[fragment_key] = fragment
        outputs = cast(tuple[torch.Tensor, ...], fragment(*inputs, *host))
        return outputs[0] if result_count == 1 else outputs


_HOST_SCALARS: dict[str, tuple[str, ...]] = {
    "fhelium_ckks.add_scalar": ("scalar", "scalar_scale"),
    "fhelium_ckks.multiply_scalar": ("scalar", "scalar_scale"),
}
"""Real scalar attributes that Eager supplies as fragment inputs."""


def _galois_operands(
    operation: str,
    attributes: Mapping[str, object],
    resources: CkksDeviceResources,
) -> list[torch.Tensor]:
    """The Galois tables that a whole key-switching operation applies: one automorphism per rotation step, or conjugation."""
    if operation == "fhelium_ckks.conjugate":
        return list(
            resources.galois_tables(2 * resources.parameters.ring.N - 1)
        )
    steps: tuple[int, ...] = ()
    if operation == "fhelium_ckks.rotate":
        steps = (int(cast(int, attributes["rotation_step"])),)
    elif operation == "fhelium_ckks.rotate_many":
        steps = tuple(cast(Sequence[int], attributes["rotation_steps"]))
    elif operation == "fhelium_ckks.grouped_rotation_weighted_sum":
        steps = tuple(cast(Sequence[int], attributes["baby_steps"]))
    return resources.rotation_galois_tables(steps)


__all__ = ["_EagerOperationDispatcher"]
