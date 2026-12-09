"""Execute ``fhelium_ckks`` functions through Eager Engine methods.

The interpreter is the reference semantics of the dialect: every operation
calls the Engine method that it was captured from, and
``fhelium_ckks.tensor_call`` calls its ATen operator and
``fhelium_ckks.from_tensors`` forms the value of its result type around its
operand Tensors. With ``check_types``,
each result's Eager state is compared with its MLIR type.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch

from fhelium.eager import Engine
from fhelium.values import Ciphertext, CompressedPlaintext, Plaintext

from ._capture import CapturedFunction
from ._ir import value_state
from ._eager_calls import attributes as _attributes, eager_call


class StateMismatch(AssertionError):
    pass


_ATEN: dict[str, Callable[..., object]] = {}


def _aten(target: str):
    found = _ATEN.get(target)
    if found is None:
        namespace, name = target.split("::")
        name, _, overload = name.partition(".")
        packet = getattr(getattr(torch.ops, namespace), name)
        found = _ATEN[target] = getattr(packet, overload or "default")
    return found


def _decode(value: Any, operands: list[Any]) -> Any:
    if isinstance(value, list):
        return [_decode(item, operands) for item in value]
    if isinstance(value, dict):
        if "operand" in value:
            return operands[value["operand"]]
        if "dtype" in value:
            return getattr(torch, value["dtype"])
        if "device" in value:
            return torch.device(value["device"])
        if "layout" in value:
            return getattr(torch, value["layout"])
        if "memory_format" in value:
            return getattr(torch, value["memory_format"])
        if "complex" in value:
            return complex(*value["complex"])
        if "float" in value:
            return float(value["float"])
    return value


def _tensor_call(op, operands) -> list[object]:
    attributes = _attributes(op)
    descriptor = json.loads(attributes["descriptor"])
    function = _aten(attributes["target"])
    result = function(
        *_decode(descriptor["args"], operands),
        **{k: _decode(v, operands) for k, v in descriptor["kwargs"].items()},
    )
    outputs: list[object] = []

    def flatten(value):
        if isinstance(value, torch.Tensor):
            outputs.append(value)
        elif isinstance(value, (tuple, list)):
            for item in value:
                flatten(item)

    flatten(result)
    return outputs


def _from_tensors(engine: Engine, op, tensors: list[Any]) -> object:
    state: Any = value_state(op.results[0].type)
    parameters = engine.parameters
    prime_ids = state.prime_ids
    if state.modulus_basis == "QP":
        prime_ids += parameters.spare_prime_ids
    if state.kind == "ciphertext":
        return Ciphertext._from_fields(
            data=tensors[0],
            scale=state.scale,
            prime_ids=prime_ids,
            polynomial_domain=state.polynomial_domain,
            modulus_basis=state.modulus_basis,
            residue_representation=state.residue_representation,
            engine=engine,
        )
    if state.kind == "compressed_plaintext":
        return CompressedPlaintext._from_fields(
            data=tensors[0],
            implicit_data=tensors[1] if len(tensors) > 1 else None,
            ring_dimension=parameters.ring.N,
            compression_layout=state.compression_layout,
            scale=state.scale,
            polynomial_domain=state.polynomial_domain,
            modulus_basis=state.modulus_basis,
            residue_representation=state.residue_representation,
            prime_ids=prime_ids,
        )
    rns = state.representation == "rns"
    return Plaintext._from_fields(
        message=None,
        scale=state.scale,
        data=tensors[0],
        representation=state.representation,
        polynomial_domain=state.polynomial_domain,
        modulus_basis=state.modulus_basis if rns else None,
        residue_representation=(state.residue_representation if rns else None),
        prime_ids=prime_ids if rns else (),
    )


def _execute(
    engine: Engine, op, operands: list[Any], materials
) -> list[object]:
    name = op.name.removeprefix("fhelium_ckks.")
    attributes = _attributes(op)
    if name == "material":
        return [materials[attributes["symbol"]]]
    if name == "tensor_call":
        return _tensor_call(op, operands)
    if name == "from_tensors":
        return [_from_tensors(engine, op, operands)]
    return eager_call(op.operation).execute(engine, operands)


def _check(op, values: list[Any]) -> None:
    for result, value in zip(op.results, values, strict=True):
        state = value_state(result.type)
        if state.kind is None:
            continue
        actual = (
            value.prime_ids[: len(state.prime_ids)],
            value.scale,
            value.polynomial_domain or "coefficient",
            value.residue_representation or "standard",
            value.modulus_basis or "Q",
            tuple(value.batch_shape),
        )
        expected = (
            state.prime_ids,
            state.scale,
            state.polynomial_domain,
            state.residue_representation,
            state.modulus_basis,
            state.batch_shape,
        )
        if isinstance(value, Ciphertext):
            actual += (value.component_count,)
            expected += (state.component_count,)
        if isinstance(value, CompressedPlaintext):
            actual += (value.compression_layout, value.unique_count)
            expected += (state.compression_layout, state.unique_count)
        if actual != expected:
            raise StateMismatch(
                f"{op.name}: Eager state {actual}, type {expected}"
            )


def run_function(
    function,
    engine: Engine,
    arguments: Sequence[object],
    materials: Mapping[str, object],
    *,
    check_types: bool = False,
) -> list[object]:
    """Run one ``func.func`` on ``arguments`` and return its results.

    Each value is dropped after the operation that reads it last, so intermediate values are released as in Eager execution.
    """

    block = function.regions[0].blocks[0]
    operations = list(block.operations)
    last = {
        value: index
        for index, op in enumerate(operations)
        for value in op.operands
    }
    environment = dict(zip(block.arguments, arguments))
    for index, op in enumerate(operations):
        operands = [environment[value] for value in op.operands]
        if op.name == "func.return":
            return operands
        for value in op.operands:
            if last[value] == index:
                environment.pop(value, None)
        results = _execute(engine, op, operands, materials)
        if check_types:
            _check(op, results)
        for result, value in zip(op.results, results, strict=True):
            environment[result] = value
    return []


def execute(
    captured: CapturedFunction,
    engine: Engine,
    arguments: Sequence[object],
    *,
    check_types: bool = False,
    materials: Mapping[str, object] | None = None,
) -> Any:
    """Run the captured function on its ciphertext ``arguments`` in argument order.

    ``materials`` defaults to the captured bindings. When outlining gave the
    function a preparation function and ``materials`` lacks its outputs, the
    preparation function runs first.
    """

    from ._prepare import Preparation

    bound = dict(captured.materials if materials is None else materials)
    preparation = Preparation.of(captured)
    if preparation is not None and not preparation.bound(bound):
        bound.update(preparation.run(engine, bound, check_types=check_types))
    returned = run_function(
        captured.function, engine, arguments, bound, check_types=check_types
    )

    def rebuild(structure):
        if isinstance(structure, int):
            return returned[structure]
        return type(structure)(rebuild(item) for item in structure)

    return rebuild(captured.outputs)
