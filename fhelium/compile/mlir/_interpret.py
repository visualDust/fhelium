"""Execute ``fhelium_ckks`` functions through Eager Engine methods.

The interpreter is the reference semantics of the dialect: every operation
calls the Engine method that it was captured from, and
``fhelium_ckks.tensor_call`` calls its ATen operator. With ``check_types``,
each result's Eager state is compared with its MLIR type.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch

from fhelium.eager import Engine
from fhelium.values import Ciphertext, CompressedPlaintext

from ._capture import CapturedFunction
from ._ir import value_state


class StateMismatch(AssertionError):
    pass


def _attributes(op) -> dict[str, Any]:
    values = {}
    attributes = op.attributes
    for name in attributes:
        attribute = attributes[name]
        value = getattr(attribute, "value", None)
        if value is None and hasattr(attribute, "__len__"):
            value = list(attribute)
        values[name] = value
    return values


_KEY_SWITCH = ("output_domain", "moddown_rounding", "basis_conversion")


def _options(attributes, names=_KEY_SWITCH) -> dict[str, Any]:
    return {name: attributes[name] for name in names if name in attributes}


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


def _execute(
    engine: Engine, op, operands: list[Any], materials
) -> list[object]:
    name = op.name.removeprefix("fhelium_ckks.")
    attributes = _attributes(op)
    if name == "material":
        return [materials[attributes["symbol"]]]
    if name == "tensor_call":
        return _tensor_call(op, operands)
    if name == "rotate_many":
        return list(
            engine.rotate_many_with_keys(
                operands[0],
                operands[1:],
                use_hoisting=attributes.get("use_hoisting", True),
                **_options(attributes),
            )
        )
    if name == "encode":
        message = operands[0]
        result = engine.encode(
            message,
            depth=attributes["depth"],
            scale=attributes["scale"],
            device=message.device,
        )
    elif name == "prepare_compressed":
        message = operands[0]
        result = engine.prepare_compressed_plaintext(
            message,
            depth=attributes["depth"],
            scale=attributes["scale"],
            modulus_basis=attributes.get("modulus_basis", "Q"),
            polynomial_domain=attributes.get("polynomial_domain", "ntt"),
            device=message.device,
        )
    elif name == "to_rns":
        result = engine.integer_coefficients_to_rns(
            operands[0], modulus_basis=attributes.get("modulus_basis", "Q")
        )
    elif name == "rotate":
        result = engine.rotate_with_key(
            operands[0], operands[1], **_options(attributes)
        )
    elif name == "relinearize":
        result = engine.relinearize(
            operands[0],
            operands[1],
            **_options(
                attributes, (*_KEY_SWITCH, "rescale", "rescale_rounding")
            ),
        )
    elif name == "conjugate":
        result = engine.conjugate(
            operands[0], operands[1], **_options(attributes)
        )
    elif name == "rescale":
        result = engine.rescale_to_next_depth(
            operands[0], **_options(attributes, ("rounding",))
        )
    elif name == "mod_switch":
        result = engine.mod_switch_to_depth(
            operands[0], attributes["target_depth"]
        )
    elif name == "multiply_integer_scalar":
        result = engine.multiply_integer_scalar(
            operands[0], attributes["scalar"]
        )
    elif name == "sum_plaintext_products":
        count = len(op.ciphertexts)
        ciphertexts, plaintexts = operands[:count], operands[count:]
        result = engine.sum_plaintext_products(
            ciphertexts if count > 1 else ciphertexts[0],
            plaintexts if len(plaintexts) > 1 else plaintexts[0],
            **_options(attributes, ("implementation", "term_chunk_size")),
        )
    elif name in ("add_scalar", "multiply_scalar"):
        method = (
            engine.add_scalar
            if name == "add_scalar"
            else engine._multiply_scalar
        )
        result = method(
            operands[0],
            attributes["scalar"],
            scalar_scale=attributes["scalar_scale"],
        )
    elif name == "copy":
        result = operands[0].clone()
    elif name == "select_batch":
        result = operands[0].select_batch(
            attributes["index"], dim=attributes.get("dim", 0)
        )
    elif name == "reinterpret_scale":
        result = copy.copy(operands[0])
        result.scale = attributes["scale"]
    else:
        result = getattr(engine, _ENGINE_METHODS[name])(*operands)
    return [result]


_ENGINE_METHODS = {
    "to_montgomery": "standard_residues_to_montgomery_residues",
    "to_standard": "montgomery_residues_to_standard_residues",
    "to_ntt": "coefficient_domain_to_ntt_domain",
    "from_ntt": "ntt_domain_to_coefficient_domain",
    "add": "add",
    "subtract": "subtract",
    "negate": "negate",
    "multiply": "multiply",
    "multiply_plaintext": "multiply_plaintext",
    "add_plaintext": "add_plaintext",
}


def _check(op, values: list[Any]) -> None:
    for result, value in zip(op.results, values, strict=True):
        state = value_state(result.type)
        if state.kind is None:
            continue
        actual = (
            value.depth,
            value.scale,
            value.polynomial_domain or "coefficient",
            value.residue_representation or "standard",
            value.modulus_basis or "Q",
            tuple(value.batch_shape),
        )
        expected = (
            state.depth,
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
    """Run one ``func.func`` on ``arguments`` and return its results."""

    block = function.regions[0].blocks[0]
    environment = dict(zip(block.arguments, arguments))
    for op in block.operations:
        operands = [environment[value] for value in op.operands]
        if op.name == "func.return":
            return operands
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
