r"""Numerical checks of encrypted functions against their plaintext reference.

:func:`compare` runs a function on encryptions of Tensors and on the Tensors
themselves and reports the error of every output. With
:data:`fhelium.knobs.shadow` (``FHELIUM_SHADOW=1``), each Eager Ciphertext
operator also evaluates its operation on the decrypted operands and records
the error of its result; :func:`shadow_records` returns the records and
:func:`clear_shadow_records` discards them. Shadow execution decrypts with
the Engine's secret key and exists for development; compiled functions do
not perform it.

The error of an output $y$ against the reference $r$ is
$e=\max_j |y_j-r_j|$, and its precision is $-\log_2 e$ bits.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from typing import Any

import torch

from fhelium.values import Ciphertext


@dataclass(frozen=True)
class OutputError:
    """The error of one output: maximum absolute error and precision bits."""

    max_error: float
    precision_bits: float


@dataclass(frozen=True)
class Comparison:
    """The result of :func:`compare`: one :class:`OutputError` per output."""

    outputs: tuple[OutputError, ...]

    @property
    def max_error(self) -> float:
        """The largest error over all outputs."""

        return max(output.max_error for output in self.outputs)

    @property
    def precision_bits(self) -> float:
        """The smallest precision over all outputs."""

        return min(output.precision_bits for output in self.outputs)

    def __str__(self) -> str:
        return ", ".join(
            f"output {index}: max error {output.max_error:.3e} "
            f"({output.precision_bits:.1f} bits)"
            for index, output in enumerate(self.outputs)
        )


def _error(actual: torch.Tensor, reference: torch.Tensor) -> OutputError:
    reference = reference.to(actual.device)
    if reference.shape != actual.shape:
        reference = reference.expand_as(actual)
    error = float((actual - reference).abs().max())
    return OutputError(error, -math.log2(error) if error > 0 else math.inf)


def _outputs(value: Any) -> list[Any]:
    return list(value) if isinstance(value, (tuple, list)) else [value]


def compare(
    function: Callable[..., Any],
    *tensors: torch.Tensor,
    engine: Any,
) -> Comparison:
    """Compare ``function`` on encryptions of ``tensors`` with ``function(*tensors)``.

    Each Tensor of slots is encrypted with ``engine.encrypt_message`` on its
    device; ``function`` (an ordinary function or a compiled callable)
    receives the ciphertexts and its ciphertext outputs are decrypted. Real
    references are compared with the real part of the decryption. A
    reference with fewer elements, such as the 0-d result of ``Tensor.sum``,
    is broadcast to the slot vector.
    """

    encrypted = function(
        *(engine.encrypt_message(tensor) for tensor in tensors)
    )
    reference = function(*tensors)
    results = []
    for output, expected in zip(
        _outputs(encrypted), _outputs(reference), strict=True
    ):
        expected = torch.as_tensor(expected)
        decrypted = engine.decrypt_message(
            output, is_real=not expected.is_complex()
        )
        results.append(_error(decrypted, expected))
    return Comparison(tuple(results))


@dataclass(frozen=True)
class ShadowRecord:
    """One operator evaluated under shadow execution.

    ``max_error`` is the error of the decrypted result against the
    operation applied to the references of its operands; an operand without
    a reference contributes its decryption. ``prime_ids`` (the Q basis) and
    ``scale`` are those of the result after its pending steps.
    """

    operation: str
    prime_ids: tuple[int, ...]
    scale: float
    max_error: float
    precision_bits: float


_RECORDS: list[ShadowRecord] = []


def _record(
    operation: str,
    result: Ciphertext,
    reference: torch.Tensor,
    decrypted: torch.Tensor,
) -> None:
    error = _error(decrypted, torch.as_tensor(reference))
    _RECORDS.append(
        ShadowRecord(
            operation,
            result.prime_ids,
            result.scale,
            error.max_error,
            error.precision_bits,
        )
    )


def shadow_records() -> Sequence[ShadowRecord]:
    """The records of the operators evaluated under shadow execution, in order."""

    return tuple(_RECORDS)


def clear_shadow_records() -> None:
    """Discard the shadow-execution records."""

    _RECORDS.clear()


__all__ = [
    "Comparison",
    "OutputError",
    "ShadowRecord",
    "clear_shadow_records",
    "compare",
    "shadow_records",
]
