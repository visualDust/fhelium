"""Tensor-backed CKKS ciphertext value type."""

from __future__ import annotations

import math

from copy import copy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Self

import torch

from fhelium.values._scale import coerce_scale
from fhelium.values.state import (
    ModulusBasis,
    PolynomialDomain,
    ResidueRepresentation,
)
from fhelium.values.keys import SeedSpec
from fhelium.values.tensor_resident import TensorResident
from fhelium.values._validation import (
    validate_integral_tensor,
    validate_prime_ids,
)


@dataclass
class Ciphertext(TensorResident):
    r"""One homogeneous process-local CKKS ciphertext tensor or dense batch.

    ``data`` is a dense integral tensor with layout
    ``[component, *batch, limb, coefficient_or_ntt_index]``. The component
    extent is two or three for

    $$
    u(X)=\sum_{j=0}^{d-1}c_j(X)s(X)^j.
    $$

    Limb row $i$ is modulo the pool prime ``prime_ids[i]``. The
    final extent indexes coefficients in
    $R=\mathbb{Z}[X]/(X^N+1)$ or NTT evaluations according to
    ``polynomial_domain``. ``modulus_basis`` selects the Q basis $Q_B$ or $Q_BP$; a QP value's ``prime_ids`` list the Q basis followed by the spare pool rows $P$, the primes outside every chain basis;
    valid operation states pair coefficient domain with standard residues and
    NTT domain with Montgomery residues. ``scale`` is the positive finite
    actual scale $\Delta(c)$.

    Every member of ``batch_shape`` shares the same scale, component
    count, domain, basis, residue form, and ordered ``prime_ids``.
    Direct construction retains the input dtype, device, and storage; engine
    operations additionally require the engine's configured integral dtype,
    device, ring dimension, and expected row interval. :meth:`clone` owns new
    storage, while limb slices and batch selections are views. Methods ending
    in ``_`` mutate this object and are visible through aliases.

    In an SPMD program, each rank stores its local ciphertext values and uses collectives to exchange or combine them.

    A ciphertext produced by an :class:`~fhelium.eager.Engine` holds a
    reference to that Engine, which derived values (operation results,
    :meth:`clone`, :meth:`~TensorResident.to`, views) keep; a value obtained
    otherwise, for example by deserialization, is bound with
    :meth:`Engine.attach <fhelium.eager.Engine.attach>`. The reference is not
    serialized. While a ciphertext is alive, the Engine it references and that
    Engine's keys and tables remain allocated. With it, the operators ``+``,
    ``-``, ``*`` and unary ``-`` (with a ciphertext, a Tensor of slots or a
    Python scalar on either side), :meth:`roll` and :meth:`sum` evaluate the
    slot-vector operation through that Engine and leave relinearization,
    rescaling and scale alignment to FHElium
    (:mod:`fhelium.eager._operators`). A result of these operators can hold
    an unapplied rescale; it reports the scale and ``prime_ids`` it has
    once applied, and access to its other fields applies the rescale in place.
    """

    # Instance attributes outside the dataclass fields: the Engine whose
    # operators act on this value, the unapplied state of an operator result,
    # and the decrypted copy recorded by shadow execution.
    if TYPE_CHECKING:
        from fhelium.eager import Engine
        from fhelium.eager._operators import Pending

        _engine: Engine | None = field(default=None, init=False)
        _pending: Pending | None = field(default=None, init=False)
        _shadow: torch.Tensor = field(init=False)
        _uniform_seed: (
            tuple[torch.Tensor, SeedSpec, torch.Tensor, int] | None
        ) = field(default=None, init=False)
    else:
        _engine = None
        _pending = None
        _uniform_seed = None

    data: torch.Tensor
    scale: float
    prime_ids: tuple[int, ...]
    polynomial_domain: PolynomialDomain = "coefficient"
    modulus_basis: ModulusBasis = "Q"
    residue_representation: ResidueRepresentation = "standard"

    def __post_init__(self) -> None:
        self.scale = coerce_scale(self.scale, value_name="Ciphertext")
        self.data = validate_integral_tensor(self.data, value_name="Ciphertext")
        self.prime_ids = validate_prime_ids(
            self.prime_ids,
            value_name="Ciphertext",
            require_increasing=self.modulus_basis == "Q",
        )
        if self.data.ndim < 3:
            raise ValueError(
                "Ciphertext data must have layout "
                "[component, *batch, limb, coeff], "
                f"got shape {tuple(self.data.shape)}"
            )
        if self.data.size(0) not in (2, 3):
            raise ValueError(
                "Ciphertext component axis must have size 2 or 3, "
                f"got {self.data.size(0)}"
            )
        if self.data.size(-2) == 0 or self.data.size(-1) == 0:
            raise ValueError(
                "Ciphertext limb and coefficient axes cannot be empty"
            )
        if self.data.size(-2) != len(self.prime_ids):
            raise ValueError(
                "Ciphertext limb count does not match prime_ids: "
                f"limbs={self.data.size(-2)}, prime_ids={self.prime_ids}"
            )
        if any(extent == 0 for extent in self.data.shape[1:-2]):
            raise ValueError("Ciphertext batch dimensions must be nonzero")
        if self.polynomial_domain not in ("coefficient", "ntt"):
            raise ValueError(
                "Unsupported ciphertext polynomial_domain: "
                f"{self.polynomial_domain!r}"
            )
        if self.modulus_basis not in ("Q", "QP"):
            raise ValueError(
                f"Unsupported ciphertext modulus_basis: {self.modulus_basis!r}"
            )
        if self.residue_representation not in ("standard", "montgomery"):
            raise ValueError(
                "Unsupported ciphertext residue representation: "
                f"{self.residue_representation!r}"
            )
        if (
            self.polynomial_domain == "coefficient"
            and self.residue_representation != "standard"
        ):
            raise ValueError(
                "Coefficient-domain Ciphertext cannot be Montgomery-only"
            )
        if (
            self.polynomial_domain == "ntt"
            and self.residue_representation != "montgomery"
        ):
            raise ValueError(
                "NTT-domain Ciphertext must use Montgomery representation"
            )

    @property
    def component_count(self) -> int:
        return self.data.size(0)

    @property
    def limb_count(self) -> int:
        return self.data.size(-2)

    @property
    def ring_dimension(self) -> int:
        return self.data.size(-1)

    @property
    def batch_shape(self) -> torch.Size:
        """Logical homogeneous batch dimensions, excluding CKKS axes."""

        # Pending steps keep the batch shape.
        pending = self.__dict__.get("_pending")
        data = self.data if pending is None else pending.raw.data
        return data.shape[1:-2]

    @property
    def batch_size(self) -> int:
        """Flattened logical batch size; one for an unbatched value."""

        return self.batch_shape.numel()

    @property
    def is_batched(self) -> bool:
        """Whether this value has at least one logical batch dimension."""

        return bool(self.batch_shape)

    def component(self, index: int) -> torch.Tensor:
        """Return the storage-sharing ``[*batch, limb, index]`` component view."""

        if not 0 <= index < self.component_count:
            raise IndexError(
                f"Ciphertext component {index} is outside "
                f"[0, {self.component_count})"
            )
        return self.data[index]

    @property
    def c0(self) -> torch.Tensor:
        return self.component(0)

    @property
    def c1(self) -> torch.Tensor:
        return self.component(1)

    @property
    def c2(self) -> torch.Tensor:
        if self.component_count != 3:
            raise ValueError("A two-component Ciphertext has no c2")
        return self.component(2)

    @property
    def is_ntt_domain(self) -> bool:
        return self.polynomial_domain == "ntt"

    @property
    def is_coefficient_domain(self) -> bool:
        return self.polynomial_domain == "coefficient"

    @property
    def includes_p(self) -> bool:
        return self.modulus_basis == "QP"

    def assert_state(
        self,
        *,
        polynomial_domain: PolynomialDomain | None = None,
        residue_representation: ResidueRepresentation | None = None,
        modulus_basis: ModulusBasis | None = None,
        components: int | None = None,
    ) -> Ciphertext:
        expected: dict[str, tuple[Any, Any]] = {
            "polynomial_domain": (polynomial_domain, self.polynomial_domain),
            "residue_representation": (
                residue_representation,
                self.residue_representation,
            ),
            "modulus_basis": (modulus_basis, self.modulus_basis),
            "components": (components, self.component_count),
        }
        for name, (wanted, actual) in expected.items():
            if wanted is not None and wanted != actual:
                raise ValueError(
                    f"Invalid Ciphertext {name}: expected {wanted!r}, "
                    f"got {actual!r}"
                )
        return self

    def __getattr__(self, name: str) -> Any:
        # Reached only for fields that a pending operator result does not
        # store yet.
        pending = self.__dict__.get("_pending")
        if pending is None or name.startswith("__"):
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute {name!r}"
            )
        if name in ("scale", "prime_ids"):
            return getattr(pending, name)
        from fhelium.eager._operators import materialize

        materialize(self)
        return getattr(self, name)

    @property
    def device(self) -> torch.device:
        """Device of ``data``."""

        pending = self.__dict__.get("_pending")
        if pending is not None:
            return pending.raw.data.device
        return self.data.device

    def __copy__(self) -> Ciphertext:
        from fhelium.eager._operators import materialize

        materialize(self)
        result = object.__new__(type(self))
        vars(result).update(vars(self))
        vars(result).pop("_shadow", None)
        return result

    def __getstate__(self) -> dict[str, Any]:
        from fhelium.eager._operators import materialize

        materialize(self)
        state = dict(vars(self))
        state.pop("_engine", None)
        state.pop("_shadow", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        vars(self).update(state)

    def __add__(self, other: object) -> Ciphertext:
        from fhelium.eager import _operators

        return _operators.add(self, other)

    def __radd__(self, other: object) -> Ciphertext:
        from fhelium.eager import _operators

        return _operators.add(self, other)

    def __sub__(self, other: object) -> Ciphertext:
        from fhelium.eager import _operators

        return _operators.subtract(self, other)

    def __rsub__(self, other: object) -> Ciphertext:
        from fhelium.eager import _operators

        return _operators.rsubtract(self, other)

    def __mul__(self, other: object) -> Ciphertext:
        from fhelium.eager import _operators

        return _operators.multiply(self, other)

    def __rmul__(self, other: object) -> Ciphertext:
        from fhelium.eager import _operators

        return _operators.multiply(self, other)

    def __neg__(self) -> Ciphertext:
        from fhelium.eager import _operators

        return _operators.negate(self)

    def roll(self, shifts: int, dims: int | None = None) -> Ciphertext:
        r"""Rotate the slots as ``torch.roll(message, shifts, dims=-1)`` does.

        Slot $j$ of the result holds slot $(j-\text{shifts}) \bmod S$ of
        the message; ``dims`` may be omitted or name the slot axis (-1). The
        rotation key for the normalized step is selected from the Engine's
        keys, or added to them as the Engine permits.
        """

        from fhelium.eager import _operators

        _slot_axis(self, dims, "roll")
        return _operators.roll(self, shifts)

    def sum(self, dim: int | None = None, keepdim: bool = True) -> Ciphertext:
        r"""Sum the slots of each batch item; the total appears in every slot.

        A torch reference ``t.sum(-1, keepdim=True)`` broadcasts to the same
        slot vector. The sum adds rotations by $1, 2, \ldots, S/2$ for $S$
        slots, whose keys come from the Engine's keys. ``dim`` may be omitted
        or name the slot axis (-1); ``keepdim=False`` is unsupported because
        the result is a ciphertext of full slot vectors.
        """

        from fhelium.eager import _operators

        _slot_axis(self, dim, "sum")
        if not keepdim:
            raise ValueError("Ciphertext.sum keeps the slot axis")
        return _operators.slot_sum(self)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        operation = _TORCH_FUNCTIONS.get(func)
        if operation is None:
            return NotImplemented
        return operation(*args, **kwargs)

    def clone(self) -> Ciphertext:
        """Return a metadata-equivalent ciphertext with independent storage."""

        return self._with_resident_tensors((self.data.clone(),))

    @property
    def uniform_seed(self) -> tuple[torch.Tensor, SeedSpec] | None:
        r"""Seed rows and generator from which $c_1$ is generated, while ``data`` still holds that expansion.

        A secret-key encryption (:meth:`Engine.encrypt <fhelium.eager.Engine.encrypt>` with ``secret_key``) in the NTT domain sets $c_1$ to the expansion of int64 seed rows ``[batch, 6]`` $(w_0,\ldots,w_3,\mathrm{id},b)$ for flattened batch index $b$, under the :class:`~fhelium.values.SeedSpec` of its rows, as for a key-switching key. Serialization then stores $c_0$ and the seed rows. Any operation result, copy or in-place update of ``data`` holds an ordinary ciphertext, for which this is ``None``.
        """

        recorded = self._uniform_seed
        if recorded is None:
            return None
        rows, spec, data, version = recorded
        if data is not self.data or data._version != version:
            return None
        return rows, spec

    def _record_uniform_seed(self, rows: torch.Tensor, spec: SeedSpec) -> None:
        """Record that $c_1$ of the current ``data`` is the expansion of ``rows``."""

        self._uniform_seed = (rows, spec, self.data, self.data._version)

    def with_data(self, data: torch.Tensor) -> Ciphertext:
        """Construct the same semantic layout around replacement storage.

        The result shares the supplied ``data`` Tensor.
        """

        result = Ciphertext(
            data=data,
            scale=self.scale,
            prime_ids=self.prime_ids,
            polynomial_domain=self.polynomial_domain,
            modulus_basis=self.modulus_basis,
            residue_representation=self.residue_representation,
        )
        result._engine = self._engine
        return result

    @classmethod
    def _from_fields(
        cls,
        *,
        data: torch.Tensor,
        scale: float,
        prime_ids: tuple[int, ...],
        polynomial_domain: PolynomialDomain,
        modulus_basis: ModulusBasis,
        residue_representation: ResidueRepresentation,
        engine: Any = None,
    ) -> Self:
        """Assemble fields that an internal caller has already prepared."""

        result: Self = object.__new__(cls)
        if engine is not None:
            result._engine = engine
        result.data = data
        result.scale = scale
        result.prime_ids = prime_ids
        result.polynomial_domain = polynomial_domain
        result.modulus_basis = modulus_basis
        result.residue_representation = residue_representation
        return result

    @property
    def _resident_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.data,)

    def _with_resident_tensors(
        self, tensors: tuple[torch.Tensor, ...]
    ) -> Ciphertext:
        result = copy(self)
        result.data = tensors[0]
        return result

    def slice_limbs(self, start: int, stop: int) -> Ciphertext:
        """Return a storage-sharing RNS row interval and its prime IDs.

        ``[start, stop)`` indexes stored limb positions, not global prime IDs.
        Component and batch axes, scale, prime ids, and representation state are
        preserved; the result represents part of the same basis, not a rescaled
        value. In-place arithmetic also modifies the corresponding source rows.
        """

        if not 0 <= start < stop <= self.limb_count:
            raise ValueError(
                "Ciphertext limb slice must satisfy "
                f"0 <= start < stop <= {self.limb_count}; "
                f"got start={start}, stop={stop}"
            )
        result = self._with_resident_tensors((self.data[..., start:stop, :],))
        result.prime_ids = self.prime_ids[start:stop]
        return result

    @classmethod
    def stack_batch(
        cls, values: tuple[Ciphertext, ...] | list[Ciphertext]
    ) -> Ciphertext:
        """Allocate and copy compatible values into one new batch dimension.

        Stacking allocates a new Tensor. The new logical batch axis precedes any batch axes already owned by each value.

        The caller must ensure every value has the same effective key lineage,
        applying a key switch first when necessary.
        """

        if not values:
            raise ValueError(
                "Ciphertext.stack_batch requires at least one value"
            )
        first = values[0]
        if not isinstance(first, cls):
            # Values traced by fhelium.compile record their own stacking.
            return type(first).stack_batch(values)
        metadata = (
            "scale",
            "prime_ids",
            "polynomial_domain",
            "modulus_basis",
            "residue_representation",
        )
        for index, value in enumerate(values[1:], start=1):
            mismatches = [
                name
                for name in metadata
                if getattr(value, name) != getattr(first, name)
            ]
            if value.data.shape != first.data.shape:
                mismatches.append("data.shape")
            if value.data.dtype != first.data.dtype:
                mismatches.append("data.dtype")
            if value.data.device != first.data.device:
                mismatches.append("data.device")
            if mismatches:
                raise ValueError(
                    "Ciphertext.stack_batch received incompatible value at "
                    f"index {index}: mismatches={mismatches}"
                )
        return first._with_resident_tensors(
            (torch.stack(tuple(value.data for value in values), dim=1),)
        )

    def slice_batch(self, start: int, stop: int, *, dim: int = 0) -> Ciphertext:
        """Return a storage-sharing interval along one logical batch axis.

        ``[start, stop)`` must be a nonempty interval within the selected axis.
        ``dim`` indexes ``batch_shape`` and accepts negative dimensions. The
        axis is retained even for a one-item interval. Scale, prime IDs,
        and polynomial and residue representations are preserved. Mutations
        through the returned view also update the corresponding source data.
        """

        if not self.is_batched:
            raise ValueError("Cannot slice a batch axis of an unbatched value")
        logical_dim = dim if dim >= 0 else dim + len(self.batch_shape)
        if not 0 <= logical_dim < len(self.batch_shape):
            raise IndexError(
                f"Batch dimension {dim} is outside shape {tuple(self.batch_shape)}"
            )
        if not 0 <= start < stop <= self.batch_shape[logical_dim]:
            raise ValueError(
                "Ciphertext batch slice must satisfy "
                f"0 <= start < stop <= {self.batch_shape[logical_dim]}; "
                f"got start={start}, stop={stop}"
            )
        return self._with_resident_tensors(
            (self.data.narrow(logical_dim + 1, start, stop - start),)
        )

    def select_batch(self, index: int, *, dim: int = 0) -> Ciphertext:
        """Return a storage-sharing view selected from one batch axis."""

        if not self.is_batched:
            raise ValueError(
                "Cannot select a batch item from an unbatched value"
            )
        logical_dim = dim if dim >= 0 else dim + len(self.batch_shape)
        if not 0 <= logical_dim < len(self.batch_shape):
            raise IndexError(
                f"Batch dimension {dim} is outside shape "
                f"{tuple(self.batch_shape)}"
            )
        return self._with_resident_tensors(
            (self.data.select(logical_dim + 1, index),)
        )

    def unbind_batch(self, *, dim: int = 0) -> tuple[Ciphertext, ...]:
        """Return storage-sharing views along one logical batch axis."""

        if not self.is_batched:
            raise ValueError("Cannot unbind an unbatched Ciphertext")
        logical_dim = dim if dim >= 0 else dim + len(self.batch_shape)
        if not 0 <= logical_dim < len(self.batch_shape):
            raise IndexError(
                f"Batch dimension {dim} is outside shape "
                f"{tuple(self.batch_shape)}"
            )
        return tuple(
            self._with_resident_tensors((data,))
            for data in self.data.unbind(logical_dim + 1)
        )

    def replace_(self, other: Ciphertext) -> Ciphertext:
        """Replace this value without changing its Python object identity.

        The result aliases ``other.data``; prior aliases of ``self.data`` keep
        the old allocation. All observable CKKS state fields are replaced.
        """

        self.data = other.data
        self.scale = other.scale
        self.prime_ids = other.prime_ids
        self.polynomial_domain = other.polynomial_domain
        self.modulus_basis = other.modulus_basis
        self.residue_representation = other.residue_representation
        return self

    def __str__(self) -> str:
        position = ""
        if self._engine is not None:
            chain = self._engine.parameters.chain
            basis = self._engine._q_basis(self)
            if basis in chain:
                position = f"level={chain.level(basis)}, "
        return (
            "Ciphertext("
            f"{position}"
            f"rows={len(self.prime_ids)}, log2_scale={math.log2(self.scale):.6g}, scale={self.scale}, polynomial_domain={self.polynomial_domain!r}, "
            f"modulus_basis={self.modulus_basis!r}, components={self.component_count}, "
            f"batch_shape={tuple(self.batch_shape)}, "
            f"prime_ids={self.prime_ids}, shape={tuple(self.data.shape)})"
        )

    __repr__ = __str__


def _slot_axis(value: Any, dim: int | None, operation: str) -> None:
    if dim is None and value.is_batched:
        raise ValueError(
            f"Ciphertext.{operation} on a batch acts on the slot axis; pass -1"
        )
    if dim is not None and dim not in (-1, len(value.batch_shape)):
        raise ValueError(f"Ciphertext.{operation} acts on the slot axis (-1)")


def _torch_roll(input, shifts, dims=None):
    if isinstance(input, Ciphertext):
        return input.roll(shifts, dims)
    return NotImplemented


def _torch_sum(input, dim=None, keepdim=True, **kwargs):
    if isinstance(input, Ciphertext) and not kwargs:
        return input.sum(dim, keepdim)
    return NotImplemented


def _reflected(name: str):
    def operation(tensor, other, *args, **kwargs):
        if args or kwargs or not isinstance(other, Ciphertext):
            return NotImplemented
        return getattr(other, name)(tensor)

    return operation


_TORCH_FUNCTIONS = {
    torch.roll: _torch_roll,
    torch.Tensor.roll: _torch_roll,
    torch.sum: _torch_sum,
    torch.neg: lambda value: -value,
    torch.negative: lambda value: -value,
    torch.Tensor.__add__: _reflected("__radd__"),
    torch.Tensor.__radd__: _reflected("__radd__"),
    torch.Tensor.add: _reflected("__radd__"),
    torch.add: _reflected("__radd__"),
    torch.Tensor.__sub__: _reflected("__rsub__"),
    torch.Tensor.sub: _reflected("__rsub__"),
    torch.sub: _reflected("__rsub__"),
    torch.Tensor.__mul__: _reflected("__rmul__"),
    torch.Tensor.__rmul__: _reflected("__rmul__"),
    torch.Tensor.mul: _reflected("__rmul__"),
    torch.mul: _reflected("__rmul__"),
}
