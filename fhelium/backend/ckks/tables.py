"""Tensor views used by complete hybrid CKKS key-switch implementations."""

from __future__ import annotations

from fhelium.config import CkksParameters
from fhelium.config.ckks import Ring
from dataclasses import dataclass, field, replace
from collections.abc import Mapping
from fractions import Fraction
from typing import TYPE_CHECKING, cast
import torch
from fhelium.backend.rns.context import RnsContext
from fhelium.backend.rns.decomposition import key_decomposition_facts
from fhelium.backend.rns.layout import RnsLayout
from fhelium.backend.rns.tables import shared_parameter_views
from fhelium.native.wrapper import ckks_ops
from ._key_switch_preparation import key_switch_runtime_attributes

if TYPE_CHECKING:
    from fhelium.backend.ntt.context import NttContext


def encapsulation_parameters(
    parameters: CkksParameters,
    source_basis: tuple[int, ...],
    low_p_moduli: tuple[int, ...],
    return_prime: int,
    return_p_moduli: tuple[int, ...],
) -> tuple[CkksParameters, CkksParameters]:
    """Describe the low switch basis and guard-prime return basis.

    The low basis is the source Q basis with ``low_p_moduli``; the return
    basis is [guard, every chain prime] with ``return_p_moduli``.
    """
    ring: Ring = replace(parameters.ring, enforce_security_budget=False)

    def auxiliary(groups, p_moduli):
        return CkksParameters.suffix_chain(
            ring=ring,
            groups=groups,
            auxiliary=p_moduli,
            scale=parameters.chain.scales[-1],
        )

    return (
        auxiliary((parameters.moduli_of(source_basis),), low_p_moduli),
        auxiliary(
            ((return_prime,), parameters.moduli_of(parameters.chain.prime_ids)),
            return_p_moduli,
        ),
    )


def prepare_encapsulated_raise_operands(
    rns_context,
    ntt_context,
    *,
    source_basis: tuple[int, ...],
    target_basis: tuple[int, ...],
    low_p_moduli: tuple[int, ...],
    return_prime: int,
    return_p_moduli: tuple[int, ...],
    rounding: str,
) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
    """Prepare low key-switch, centered extension and return-quotient tables.

    The return hint uses [guard, Q, P] rows and one digit. Its relation is
    H0+H1*s = guard*P*t+e; quotient row order is [Q, guard, P]. Neither
    preparation context is retained by the returned numerical operands.
    """

    low_parameters, return_parameters = encapsulation_parameters(
        rns_context.parameters,
        source_basis,
        low_p_moduli,
        return_prime,
        return_p_moduli,
    )
    parameters = rns_context.parameters
    policy = ntt_context.ntt_backend_name
    target_ids = target_basis
    names, values = ckks_ops.encapsulation_table_set(
        rns_context.rns_parameter_tensor,
        list(parameters.primes),
        parameters.ring.logN,
        policy,
        parameters.chain.scales[-1],
        list(parameters.moduli_of(source_basis)),
        list(low_p_moduli),
        return_prime,
        list(return_p_moduli),
        list(parameters.moduli_of(parameters.chain.prime_ids)),
        list(target_ids),
        rounding,
    )
    tensors = shared_parameter_views(
        rns_context, dict(zip(names, values, strict=True))
    )
    tensors["return_parameters"] = tensors["return_forward_0"]
    low_basis = low_parameters.chain[-1]
    low_facts = key_decomposition_facts(
        low_parameters,
        low_basis,
        tuple(range(len(low_parameters.primes))),
        tuple(
            spec.prime_ids
            for spec in RnsLayout.from_parameters(low_parameters).digit_specs(
                low_basis
            )
        ),
    )
    low_facts.update(
        moddown_rounding=rounding,
        basis_conversion="exact",
        ntt_backend=policy,
    )
    facts = {
        "low_" + name: value
        for name, value in key_switch_runtime_attributes(low_facts).items()
    }
    q_count = len(parameters.chain.prime_ids)
    facts.update(
        ntt_backend=policy,
        q_count=q_count,
        target_row_start=target_ids[0],
        target_row_count=len(target_ids),
        return_drop_count=len(return_p_moduli) + 1,
        moddown_rounding=rounding,
    )
    return tensors, facts


@dataclass(frozen=True)
class KeySwitchTables:
    """Own the tables used by hybrid CKKS key switching."""

    rns_context: RnsContext
    ntt_context: NttContext | None
    _tensor_views: dict[
        tuple[object, ...], tuple[dict[str, torch.Tensor], dict[str, object]]
    ] = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if (
            self.ntt_context is not None
            and self.ntt_context.rns_context is not self.rns_context
        ):
            raise ValueError(
                "Key-switch NTT context composes another RNS context"
            )

    @property
    def device(self) -> torch.device:
        return self.rns_context.device

    def _native_tables(
        self,
        q_ids: tuple[int, ...],
        p_ids: tuple[int, ...],
        digits: tuple[tuple[int, int, int], ...],
        *,
        basis_conversion: str,
        moddown_rounding: str,
        rescale: bool = False,
        drop_ids: tuple[int, ...] = (),
        target_ids: tuple[int, ...] = (),
        rescale_rounding: str = "nearest",
    ) -> dict[str, torch.Tensor]:
        rns = self.rns_context
        names, values = ckks_ops.key_switch_table_set(
            rns.rns_parameter_tensor,
            list(rns.parameters.primes),
            rns.parameters.ring.logN,
            list(q_ids),
            list(p_ids),
            [value for digit in digits for value in digit],
            basis_conversion,
            moddown_rounding,
            rescale,
            list(drop_ids),
            list(target_ids),
            rescale_rounding,
        )
        return shared_parameter_views(
            rns, dict(zip(names, values, strict=True))
        )

    def moddown_tensor_operands(
        self,
        q_ids: tuple[int, ...],
        p_ids: tuple[int, ...],
        *,
        rounding: str = "nearest",
        basis_conversion: str = "exact",
    ) -> dict[str, torch.Tensor]:
        """Prepare quotient data for the represented ordered Q and P rows.

        ``basis_conversion="normalized_crt"`` adds the ``moddown_crt_`` centered
        quotient tables, which replace the exact remainder of the P rows.
        """
        normalized = basis_conversion == "normalized_crt"
        token = ("moddown", q_ids, p_ids, rounding, normalized)
        if token in self._tensor_views:
            return self._tensor_views[token][0]
        tensors = self._native_tables(
            q_ids,
            p_ids,
            (),
            basis_conversion=basis_conversion,
            moddown_rounding=rounding,
        )
        self._tensor_views[token] = (tensors, {})
        return tensors

    def tensor_operands(
        self,
        basis: tuple[int, ...],
        *,
        moddown_rounding: str = "nearest",
        basis_conversion: str = "exact",
        rescale: bool = False,
        rescale_rounding: str = "nearest",
        output_domain: str = "coefficient",
        key_prime_ids: tuple[int, ...] | None = None,
        digit_prime_ids: tuple[tuple[int, ...], ...] | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
        """Expose the selected digit-lift tables and active key digit ranges.

        Returned data can populate ordinary Tensor materials of a compiled function. No
        execution resource object is needed to consume these table views.
        """
        if basis_conversion not in {"exact", "crt", "normalized_crt"}:
            raise ValueError(
                "basis_conversion must be exact, crt, or normalized_crt"
            )
        cache_key = (
            basis,
            moddown_rounding,
            basis_conversion,
            rescale,
            rescale_rounding if rescale else None,
            output_domain if rescale else None,
            key_prime_ids,
            digit_prime_ids,
        )
        if cache_key in self._tensor_views:
            return self._tensor_views[cache_key]
        rns = self.rns_context
        if digit_prime_ids is None:
            if key_prime_ids is not None:
                raise ValueError(
                    "Key digit supports are required with key prime rows"
                )
            digit_prime_ids = tuple(
                spec.prime_ids
                for spec in rns.rns_layout.digit_specs(rns.parameters.chain[-1])
            )
        if key_prime_ids is None:
            key_prime_ids = rns.rns_layout.qp_prime_ids
        facts = key_decomposition_facts(
            rns.parameters, basis, key_prime_ids, digit_prime_ids
        )
        facts["moddown_rounding"] = moddown_rounding
        q_ids = cast(tuple[int, ...], facts["q_prime_ids"])
        p_ids = cast(tuple[int, ...], facts["p_prime_ids"])
        qp_ids = cast(tuple[int, ...], facts["qp_prime_ids"])
        digits = cast(tuple[tuple[int, int, int], ...], facts["digits"])
        drop_ids: tuple[int, ...] = ()
        target_ids: tuple[int, ...] = ()
        if rescale:
            from fhelium.backend.rns._preparation import joint_rescale_facts

            joint = joint_rescale_facts(rns.parameters, q_ids)
            drop_ids = cast(tuple[int, ...], joint["joint_drop_prime_ids"])
            target_ids = cast(tuple[int, ...], joint["joint_target_prime_ids"])
            facts.update(
                joint,
                rescale_rounding=rescale_rounding,
                output_domain=output_domain,
            )
        tensors = self._native_tables(
            q_ids,
            p_ids,
            digits,
            basis_conversion=basis_conversion,
            moddown_rounding=moddown_rounding,
            rescale=rescale,
            drop_ids=drop_ids,
            target_ids=target_ids,
            rescale_rounding=rescale_rounding,
        )
        if self.ntt_context is not None:
            transforms = [
                (basis, ids, inverse)
                for basis, ids in (("q", q_ids), ("qp", qp_ids), ("p", p_ids))
                for inverse in (False, True)
            ]
            if rescale:
                transforms = [
                    ("q", q_ids, True),
                    ("qp", qp_ids, False),
                    ("joint_dropped", (*drop_ids, *p_ids), True),
                    (
                        "joint_remaining",
                        target_ids,
                        output_domain == "coefficient",
                    ),
                ]
            for label, ids, inverse in transforms:
                direction = "inverse" if inverse else "forward"
                for index, tensor in enumerate(
                    self.ntt_context.tensor_operands(ids, inverse=inverse)
                ):
                    tensors[f"{label}_{direction}_{index}"] = tensor
        facts["basis_conversion"] = basis_conversion
        if self.ntt_context is not None:
            facts["ntt_backend"] = self.ntt_context.ntt_backend_name
        self._tensor_views[cache_key] = (tensors, facts)
        return tensors, facts


@dataclass(frozen=True)
class RotationSumTables:
    r"""Tensor operands for a shared QP key-product sum and its quotient.

    Without rescaling, the ``sum_`` tables divide the QP sum by P. With
    rescaling, the ``joint_`` tables divide it by $PD$ and restore the primes
    $R$ that the next chain basis adds, so that the output basis is the next
    chain basis and the actual scale is divided by ``rescale_divisor`` $=D/R$.
    """

    tensors: Mapping[str, torch.Tensor]
    attributes: Mapping[str, object]
    rescale_divisor: Fraction

    def tensor_operands(self) -> dict[str, torch.Tensor]:
        """Return numerical operands without retaining a preparation owner."""
        return dict(self.tensors)


def prepare_rotation_sum_tables(
    tables: KeySwitchTables,
    basis: tuple[int, ...],
    *,
    rescale: bool = False,
    rounding: str = "nearest",
    basis_conversion: str = "exact",
    key_prime_ids: tuple[int, ...] | None = None,
    digit_prime_ids: tuple[tuple[int, ...], ...] | None = None,
) -> RotationSumTables:
    """Prepare ordinary numerical data; key material remains caller supplied.

    The rescaling quotient is the joint ModDown and rescale of a
    relinearization with rescale, with ``rounding`` for both divisions.
    """
    if rounding not in {"floor", "nearest"}:
        raise ValueError(
            "Rotation-sum quotient rounding must be floor or nearest"
        )
    rns = tables.rns_context
    parameters = rns.parameters
    base, facts = tables.tensor_operands(
        basis,
        moddown_rounding=rounding,
        basis_conversion=basis_conversion,
        key_prime_ids=key_prime_ids,
        digit_prime_ids=digit_prime_ids,
    )
    tensors = dict(base)
    if rescale:
        joint, facts = tables.tensor_operands(
            basis,
            moddown_rounding=rounding,
            basis_conversion=basis_conversion,
            rescale=True,
            rescale_rounding=rounding,
            key_prime_ids=key_prime_ids,
            digit_prime_ids=digit_prime_ids,
        )
        tensors.update(
            (name, tensor)
            for name, tensor in joint.items()
            if name.startswith("joint_")
        )
    else:
        names, values = ckks_ops.rotation_sum_table_set(
            rns.rns_parameter_tensor,
            list(parameters.primes),
            parameters.ring.logN,
            list(cast(tuple[int, ...], facts["q_prime_ids"])),
            list(cast(tuple[int, ...], facts["p_prime_ids"])),
            rounding,
        )
        tensors.update(zip(names, values, strict=True))
        tensors["sum_quotient_parameters"] = base["qp_parameters"]
    return RotationSumTables(
        tensors=tensors,
        attributes={
            **key_switch_runtime_attributes(facts),
            "moddown_rounding": rounding,
        },
        rescale_divisor=parameters.rescale_divisor(basis)
        if rescale
        else Fraction(1),
    )
