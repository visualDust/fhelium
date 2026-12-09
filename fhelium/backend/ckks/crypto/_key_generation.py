"""CKKS secret, public, rotation, conjugation, and key-switch key generation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from typing import NotRequired, TypeAlias, TypedDict, cast


import torch

from fhelium.config import CkksParameters
from fhelium.values import (
    ConjugationKey,
    KeySwitchKey,
    ModulusBasis,
    PolynomialDomain,
    PublicKey,
    RelinearizationKey,
    ResidueRepresentation,
    RotationKey,
    SecretKey,
    SeedSpec,
)
from fhelium.utils.rotation import rotation_galois_element
from fhelium.errors import (
    PolynomialDomainError,
    ResidueRepresentationError,
    SecretKeyModulusBasisError,
)
from fhelium.native.tables import table_slots
from fhelium.native.wrapper import ckks_ops, rns_ops
from fhelium.backend.ntt.context import NttContext
from fhelium.backend.rns.context import RnsContext
from fhelium.backend.rns.decomposition import _partition_q_digits
from fhelium.backend.rns.layout import RnsLayout
from fhelium.values._validation import validate_prime_ids
from fhelium.backend.random.stream import (
    RandomStream,
    advance_,
    expand_seed_rows,
    seed_rows,
)

_KeySwitchArguments: TypeAlias = tuple[
    list[torch.Tensor | None],
    torch.Tensor,
    torch.Tensor,
    str,
    list[int],
    list[int],
    list[int],
    torch.Tensor | None,
    torch.Tensor | None,
]
"""Native key-generation arguments after the secret-key operands: positional ring tables, seed, CDT table, NTT backend, Q row indices, digit sizes, P row indices, and optional uniform/error samples. Row indices address the resource tables and secret-key tensors, while key metadata carries pool prime ids."""


class _KeySwitchKeyLayout(TypedDict):
    """KeySwitchKey fields describing the generated layout and, for seeded keys, the seed."""

    prime_ids: tuple[int, ...]
    digit_prime_ids: tuple[tuple[int, ...], ...]
    polynomial_domain: PolynomialDomain
    modulus_basis: ModulusBasis
    residue_representation: ResidueRepresentation
    seed: NotRequired[torch.Tensor]
    seed_spec: NotRequired[SeedSpec]


def key_switch_key_layout(
    parameters: CkksParameters,
    rns_layout: RnsLayout,
    *,
    source_basis: Sequence[int] | None = None,
    digit_prime_ids: tuple[tuple[int, ...], ...] | None = None,
    p_prime_ids: tuple[int, ...] | None = None,
) -> _KeySwitchKeyLayout:
    """Return the prime rows, digit partition and state of a key-switch key generated for the Q basis ``source_basis`` (the first chain basis when omitted).

    Omitting both layout arguments uses ``parameters.key_layout(source_basis)``. With a supplied P, omitted digits use consecutive greedy runs below its product; supplied digits with omitted P use the spare primes of the pool.
    """
    active_q = (
        parameters.chain[-1] if source_basis is None else tuple(source_basis)
    )
    if p_prime_ids is None and digit_prime_ids is None:
        default = parameters.key_layout(active_q)
        p_prime_ids, digit_prime_ids = (
            default.auxiliary_ids,
            default.digit_prime_ids,
        )
    selected_p = (
        parameters.spare_prime_ids
        if p_prime_ids is None
        else validate_prime_ids(
            p_prime_ids,
            value_name="Key auxiliary basis",
            require_increasing=False,
        )
    )
    if any(i >= len(parameters.primes) for i in selected_p) or set(
        selected_p
    ).intersection(active_q):
        raise ValueError(
            "Key auxiliary rows must be pool primes outside the source Q basis"
        )
    p_moduli = tuple(parameters.primes[i] for i in selected_p)
    if digit_prime_ids is None:
        digit_prime_ids = _partition_q_digits(
            active_q,
            parameters.moduli_of(active_q),
            p_moduli,
        )
    elif (
        any(not rows for rows in digit_prime_ids)
        or tuple(i for rows in digit_prime_ids for i in rows) != active_q
    ):
        raise ValueError("Key digits must partition the Q rows in order")
    return {
        "prime_ids": (*active_q, *selected_p),
        "digit_prime_ids": tuple(tuple(rows) for rows in digit_prime_ids),
        "polynomial_domain": "ntt",
        "modulus_basis": "QP",
        "residue_representation": "montgomery",
    }


@dataclass(frozen=True)
class KeyGenerationResource:
    """Bind context, arithmetic, and random resources for one key device."""

    parameters: CkksParameters
    rng: RandomStream
    rns_context: RnsContext
    ntt_context: NttContext
    _tables: dict[object, object] = field(
        default_factory=dict, compare=False, repr=False
    )

    def __post_init__(self) -> None:
        if self.rns_context.parameters != self.parameters:
            raise ValueError(
                "Key-generation RNS context differs from its CKKS configuration"
            )
        if self.ntt_context.rns_context is not self.rns_context:
            raise ValueError(
                "Key-generation NTT context composes another RNS context"
            )
        if self.rng.device != self.device:
            raise ValueError(
                "Key-generation random stream must own exactly its device"
            )

    @classmethod
    def create(
        cls,
        *,
        parameters: CkksParameters,
        rng: RandomStream,
        rns_context: RnsContext,
        ntt_context: NttContext,
    ) -> KeyGenerationResource:
        """Bind key-generation resources on one concrete context device."""

        return cls(parameters, rng, rns_context, ntt_context)

    def for_parameters(
        self, parameters: CkksParameters, *, dtype: torch.dtype | None = None
    ) -> KeyGenerationResource:
        """Prepare another modulus basis on this device and random stream."""
        if parameters.ring.N != self.parameters.ring.N:
            raise ValueError(
                "Key basis conversion requires the same ring degree"
            )
        rns = RnsContext(parameters, device=self.device, dtype=dtype)
        ntt = NttContext(rns, ntt_backend=self.ntt_context.ntt_backend_name)
        return KeyGenerationResource.create(
            parameters=parameters,
            rng=self.rng,
            rns_context=rns,
            ntt_context=ntt,
        )

    @property
    def device(self) -> torch.device:
        """Return the concrete device shared by all key-generation resources."""

        return self.rns_context.device

    @property
    def ntt_backend(self) -> str:
        """Return the NTT policy name of the native key-generation calls."""

        return self.ntt_context.ntt_backend_name

    def tables(
        self, prime_ids: tuple[int, ...], basis: str = ""
    ) -> dict[str, torch.Tensor]:
        """Return the parameters and NTT schedules of ``prime_ids``.

        An empty ``basis`` names them ``parameters``, ``forward_{i}`` and
        ``inverse_{i}``; another basis prefixes the schedule names with it.
        """
        key = ("tables", prime_ids, basis)
        tables = self._tables.get(key)
        if tables is None:
            prefix = f"{basis}_" if basis else ""
            tables = {}
            if not basis:
                tables["parameters"] = (
                    self.rns_context.rns_parameters_for_prime_ids(prime_ids)
                )
            for direction in ("forward", "inverse"):
                operands = self.ntt_context.tensor_operands(
                    prime_ids, inverse=direction == "inverse"
                )
                tables.update(
                    (f"{prefix}{direction}_{i}", value)
                    for i, value in enumerate(operands)
                )
            self._tables[key] = tables
        return cast(dict[str, torch.Tensor], tables)

    def source_product(
        self, p_moduli: tuple[int, ...], multiplier: int
    ) -> torch.Tensor:
        r"""Return $(m \prod P) R \bmod q_i$ for every Q row."""
        key = ("source_product", p_moduli, multiplier)
        product = self._tables.get(key)
        if product is None:
            factors = [*p_moduli, *([multiplier] if multiplier != 1 else [])]
            product = rns_ops.product_residues(
                factors,
                list(
                    self.parameters.moduli_of(self.parameters.chain.prime_ids)
                ),
                1,
                True,
                self.rns_context.dtype,
            ).to(self.device)
            self._tables[key] = product
        return cast(torch.Tensor, product)


class CkksKeyGenerator:
    r"""Construct CKKS keys from caller-supplied device resources and secret relations.

    Key payloads use configured integral dtype and prime-row order. Secret-key
    data is ``[limb, ntt_index]``; public keys are
    ``[key_component, limb, ntt_index]``; key-switch keys are
    ``[key_digit, key_component, limb, ntt_index]``. Returned keys are always
    NTT/Montgomery/lazy at the full-chain basis in the stated Q or QP basis and own their
    payload storage. Local ``digit_index`` is resolved to stable
    ``key_digit_index`` before key tensor indexing. Generated key-switching
    keys carry a seed; ``expand_keys`` selects whether they also hold the
    expanded uniform component.
    """

    def __init__(self, *, expand_keys: bool = True) -> None:
        self.expand_keys = expand_keys

    @staticmethod
    def _require_ntt_montgomery_secret_key(
        resources: KeyGenerationResource,
        secret_key: SecretKey,
        *,
        operation: str,
    ) -> None:
        if secret_key.data.size(-1) != resources.parameters.ring.N:
            raise ValueError(
                "SecretKey polynomial degree does not match key generator: "
                f"{secret_key.data.size(-1)} != {resources.parameters.ring.N}"
            )
        if secret_key.data.device != resources.device:
            raise ValueError(
                "SecretKey device does not match key generator: "
                f"{secret_key.data.device} != {resources.device}"
            )
        expected_prime_ids = (
            resources.rns_context.rns_layout.qp_prime_ids
            if secret_key.modulus_basis == "QP"
            else resources.rns_context.rns_layout.q_prime_ids
        )
        if secret_key.prime_ids != expected_prime_ids:
            raise ValueError(
                "SecretKey local RNS structure differs from the key generator: "
                f"{secret_key.prime_ids} != {expected_prime_ids}"
            )
        if secret_key.polynomial_domain != "ntt":
            raise PolynomialDomainError(
                value_name=f"SecretKey for {operation}",
                expected="ntt",
                actual=secret_key.polynomial_domain,
            )
        if secret_key.residue_representation != "montgomery":
            raise ResidueRepresentationError(
                value_name=f"SecretKey for {operation}",
                expected="montgomery",
                actual=secret_key.residue_representation,
            )

    @staticmethod
    def _require_qp_secret_key(
        resources: KeyGenerationResource,
        secret_key: SecretKey,
        *,
        operation: str,
    ) -> None:
        CkksKeyGenerator._require_ntt_montgomery_secret_key(
            resources,
            secret_key,
            operation=operation,
        )
        if secret_key.modulus_basis != "QP":
            raise SecretKeyModulusBasisError(
                operation=operation,
                expected="QP",
                actual=secret_key.modulus_basis,
            )

    def convert_secret_key(
        self,
        resources: KeyGenerationResource,
        target: KeyGenerationResource,
        secret_key: SecretKey,
    ) -> SecretKey:
        r"""Re-express the centered secret polynomial in another RNS basis.

        Inverse NTT, centered CRT extension and target NTT preserve the
        polynomial modulo the target primes. The original source basis defines
        its centered representative. Destination storage and Montgomery radix
        belong to target; no sampling or input mutation occurs.
        """
        from fhelium.backend.rns.tables import centered_basis_extension_tables

        self._require_ntt_montgomery_secret_key(
            resources, secret_key, operation="Secret-key basis conversion"
        )
        if (
            resources.parameters.ring.N != target.parameters.ring.N
            or resources.device != target.device
        ):
            raise ValueError(
                "Secret-key basis conversion requires one ring and device"
            )
        work_dtype = (
            torch.int64
            if torch.int64
            in (resources.rns_context.dtype, target.rns_context.dtype)
            else torch.int32
        )
        work_source = resources.rns_context
        if work_source.dtype != work_dtype:
            work_source = RnsContext(
                resources.parameters, device=resources.device, dtype=work_dtype
            )
        work_target = target.rns_context
        if work_target.dtype != work_dtype:
            work_target = RnsContext(
                target.parameters, device=target.device, dtype=work_dtype
            )
        target_ids = target.rns_context.rns_layout.qp_prime_ids
        tables = {
            **resources.tables(secret_key.prime_ids, "source"),
            **target.tables(target_ids, "target"),
            **centered_basis_extension_tables(
                work_source, work_target, secret_key.prime_ids, target_ids
            ),
        }
        data = ckks_ops.convert_secret_key(
            secret_key.data,
            table_slots("secret_conversion", tables),
            resources.ntt_backend,
        )
        return SecretKey(
            data=data,
            prime_ids=target_ids,
            distribution=secret_key.distribution,
        )

    def prepare_secret_key(
        self,
        resources: KeyGenerationResource,
        coefficients: torch.Tensor,
        *,
        modulus_basis: ModulusBasis = "QP",
    ) -> SecretKey:
        r"""Lift caller-supplied integer coefficients and compute NTT(s)R.

        ``coefficients`` has shape ``[N]`` on the resource device and uses an
        integral dtype. The returned key owns Q or QP storage. This operation
        does not sample, infer a secret distribution, or alter the source.
        """
        if modulus_basis not in ("Q", "QP"):
            raise ValueError(f"Unsupported modulus_basis: {modulus_basis!r}")
        if coefficients.shape != (resources.parameters.ring.N,):
            raise ValueError("Secret coefficients must have shape [N]")
        if coefficients.dtype not in (torch.int32, torch.int64):
            raise TypeError("Secret coefficients must use int32 or int64")
        if coefficients.device != resources.device:
            raise ValueError(
                "Secret coefficients and resources must share a device"
            )
        key_rows = (
            resources.rns_context.rns_layout.qp_prime_ids
            if modulus_basis == "QP"
            else resources.rns_context.rns_layout.q_prime_ids
        )
        tables = resources.tables(key_rows)
        data = ckks_ops.prepare_secret_key(
            coefficients,
            table_slots("ring", tables),
            resources.ntt_backend,
        )
        return SecretKey(
            data=data,
            prime_ids=key_rows,
            polynomial_domain="ntt",
            modulus_basis=modulus_basis,
            residue_representation="montgomery",
        )

    def create_secret_key(
        self,
        resources: KeyGenerationResource,
        *,
        modulus_basis: ModulusBasis = "QP",
        hamming_weight: int | None = None,
    ) -> SecretKey:
        r"""Sample ternary s and return its full-chain NTT/Montgomery RNS.

        With no weight, coefficients are independent uniform {-1,0,1}. A
        supplied h selects an h-element support by the smallest 127-bit
        random labels, with independent uniform signs. Both samplers consume
        one nonce of the device's random stream.
        The output owns [limb, ntt_index] storage on its resource device.
        """
        if modulus_basis not in ("Q", "QP"):
            raise ValueError(f"Unsupported modulus_basis: {modulus_basis!r}")
        n = resources.parameters.ring.N
        if hamming_weight is not None and (
            not isinstance(hamming_weight, int) or not 0 <= hamming_weight <= n
        ):
            raise ValueError("hamming_weight must be an integer in [0, N]")
        key_rows = (
            resources.rns_context.rns_layout.qp_prime_ids
            if modulus_basis == "QP"
            else resources.rns_context.rns_layout.q_prime_ids
        )
        tables = resources.tables(key_rows)
        data = ckks_ops.create_secret_key(
            n,
            table_slots("ring", tables),
            resources.rng.seed,
            resources.ntt_backend,
            hamming_weight,
        )
        advance_(resources.rng.seed)
        return SecretKey(
            data=data,
            prime_ids=key_rows,
            polynomial_domain="ntt",
            modulus_basis=modulus_basis,
            residue_representation="montgomery",
            distribution={
                "name": (
                    "uniform_ternary"
                    if hamming_weight is None
                    else "sparse_ternary"
                ),
                "hamming_weight": hamming_weight,
            },
        )

    def create_public_key(
        self,
        resources: KeyGenerationResource,
        secret_key: SecretKey,
        *,
        modulus_basis: ModulusBasis = "Q",
        uniform_component: torch.Tensor | None = None,
        uniform_seed: torch.Tensor | None = None,
        error_coefficients: torch.Tensor | None = None,
    ) -> PublicKey:
        r"""Generate ``(k_0,k_1)`` satisfying $k_0+k_1s=e$ modulo the basis.

        Output is integral ``[key_component=2, limb, ntt_index]`` in
        full-chain NTT/Montgomery form with Q or QP rows. ``secret_key``
        and optional sampled uniform/error coefficients are read-only and
        never alias the returned stacked tensor. When error coefficients are
        omitted, the generator samples its configured discrete Gaussian.
        Each sampled component consumes one nonce, error first. A
        ``uniform_seed`` ``[5]`` sets $k_1$ to the expansion of its seed row
        $(w_0,\ldots,w_3,\mathrm{id},0)$ on the key rows, and the key
        carries that seed.
        """

        if modulus_basis not in ("Q", "QP"):
            raise ValueError(f"Unsupported modulus_basis: {modulus_basis!r}")
        include_p = modulus_basis == "QP"
        if include_p:
            self._require_qp_secret_key(
                resources,
                secret_key,
                operation="Public-key generation on the QP basis",
            )
        else:
            self._require_ntt_montgomery_secret_key(
                resources,
                secret_key,
                operation="Public-key generation",
            )
        if error_coefficients is not None:
            if error_coefficients.shape != (resources.parameters.ring.N,):
                raise ValueError(
                    "Public-key error coefficients must have shape "
                    f"[{resources.parameters.ring.N}]"
                )
            if error_coefficients.dtype != resources.rns_context.dtype:
                raise TypeError(
                    "Public-key error coefficients have another dtype"
                )
            if error_coefficients.device != resources.device:
                raise ValueError(
                    "Public-key error coefficients are on another device"
                )
        key_rows = (
            resources.rns_context.rns_layout.qp_prime_ids
            if include_p
            else resources.rns_context.rns_layout.q_prime_ids
        )
        seed: dict[str, object] = {}
        if uniform_seed is not None:
            if uniform_component is not None:
                raise ValueError(
                    "Give either a uniform component or a uniform seed"
                )
            rows = seed_rows(uniform_seed.to(resources.device), 1)
            spec = SeedSpec(
                moduli=tuple(resources.parameters.primes[i] for i in key_rows)
            )
            uniform_component = expand_seed_rows(
                rows,
                spec.moduli,
                resources.parameters.ring.N,
                resources.rns_context.dtype,
                spec.rounds,
            )[0]
            seed = {"seed": rows, "seed_spec": spec}
        tables = resources.tables(key_rows)
        public_key_data = ckks_ops.create_public_key(
            secret_key.data,
            table_slots("ring", tables),
            resources.rng.seed,
            resources.rng.cdt_table,
            resources.ntt_backend,
            uniform_component,
            error_coefficients,
        )
        advance_(
            resources.rng.seed,
            (uniform_component is None) + (error_coefficients is None),
        )
        return PublicKey(
            data=public_key_data,
            prime_ids=key_rows,
            polynomial_domain="ntt",
            modulus_basis=modulus_basis,
            residue_representation="montgomery",
            **seed,  # type: ignore[arg-type]
        )

    def _key_switch_layout(
        self,
        resources: KeyGenerationResource,
        *,
        source_basis: Sequence[int] | None,
        digit_prime_ids: tuple[tuple[int, ...], ...] | None,
        p_prime_ids: tuple[int, ...] | None,
        source_multiplier: int,
        uniform_component_by_key_digit: torch.Tensor | None,
        error_coefficients_by_key_digit: torch.Tensor | None,
        uniform_seed: torch.Tensor | None = None,
    ) -> tuple[_KeySwitchArguments, _KeySwitchKeyLayout]:
        """Select the key rows and digits; return native arguments and metadata.

        A ``uniform_seed`` ``[5]`` becomes the digits' uniform components on the key rows and the seed of the returned layout.
        """
        metadata = key_switch_key_layout(
            resources.parameters,
            resources.rns_context.rns_layout,
            source_basis=source_basis,
            digit_prime_ids=digit_prime_ids,
            p_prime_ids=p_prime_ids,
        )
        digit_prime_ids = metadata["digit_prime_ids"]
        active_q_count = sum(map(len, digit_prime_ids))
        selected_p = metadata["prime_ids"][active_q_count:]
        active_q = tuple(metadata["prime_ids"][:active_q_count])
        p_moduli = tuple(resources.parameters.primes[i] for i in selected_p)
        if (
            error_coefficients_by_key_digit is not None
            and error_coefficients_by_key_digit.shape
            != (len(digit_prime_ids), resources.parameters.ring.N)
        ):
            raise ValueError(
                "Key-switch error coefficients must have shape "
                f"[{len(digit_prime_ids)}, {resources.parameters.ring.N}]"
            )
        all_rows = resources.rns_context.rns_layout.qp_prime_ids
        if uniform_seed is not None:
            if uniform_component_by_key_digit is not None:
                raise ValueError(
                    "Give either uniform components or a uniform seed"
                )
            key_rows = metadata["prime_ids"]
            rows = seed_rows(
                uniform_seed.to(resources.device), len(digit_prime_ids)
            )
            spec = SeedSpec(
                moduli=tuple(resources.parameters.primes[i] for i in key_rows)
            )
            expanded = expand_seed_rows(
                rows,
                spec.moduli,
                resources.parameters.ring.N,
                resources.rns_context.dtype,
                spec.rounds,
            )
            uniform_component_by_key_digit = expanded.new_zeros(
                (
                    len(digit_prime_ids),
                    len(all_rows),
                    resources.parameters.ring.N,
                )
            )
            uniform_component_by_key_digit.index_copy_(
                1,
                torch.tensor(
                    [all_rows.index(i) for i in key_rows],
                    device=resources.device,
                ),
                expanded,
            )
            metadata["seed"] = rows
            metadata["seed_spec"] = spec
        tables = {
            **resources.tables(all_rows),
            "source_product": resources.source_product(
                p_moduli, source_multiplier
            ),
        }
        arguments = (
            table_slots("ring", tables),
            resources.rng.seed,
            resources.rng.cdt_table,
            resources.ntt_backend,
            [all_rows.index(i) for i in active_q],
            [len(rows) for rows in digit_prime_ids],
            [all_rows.index(i) for i in selected_p],
            uniform_component_by_key_digit,
            error_coefficients_by_key_digit,
        )
        return arguments, metadata

    def _key(
        self,
        cls: type[KeySwitchKey],
        resources: KeyGenerationResource,
        result: tuple[torch.Tensor, torch.Tensor | None, list[int], int],
        arguments: _KeySwitchArguments,
        metadata: _KeySwitchKeyLayout,
        *,
        distribution: dict[str, str | int | None] | None,
        **extra: object,
    ) -> KeySwitchKey:
        """Wrap a native key, advance the stream, and compact it unless expanded."""
        data, seed, moduli, rounds = result
        digits = len(metadata["digit_prime_ids"])
        advance_(
            resources.rng.seed,
            (arguments[-2] is None) + digits * (arguments[-1] is None),
        )
        if "seed" in metadata:
            seed = metadata["seed"]
        elif seed is not None:
            metadata = {
                **metadata,
                "seed": seed,
                "seed_spec": SeedSpec(moduli=tuple(moduli), rounds=rounds),
            }
        key = cls(data=data, distribution=distribution, **metadata, **extra)
        return key if self.expand_keys or seed is None else key.compact()

    def create_key_switch_key(
        self,
        resources: KeyGenerationResource,
        source_secret_key: SecretKey,
        destination_secret_key: SecretKey,
        *,
        uniform_component_by_key_digit: torch.Tensor | None = None,
        digit_prime_ids: tuple[tuple[int, ...], ...] | None = None,
        p_prime_ids: tuple[int, ...] | None = None,
        source_basis: Sequence[int] | None = None,
        source_multiplier: int = 1,
        error_coefficients_by_key_digit: torch.Tensor | None = None,
        uniform_seed: torch.Tensor | None = None,
    ) -> KeySwitchKey:
        r"""Create a hybrid-RNS key from source to destination secret relation.

        Each hybrid digit is constructed through a public-key encryption.

        Stable key digit $d$ satisfies, on that digit's embedded source rows,
        $k_{d,0}+k_{d,1}s_{\mathrm{dst}}=P m s_{\mathrm{src}}+e_d$.
        Here m is source_multiplier. Caller-supplied digit_prime_ids partition
        the active Q rows in order; omission partitions active Q into
        consecutive digits whose products are below P.
        Execution must use the same digit partition and source relation.
        Output is integral
        ``[key_digit, key_component=2, QP_limb, ntt_index]`` in
        NTT/Montgomery lazy form and the source Q basis followed by the selected P.
        Omitted p_prime_ids preserves the original auxiliary basis. Supplied
        auxiliary IDs select distinct catalog primes outside active Q; all
        planes are newly sampled for that P relation.
        Input keys and
        optional sampled uniform/error coefficients are not mutated or aliased.
        """

        self._require_qp_secret_key(
            resources,
            source_secret_key,
            operation="Hybrid key-switch key generation (source key)",
        )
        self._require_qp_secret_key(
            resources,
            destination_secret_key,
            operation="Hybrid key-switch key generation (destination key)",
        )
        arguments, metadata = self._key_switch_layout(
            resources,
            source_basis=source_basis,
            digit_prime_ids=digit_prime_ids,
            p_prime_ids=p_prime_ids,
            source_multiplier=source_multiplier,
            uniform_component_by_key_digit=uniform_component_by_key_digit,
            error_coefficients_by_key_digit=error_coefficients_by_key_digit,
            uniform_seed=uniform_seed,
        )
        result = ckks_ops.create_key_switch_key(
            source_secret_key.data, destination_secret_key.data, *arguments
        )
        return self._key(
            KeySwitchKey,
            resources,
            result,
            arguments,
            metadata,
            distribution=destination_secret_key.distribution,
        )

    def create_encapsulation_keys(
        self,
        resources: KeyGenerationResource,
        source_secret_key: SecretKey,
        intermediate_secret_key: SecretKey,
        *,
        source_basis: tuple[int, ...],
        low_p_moduli: tuple[int, ...],
        return_prime: int,
        return_p_moduli: tuple[int, ...],
    ) -> tuple[KeySwitchKey, KeySwitchKey]:
        r"""Generate low s→t digits and one guard-scaled t→s return hint.

        Low digits encrypt P_low*E_j*s under t. The return digit encrypts
        guard*P_return*t under s across [guard,Q,P_return]. Both secrets are
        supplied by the caller; this factory samples only public-key randomness
        and error on the shared CSPRNG. It returns ordinary KeySwitchKey values.
        """
        from fhelium.backend.ckks.tables import encapsulation_parameters

        low_parameters, return_parameters = encapsulation_parameters(
            resources.parameters,
            source_basis,
            low_p_moduli,
            return_prime,
            return_p_moduli,
        )
        low = resources.for_parameters(
            low_parameters, dtype=resources.rns_context.dtype
        )
        high = resources.for_parameters(
            return_parameters, dtype=resources.rns_context.dtype
        )
        low_source = self.convert_secret_key(resources, low, source_secret_key)
        low_intermediate = self.convert_secret_key(
            resources, low, intermediate_secret_key
        )
        low_key = self.create_key_switch_key(low, low_source, low_intermediate)
        high_source = self.convert_secret_key(
            resources, high, source_secret_key
        )
        high_intermediate = self.convert_secret_key(
            resources, high, intermediate_secret_key
        )
        return_key = self.create_key_switch_key(
            high,
            high_intermediate,
            high_source,
            digit_prime_ids=(return_parameters.chain[-1],),
            source_multiplier=return_prime,
        )
        return low_key, return_key

    def create_relinearization_key(
        self,
        resources: KeyGenerationResource,
        secret_key: SecretKey,
        *,
        source_basis: Sequence[int] | None = None,
        digit_prime_ids: tuple[tuple[int, ...], ...] | None = None,
        p_prime_ids: tuple[int, ...] | None = None,
        uniform_component_by_key_digit: torch.Tensor | None = None,
        uniform_seed: torch.Tensor | None = None,
    ) -> RelinearizationKey:
        r"""Return QP key material that switches the $s^2$ phase term to $s$.

        The returned state and layout equal :meth:`create_key_switch_key`; the
        input secret key remains NTT/Montgomery QP and is not mutated.
        """

        self._require_qp_secret_key(
            resources,
            secret_key,
            operation="Relinearization-key generation",
        )
        arguments, metadata = self._key_switch_layout(
            resources,
            source_basis=source_basis,
            digit_prime_ids=digit_prime_ids,
            p_prime_ids=p_prime_ids,
            source_multiplier=1,
            uniform_component_by_key_digit=uniform_component_by_key_digit,
            error_coefficients_by_key_digit=None,
            uniform_seed=uniform_seed,
        )
        result = ckks_ops.create_relinearization_key(
            secret_key.data, *arguments
        )
        return cast(
            RelinearizationKey,
            self._key(
                RelinearizationKey,
                resources,
                result,
                arguments,
                metadata,
                distribution=secret_key.distribution,
            ),
        )

    def create_rotation_key(
        self,
        resources: KeyGenerationResource,
        rotation_step: int,
        *,
        uniform_component_by_key_digit: torch.Tensor | None = None,
        secret_key: SecretKey,
        source_basis: Sequence[int] | None = None,
        digit_prime_ids: tuple[tuple[int, ...], ...] | None = None,
        p_prime_ids: tuple[int, ...] | None = None,
        uniform_seed: torch.Tensor | None = None,
    ) -> RotationKey:
        r"""Construct QP key material from $\sigma_g(s)$ back to $s$.

        ``rotation_step`` follows signed slot displacement and is stored as
        metadata. The distinct ``galois_element`` $g$ selects polynomial
        automorphism $\sigma_g$. Output uses key-switch-key axes and
        NTT/Montgomery QP state; input secret/uniform tensors are not mutated.
        """

        self._require_qp_secret_key(
            resources,
            secret_key,
            operation="Rotation-key generation",
        )
        rotation_step = RotationKey.normalize_step(
            rotation_step,
            ring_dimension=resources.parameters.ring.N,
        )
        arguments, metadata = self._key_switch_layout(
            resources,
            source_basis=source_basis,
            digit_prime_ids=digit_prime_ids,
            p_prime_ids=p_prime_ids,
            source_multiplier=1,
            uniform_component_by_key_digit=uniform_component_by_key_digit,
            error_coefficients_by_key_digit=None,
            uniform_seed=uniform_seed,
        )
        result = ckks_ops.create_galois_key(
            secret_key.data,
            rotation_galois_element(resources.parameters.ring.N, rotation_step),
            *arguments,
        )
        return cast(
            RotationKey,
            self._key(
                RotationKey,
                resources,
                result,
                arguments,
                metadata,
                rotation_step=rotation_step,
                distribution=secret_key.distribution,
            ),
        )

    def create_conjugation_key(
        self,
        resources: KeyGenerationResource,
        secret_key: SecretKey,
        *,
        source_basis: Sequence[int] | None = None,
        digit_prime_ids: tuple[tuple[int, ...], ...] | None = None,
        p_prime_ids: tuple[int, ...] | None = None,
        uniform_component_by_key_digit: torch.Tensor | None = None,
        uniform_seed: torch.Tensor | None = None,
    ) -> ConjugationKey:
        r"""Construct QP key material from $\sigma_{2N-1}(s)$ back to $s$.

        Output uses key-switch-key axes and NTT/Montgomery QP state; the input
        secret key remains unchanged.
        """

        self._require_qp_secret_key(
            resources,
            secret_key,
            operation="Conjugation-key generation",
        )
        arguments, metadata = self._key_switch_layout(
            resources,
            source_basis=source_basis,
            digit_prime_ids=digit_prime_ids,
            p_prime_ids=p_prime_ids,
            source_multiplier=1,
            uniform_component_by_key_digit=uniform_component_by_key_digit,
            error_coefficients_by_key_digit=None,
            uniform_seed=uniform_seed,
        )
        result = ckks_ops.create_galois_key(
            secret_key.data, 2 * resources.parameters.ring.N - 1, *arguments
        )
        return cast(
            ConjugationKey,
            self._key(
                ConjugationKey,
                resources,
                result,
                arguments,
                metadata,
                distribution=secret_key.distribution,
            ),
        )
