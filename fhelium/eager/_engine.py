"""Execute eager CKKS operations through registered Backend implementations.

`Engine` owns one CKKS configuration and lazily constructs arithmetic, random-stream, key-material, and executable resources for each device used by the caller. Ordinary evaluator methods dispatch from their Tensor operands; source factories follow PyTorch's default device unless ``device`` is supplied."""

from __future__ import annotations

import math
import weakref
from fractions import Fraction

from collections.abc import (
    Callable,
    Generator,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from operator import index as integer_index
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from threading import RLock, local
from typing import Any, Literal, TypedDict, TypeVar, cast, overload

import torch
from torch.utils._python_dispatch import _disable_current_modes

from fhelium.backend.assembly import create_builtin_operation_registry
from fhelium.backend.ckks import (
    CkksKeyGenerator,
)
from fhelium.backend.ckks.materialization import (
    CkksDeviceResources,
)
from fhelium.backend.execution import (
    OperationBackend,
)
from fhelium.backend.ntt.context import NttContext
from fhelium.backend.rns.context import RnsContext
from fhelium.backend.rns.format import RnsExecutionFormat
from fhelium.backend.rns.layout import RnsLayout
from fhelium.config import CkksParameters, Preset
from fhelium.eager._operation_dispatch import _EagerOperationDispatcher
from fhelium.eager._validation import CkksValidator, require_matching_operands
from fhelium.native.wrapper import ckks_ops
from fhelium.ir.ckks_state import (
    output_residues,
    product_scale,
    quotient_scale,
    reinterpreted_scale,
    transform_state,
)
from fhelium.backend.random.stream import (
    RandomStream,
    advance_,
    draw_seed,
    expand_seed_rows,
    seed_rows,
)
from fhelium.eager._sampling import (
    FloodingProfile,
    sample_discrete_gaussian_residues,
    sample_uniform_integer_residues,
)
from fhelium.backend.rns.scaling import ScaledBasisConversion
from fhelium.native.wrapper import random_ops, rns_ops
from fhelium.utils.rotation import (
    decompose_rotation_step,
    rotation_galois_element,
)
from fhelium import knobs
from fhelium.values import (
    Ciphertext,
    CompressedPlaintext,
    ConjugationKey,
    EncapsulationKey,
    EvaluationKeyRequirements,
    EvaluationKeySet,
    KeySwitchKey,
    Plaintext,
    PublicKey,
    RelinearizationKey,
    RotationKey,
    SecretKey,
    SeedSpec,
)
from fhelium.values._scale import coerce_scale
from fhelium.values.keys import _EvaluationKey, key_coverage_error
from fhelium.values.state import (
    ModulusBasis,
    PolynomialDomain,
    ResidueRepresentation,
)

_Key = TypeVar("_Key", bound=KeySwitchKey)

# Declaration mode, cached declarations, and implicit selections in this scope.
_DECLARING_KEYS: ContextVar[
    tuple[bool, dict[tuple, KeySwitchKey], dict[int, KeySwitchKey]] | None
] = ContextVar("fhelium_declaring_keys", default=None)


def message_tensor(
    message: object, device: torch.device | str | None
) -> torch.Tensor:
    """``message`` as a Tensor on ``device``; without ``device`` a Tensor stays on its device and other messages use PyTorch's default device."""

    if device is None:
        if isinstance(message, torch.Tensor):
            return message
        device = torch.get_default_device()
    return torch.as_tensor(message, device=device)


def _batch_aligned(ciphertext: Ciphertext, other: object) -> torch.Tensor:
    """Ciphertext data with size-one batch axes after the component axis.

    The result has at least the batch rank of ``other``, so that the two
    operands' Tensor data broadcast with right-aligned batch axes and the
    component axis stays first.
    """

    data = ciphertext.data
    for _ in range(len(other.batch_shape) - len(ciphertext.batch_shape)):  # type: ignore[attr-defined]
        data = data.unsqueeze(1)
    return data


def _ciphertext_result(
    source: Ciphertext,
    data: torch.Tensor,
    *,
    scale: float | None = None,
    prime_ids: tuple[int, ...] | None = None,
    polynomial_domain: PolynomialDomain | None = None,
    modulus_basis: ModulusBasis | None = None,
    residue_representation: ResidueRepresentation | None = None,
) -> Ciphertext:
    """Build an Eager result from one source value and operation transition."""

    return Ciphertext._from_fields(
        data=data,
        scale=source.scale if scale is None else scale,
        prime_ids=source.prime_ids if prime_ids is None else prime_ids,
        polynomial_domain=(
            source.polynomial_domain
            if polynomial_domain is None
            else polynomial_domain
        ),
        modulus_basis=(
            source.modulus_basis if modulus_basis is None else modulus_basis
        ),
        residue_representation=(
            source.residue_representation
            if residue_representation is None
            else residue_representation
        ),
        engine=source._engine,
    )


@overload
def weighted_sum_terms(
    values: Sequence[Ciphertext] | Ciphertext,
) -> tuple[Ciphertext, ...]: ...
@overload
def weighted_sum_terms(
    values: Sequence[Plaintext | CompressedPlaintext]
    | Plaintext
    | CompressedPlaintext,
) -> tuple[Plaintext | CompressedPlaintext, ...]: ...
@overload
def weighted_sum_terms(
    values: Sequence[Ciphertext | Plaintext | CompressedPlaintext]
    | Ciphertext
    | Plaintext
    | CompressedPlaintext,
) -> tuple[Ciphertext | Plaintext | CompressedPlaintext, ...]: ...
def weighted_sum_terms(
    values: Sequence[Ciphertext | Plaintext | CompressedPlaintext]
    | Ciphertext
    | Plaintext
    | CompressedPlaintext,
) -> tuple[Ciphertext | Plaintext | CompressedPlaintext, ...]:
    """Return weighted-sum terms from a sequence or the first batch axis of one value."""

    if isinstance(values, (Ciphertext, Plaintext, CompressedPlaintext)):
        if not values.is_batched:
            raise ValueError(
                "A weighted-sum operand value must enumerate terms on its first batch axis"
            )
        return tuple(
            values.select_batch(index) for index in range(values.batch_shape[0])
        )
    return tuple(values)


def _plaintext_result(
    source: Plaintext,
    data: torch.Tensor,
    *,
    polynomial_domain: PolynomialDomain | None = None,
    residue_representation: ResidueRepresentation | None = None,
) -> Plaintext:
    """Build an Eager RNS plaintext result from one operation transition."""

    return Plaintext._from_fields(
        message=None,
        scale=source.scale,
        data=data,
        representation=source.representation,
        polynomial_domain=(
            source.polynomial_domain
            if polynomial_domain is None
            else polynomial_domain
        ),
        modulus_basis=source.modulus_basis,
        residue_representation=(
            source.residue_representation
            if residue_representation is None
            else residue_representation
        ),
        prime_ids=source.prime_ids,
    )


class _KeyLayout(TypedDict, total=False):
    key_prime_ids: tuple[int, ...]
    digit_prime_ids: tuple[tuple[int, ...], ...]


class _KeySwitchAttributes(_KeyLayout, total=False):
    prime_ids: tuple[int, ...]
    key_rounds: int


class Engine:
    r"""Own eager CKKS configuration and per-device execution resources.

    Cheon-Kim-Kim-Song (CKKS) ciphertexts encode approximate complex slot
    values as polynomials.  A two-component ciphertext (CT2) has phase
    $c_0+c_1s$; a three-component ciphertext (CT3) has phase
    $c_0+c_1s+c_2s^2$ for secret polynomial $s$.  The residue
    number system (RNS) stores a polynomial row modulo each active ciphertext
    prime in Q.  QP adds the special P primes used by hybrid key switching.
    The number-theoretic transform (NTT) turns negacyclic polynomial products
    into pointwise products.  Montgomery representation stores residue
    $x_i$ as $x_iR_i\bmod q_i$ so modular products avoid division.
    Hybrid key switching groups Q rows into digits, extends each digit to QP,
    multiplies it by evaluation-key components, and removes P.  Each plaintext
    and ciphertext records its own actual scale $\Delta$, which maps
    encoded integers to approximate slot values.

    Source factories use PyTorch's default device when the caller omits
    ``device``.
    Tensor-consuming operations dispatch from operand placement and do not move
    operands implicitly. A ``device=`` argument on an input/output conversion selects the returned value's placement. Key material is not copied between devices unless
    the caller places it there or enables automatic key replication. Each used
    device owns its arithmetic tables, random stream, direct-dispatch entries, and key
    bindings.

    Generated key-switching keys carry a ChaCha12 seed of their uniform
    component (:class:`fhelium.values.SeedSpec`). ``expand_keys`` selects the
    resident state of keys generated by, or installed into, this Engine: with
    ``True`` (default) they hold the expanded uniform component and key
    switches read it; with ``False`` they keep the key's first component and
    the seed, halving key memory, and key switches generate the uniform
    component while forming their products (about 6% slower bootstrap and
    13-16% slower Eager key switches on an RTX PRO 6000 Blackwell Max-Q;
    unchanged bootstrap latency on an RTX A6000).
    """

    def __init__(
        self,
        parameters: CkksParameters | Preset | dict[str, object] | None = None,
        *,
        ntt_backend: str | None = None,
        rns_dtype: torch.dtype | None = None,
        rng_seed: int | None = None,
        rng_nonce: int | None = None,
        allow_automatic_key_generation: bool = True,
        allow_automatic_key_replication: bool = False,
        expand_keys: bool = True,
        keys: EvaluationKeySet | None = None,
    ) -> None:
        """Construct one CKKS lifecycle with lazily created device resources."""

        if parameters is None:
            parameters = Preset.slots16384_scale40_levels16
        if not isinstance(parameters, CkksParameters):
            parameters = CkksParameters.parse(parameters)
        if type(allow_automatic_key_replication) is not bool:
            raise TypeError("allow_automatic_key_replication must be a bool")
        if parameters.ring.enforce_security_budget:
            parameters.validate_security_budget()

        self._parameters = parameters
        self._rns_execution_format = RnsExecutionFormat.select(
            parameters.primes, rns_dtype
        )
        self._ntt_backend = ntt_backend
        self._rng_seed = rng_seed
        self._rng_nonce = rng_nonce
        self.allow_automatic_key_replication = allow_automatic_key_replication
        if type(expand_keys) is not bool:
            raise TypeError("expand_keys must be a bool")
        self._expand_keys = expand_keys
        self._dispatchers: dict[torch.device, _EagerOperationDispatcher] = {}
        self._scaled_conversions: dict[
            tuple[RnsContext, tuple[int, ...], tuple[int, ...], int],
            ScaledBasisConversion,
        ] = {}
        self._dispatcher_lock = RLock()
        self._key_generator = CkksKeyGenerator(expand_keys=expand_keys)
        self.allow_automatic_key_generation = allow_automatic_key_generation
        self._rns_layout = RnsLayout.from_parameters(parameters)
        self._validator = CkksValidator(
            parameters,
            self._rns_layout,
            self.dtype,
        )
        self._owns_keys = keys is None
        self._keys = EvaluationKeySet() if keys is None else keys
        self._secret_key: SecretKey | None = None
        self._public_key: PublicKey | None = None
        # Selected key per (role, step, Q rows, device), valid for one version
        # of the key set.
        self._selected: dict[tuple[object, ...], KeySwitchKey] = {}
        self._selected_version = -1
        # Keys validated against this Engine, and keys generated under the
        # current and replaced secret keys, by object id.
        self._trusted: dict[int, weakref.ref] = {}
        self._generated: dict[int, weakref.ref] = {}
        self._retired: dict[int, weakref.ref] = {}
        # Expansions of compact keys in the set under ``expand_keys``.
        self._expanded: dict[int, tuple[weakref.ref, KeySwitchKey]] = {}
        self._key_replicas: dict[
            tuple[int, int, int, torch.device],
            PublicKey | SecretKey | KeySwitchKey,
        ] = {}
        self._capture_hooks = _CaptureHooks()
        self._shared_capture_hook: CaptureHandler | None = None

    @contextmanager
    def capture_hook(
        self, handler: CaptureHandler, *, all_threads: bool = False
    ) -> Generator[None, None, None]:
        """Route this thread's value operations on this Engine to ``handler``, or those of every thread with ``all_threads``.

        While the context is active, a call ``engine.name(*args, **kwargs)`` of
        an operation in ``CAPTURED_OPERATIONS`` returns
        ``handler(name, args, kwargs)``; when the handler returns
        ``NotImplemented``, the operation runs as usual. Other Engines are
        unaffected, and so are other threads unless ``all_threads``; a thread's
        own hook takes precedence over an all-thread hook. Hooks of each kind
        nest; leaving the context restores the enclosing handler.
        """

        if all_threads:
            previous = self._shared_capture_hook
            self._shared_capture_hook = handler
            try:
                yield
            finally:
                self._shared_capture_hook = previous
            return
        hooks = self._capture_hooks
        previous = hooks.handler
        hooks.handler = handler
        try:
            yield
        finally:
            hooks.handler = previous

    def captured(self, name: str, *args: object, **kwargs: object) -> object:
        """Return the active capture handler's result for ``name`` called with ``args`` and ``kwargs``, or ``NotImplemented`` when no handler is active or the handler declines."""
        handler = self._capture_hooks.handler
        if handler is None:
            handler = self._shared_capture_hook
        if handler is not None:
            return handler(name, args, kwargs)
        if _process_capture_hook is not None:
            return _process_capture_hook(self, name, args, kwargs)
        return NotImplemented

    def _dispatcher_for(
        self,
        device: torch.device | str,
    ) -> _EagerOperationDispatcher:
        selected_device = torch.device(device)
        cached = self._dispatchers.get(selected_device)
        if cached is not None:
            return cached
        with self._dispatcher_lock:
            cached = self._dispatchers.get(selected_device)
            if cached is not None:
                return cached
            return self._create_dispatcher(selected_device)

    def _operation_backend(
        self,
        device: torch.device | str,
    ) -> OperationBackend:
        """Return the shared operation Backend for one device."""

        dispatcher = self._dispatcher_for(device)
        dispatcher.materialize_all()
        return dispatcher.backend

    def rotation_key_steps(self, step: int) -> tuple[int, ...]:
        """Describe a rotation's key path without generating or moving keys.

        A direct installed key takes precedence. When automatic generation is
        enabled, a missing direct key is represented by its normalized step.
        Otherwise the path is decomposed using installed rotation steps only.
        A zero rotation requires no key.
        """

        normalized = RotationKey.normalize_step(
            step, ring_dimension=self.ring_dimension
        )
        if normalized == 0:
            return ()
        installed = dict.fromkeys(self._keys.rotation_steps())
        if normalized in installed or self.allow_automatic_key_generation:
            return (normalized,)
        return tuple(
            decompose_rotation_step(normalized, self.num_slots, installed)
        )

    def rns_context(
        self,
        device: torch.device | str,
    ) -> RnsContext:
        """Return the device-local RNS context for specialized algorithms."""

        return self._dispatcher_for(device).rns_context

    def ntt_context(
        self,
        device: torch.device | str,
    ) -> NttContext:
        """Return the device-local NTT context for specialized algorithms.

        The context owns this device's NTT tables and transforms between coefficient/standard and NTT/Montgomery residues of any catalog rows, the transitions the Engine's own operations use.
        """

        return self._dispatcher_for(device).ntt_context

    @property
    def parameter_digest(self) -> str:
        """Return :meth:`CkksParameters.parameter_digest <fhelium.config.CkksParameters.parameter_digest>` for this Engine's configuration and residue dtype."""

        return self.parameters.parameter_digest(self.dtype)

    def rotation_galois_element(self, rotation_step: int) -> int:
        r"""Return the Galois element $g$ of a rotation by ``rotation_step`` slots (:func:`fhelium.utils.rotation.rotation_galois_element`)."""

        return rotation_galois_element(self.ring_dimension, rotation_step)

    def _rows(
        self, basis: Literal["Q", "QP"] | Sequence[int]
    ) -> tuple[int, ...]:
        if basis == "Q" or basis == "QP":
            return (
                self._rns_layout.qp_prime_ids
                if basis == "QP"
                else self._rns_layout.q_prime_ids
            )
        return tuple(int(i) for i in basis)

    def sample_polynomial(
        self,
        distribution: Literal[
            "ternary", "gaussian", "uniform", "uniform_integer"
        ],
        *,
        basis: Literal["Q", "QP"] | Sequence[int] = "QP",
        domain: PolynomialDomain = "ntt",
        device: torch.device | str | None = None,
        batch_shape: Sequence[int] = (),
        sigma: float | None = None,
        nonzero_probability: float = 2 / 3,
        bits: int | None = None,
    ) -> torch.Tensor:
        r"""Sample polynomials of $\mathbb{Z}[X]/(X^N+1)$ as RNS residues ``[*batch_shape, limb, N]``.

        ``"ternary"`` draws independent coefficients with $\Pr[\pm1]=\rho/2$ and $\Pr[0]=1-\rho$ for $\rho=$ ``nonzero_probability`` (uniform on $\{-1,0,1\}$ by default). ``"gaussian"`` draws the centered discrete Gaussian of standard deviation ``sigma`` (the configured error deviation by default) through the multi-component sampler of :func:`~fhelium.eager.flooding_profile`'s documentation, so ``sigma`` may exceed $2^{64}$. ``"uniform"`` draws residues uniformly and independently modulo every prime. ``"uniform_integer"`` draws integer coefficients uniform on $[-2^b,2^b)$ for $b=$ ``bits`` from 32-bit keystream words accumulated by Horner's rule modulo every prime, so $b$ is not limited by 64-bit integers. Ternary, Gaussian and uniform-integer coefficients are integers reduced modulo every row, so all rows represent one integer polynomial.

        ``basis`` selects the Q or QP rows of the first chain basis or a sequence of pool prime IDs. ``domain="coefficient"`` returns standard residues in $[0,q_i)$; ``"ntt"`` returns NTT/Montgomery residues, the form of keys and NTT-domain ciphertexts (uniform residues are uniform in either form). Every sampled component consumes nonces of the device's Engine random stream, so samples are reproducible from the Engine seed and call order.
        """

        target = torch.get_default_device() if device is None else device
        dispatcher = self._dispatcher_for(target)
        rows = self._rows(basis)
        rns = dispatcher.rns_context
        rng = dispatcher.rng
        params = rns.rns_parameters_for_prime_ids(rows)
        shape = [*batch_shape, self.ring_dimension]
        with dispatcher.random_lock:
            if distribution == "uniform":
                return rng.uniform_residues(shape, params)
            if distribution == "ternary":
                values = random_ops.sample_ternary(
                    rng.seed, shape, float(nonzero_probability), params
                )
                advance_(rng.seed)
            elif distribution == "gaussian":
                values = sample_discrete_gaussian_residues(
                    rng,
                    rns,
                    shape,
                    rows,
                    rng.sigma if sigma is None else float(sigma),
                )
            elif distribution == "uniform_integer":
                if bits is None:
                    raise ValueError("'uniform_integer' requires bits")
                values = sample_uniform_integer_residues(
                    rng, rns, shape, rows, bits
                )
            else:
                raise ValueError(
                    "distribution must be 'ternary', 'gaussian', 'uniform' "
                    "or 'uniform_integer'"
                )
        if domain == "ntt":
            dispatcher.ntt_context.forward_to_montgomery_(
                values, prime_ids=rows
            )
        else:
            rns_ops.reduce_to_standard_(values, params)
        return values

    def scaled_basis_conversion(
        self,
        residues: torch.Tensor,
        ratio: Fraction | int | float,
        *,
        source_prime_ids: Sequence[int],
        target_prime_ids: Sequence[int],
        magnitude_bits: int | None = None,
    ) -> torch.Tensor:
        r"""Return the residues of $\lfloor rx\rceil$ over a target basis for an integer $x$ given over a source basis.

        ``residues`` are standard residues ``[*batch, len(source_prime_ids), N]`` of $x$, read as the centered representative in $(-Q_A/2,Q_A/2]$ of the source product $Q_A$, with $|x|<2^m$ for $m=$ ``magnitude_bits`` (default $\lceil\log_2 Q_A\rceil-1$). The result holds standard residues ``[*batch, len(target_prime_ids), N]`` of $y=\lfloor Kx/D\rceil$, where $D$ is the product of the first catalog primes outside the target basis reaching $2^{m+64}$ (all of them when the catalog has fewer) and $K=\lfloor rD\rceil$ approximates the rational ``ratio`` $r$. Hence $|y-rx|\le\tfrac12+2^m/(2D)$, and $y=\lfloor rx\rceil$ except where $rx$ lies within $2^m/(2D)$ of a half-integer. The conversion is a centered basis extension to the target and conversion primes, a multiplication by $K$ in every row, and a nearest-rounding rescale that divides by $D$, on the device of ``residues``. A ``ValueError`` reports a catalog whose primes outside the target basis have product below $2^m$.
        """

        source = tuple(int(i) for i in source_prime_ids)
        target = tuple(int(i) for i in target_prime_ids)
        if magnitude_bits is None:
            magnitude_bits = (
                math.prod(
                    self.parameters.primes[i] for i in source
                ).bit_length()
                - 1
            )
        rns = self.rns_context(residues.device)
        key = (rns, source, target, int(magnitude_bits))
        conversion = self._scaled_conversions.get(key)
        if conversion is None:
            conversion = ScaledBasisConversion.prepare(
                rns, source, target, int(magnitude_bits)
            )
            self._scaled_conversions[key] = conversion
        return conversion(residues, ratio)

    def expand_seed(
        self,
        seed: torch.Tensor,
        *,
        prime_ids: Sequence[int],
        count: int = 1,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        r"""Return the uniform residues ``[count, len(prime_ids), N]`` that a seed generates.

        ``seed`` is an int64 ``[5]`` Tensor $(w_0,\ldots,w_3,\mathrm{id})$; entry $d$ of the result is the expansion of seed row $(w_0,\ldots,w_3,\mathrm{id},d)$ modulo the primes ``prime_ids`` as :class:`~fhelium.values.SeedSpec` specifies. This is the uniform component that key generation and secret-key encryption derive from ``uniform_seed`` or ``seed``: $k_1$ of a public key (entry 0), $k_{d,1}$ of digit $d$ of a key-switching key, and $c_1$ of batch entry $d$ of a ciphertext, each on the value's rows. No secret key or random stream is involved.
        """

        if device is not None:
            seed = seed.to(device)
        return expand_seed_rows(
            seed_rows(seed, count),
            [self.parameters.primes[i] for i in prime_ids],
            self.ring_dimension,
            self.dtype,
        )

    def secret_key_automorphism(
        self, secret_key: SecretKey, galois_element: int
    ) -> SecretKey:
        r"""Return $\sigma_g(s)$ for the automorphism $\sigma_g:X\mapsto X^g$ with odd ``galois_element`` $g$.

        The result has the rows, domain and residue representation of ``secret_key``. A rotation key for step $r$ switches from $\sigma_g(s)$ to $s$ for $g=$ :meth:`rotation_galois_element` $(r)$, and the conjugation key uses $g=2N-1$.
        """

        resources = self._dispatcher_for(secret_key.device).device_resources
        ntt_indices, coefficient_indices, signs = resources.galois_tables(
            int(galois_element) % (2 * self.ring_dimension)
        )
        if secret_key.polynomial_domain == "ntt":
            data = ckks_ops.apply_ntt_galois_automorphism(
                secret_key.data, ntt_indices
            )
        else:
            params = self.rns_context(
                secret_key.device
            ).rns_parameters_for_prime_ids(secret_key.prime_ids)
            data = ckks_ops.apply_coefficient_galois_automorphism(
                secret_key.data, coefficient_indices, signs, params[0, 0]
            )
        return SecretKey(
            data=data,
            prime_ids=secret_key.prime_ids,
            polynomial_domain=secret_key.polynomial_domain,
            modulus_basis=secret_key.modulus_basis,
            residue_representation=secret_key.residue_representation,
            distribution=secret_key.distribution,
        )

    def _rng_for(
        self,
        device: torch.device | str,
    ) -> RandomStream:
        """Return the random stream for one concrete device."""

        return self._dispatcher_for(device).rng

    def _create_dispatcher(
        self,
        selected_device: torch.device,
    ) -> _EagerOperationDispatcher:
        """Construct one Eager dispatcher while holding its map lock."""

        device_resources = CkksDeviceResources(
            parameters=self.parameters,
            rns_layout=self._rns_layout,
            device=selected_device,
            ntt_backend=self._ntt_backend,
            rng_seed=self._rng_seed,
            rng_nonce=self._rng_nonce,
            rns_dtype=self.dtype,
        )
        ntt_context = device_resources.ntt_context
        operation_registry = create_builtin_operation_registry(
            ntt_backend_name=ntt_context.ntt_backend_name,
        )
        backend = OperationBackend(operation_registry)
        dispatcher = _EagerOperationDispatcher(
            device_resources=device_resources,
            backend=backend,
        )
        self._dispatchers[selected_device] = dispatcher
        return dispatcher

    @property
    def parameters(self) -> CkksParameters:
        """Return the Engine's fixed CKKS configuration."""

        return self._parameters

    def ntt_backend_name(self, device: torch.device | str) -> str:
        """Return the NTT backend selected for one concrete device."""

        return self.ntt_context(device).ntt_backend_name

    @property
    def ring_dimension(self) -> int:
        """Return the Engine's polynomial ring dimension."""

        return self.parameters.ring.N

    @property
    def key_digit_count(self) -> int:
        """Return the hybrid key-switch digit count."""

        return self._rns_layout.key_digit_count

    @property
    def dtype(self) -> torch.dtype:
        """Return the Engine's RNS storage dtype."""

        return self._rns_execution_format.dtype

    def _q_basis(
        self, value: Ciphertext | Plaintext | CompressedPlaintext
    ) -> tuple[int, ...]:
        """The Q basis of a value: its rows without QP auxiliary rows; the first chain basis for a slots or coefficient plaintext without one."""

        ids = value.prime_ids
        if not ids:
            return self.parameters.chain[-1]
        if value.modulus_basis == "QP":
            return ids[: len(ids) - len(self.parameters.spare_prime_ids)]
        return ids

    def _basis(
        self,
        basis: Sequence[int]
        | Ciphertext
        | Plaintext
        | CompressedPlaintext
        | None,
    ) -> tuple[int, ...]:
        """A Q basis given as prime ids, as the Q basis of a value, or as ``None`` for the highest-level chain basis."""

        if basis is None:
            return self.parameters.chain[-1]
        if isinstance(basis, Sequence):
            return tuple(basis)
        return self._q_basis(basis)

    def levels_remaining(
        self, value: Ciphertext | Plaintext | Sequence[int]
    ) -> int:
        """Return how many rescales the modulus chain has after the Q basis of ``value``, given as a value or as prime ids on the chain."""

        return self.parameters.chain.level(self._basis(value))

    @property
    def num_slots(self) -> int:
        """Return the number of complex slots in one CKKS polynomial."""

        return self.parameters.ring.N // 2

    def _execute(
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
        """Dispatch one operation through the input device's resource bundle."""

        dispatcher = self._dispatcher_for(inputs[0].device)
        if operation in {
            "fhelium_ckks.add_scalar",
            "fhelium_ckks.encode",
            "fhelium_ckks.prepare_compressed",
            "fhelium_ckks.encrypt",
            "fhelium_ckks.multiply_scalar",
        }:
            with dispatcher.random_lock:
                return dispatcher.execute(
                    operation,
                    *inputs,
                    attributes=attributes,
                    bases=bases,
                    prime_ids=prime_ids,
                    result_count=result_count,
                    implementation=implementation,
                    in_place=in_place,
                )
        return dispatcher.execute(
            operation,
            *inputs,
            attributes=attributes,
            bases=bases,
            prime_ids=prime_ids,
            result_count=result_count,
            implementation=implementation,
            in_place=in_place,
        )

    def prepare_secret_key(
        self,
        coefficients: torch.Tensor,
        *,
        modulus_basis: Literal["Q", "QP"] = "QP",
        device: torch.device | str | None = None,
    ) -> SecretKey:
        r"""Prepare NTT(s)R from caller-supplied integer coefficients [N].

        Coefficients determine the secret polynomial; this factory performs
        RNS lifting and NTT conversion without sampling. Placement follows the
        input tensor unless ``device`` requests a copy. Input storage is preserved.
        """
        if device is not None:
            coefficients = coefficients.to(device)
        dispatcher = self._dispatcher_for(coefficients.device)
        return self._key_generator.prepare_secret_key(
            dispatcher.key_generation, coefficients, modulus_basis=modulus_basis
        )

    def create_secret_key(
        self,
        *,
        modulus_basis: Literal["Q", "QP"] = "QP",
        device: torch.device | str | None = None,
        hamming_weight: int | None = None,
    ) -> SecretKey:
        r"""Sample a ternary secret and prepare its RNS transforms.

        Without a weight, coefficients are independent uniform {-1,0,1}.
        With ``hamming_weight=h``, a uniform h-element support receives
        independent uniform signs. The device ChaCha20 stream supplies both choices. Every
        selected Q or QP row stores NTT(s)R in Montgomery form; the returned
        key owns its storage. Distribution and modulus parameters are caller
        choices and do not establish a security level by themselves.
        """
        target = torch.get_default_device() if device is None else device
        dispatcher = self._dispatcher_for(target)
        with dispatcher.random_lock:
            return self._key_generator.create_secret_key(
                dispatcher.key_generation,
                modulus_basis=modulus_basis,
                hamming_weight=hamming_weight,
            )

    def convert_secret_key(
        self,
        secret_key: SecretKey,
        target_parameters: CkksParameters,
        *,
        dtype: torch.dtype | None = None,
    ) -> SecretKey:
        r"""Convert the centered secret polynomial to another modulus basis.

        Source coefficients are interpreted modulo this Engine's source basis;
        the result owns target-parameter QP NTT/Montgomery storage on the same
        device. ``dtype`` selects the destination residue word format.
        """
        self._validator.validate_secret_key(secret_key)
        resources = self._dispatcher_for(secret_key.device).key_generation
        return self._key_generator.convert_secret_key(
            resources,
            resources.for_parameters(target_parameters, dtype=dtype),
            secret_key,
        )

    def create_encapsulation_keys(
        self,
        source_secret_key: SecretKey,
        intermediate_secret_key: SecretKey,
        *,
        low_p_moduli: tuple[int, ...],
        return_prime: int,
        return_p_moduli: tuple[int, ...],
        source_basis: Sequence[int] | None = None,
    ) -> tuple[EncapsulationKey, EncapsulationKey]:
        r"""Create low s→t and guard-scaled t→s encapsulation keys.

        Low hybrid digits encrypt P_low*E_j*s under t on the source Q basis
        (default the last chain basis) and P_low. One return digit encrypts guard*P_return*t under s
        on [guard, full Q, P_return]. Caller-supplied secrets share this Engine's
        ring, word format and device. Secret distributions are not inferred.
        Both key values own their tensors; no secret is retained by the result.
        """
        self._validator.validate_secret_key(source_secret_key)
        self._validator.validate_secret_key(intermediate_secret_key)
        if source_secret_key.device != intermediate_secret_key.device:
            raise ValueError("Encapsulation secrets must share a device")
        basis = (
            self.parameters.chain[0]
            if source_basis is None
            else tuple(source_basis)
        )
        dispatcher = self._dispatcher_for(source_secret_key.device)
        with dispatcher.random_lock:
            keys = self._key_generator.create_encapsulation_keys(
                dispatcher.key_generation,
                source_secret_key,
                intermediate_secret_key,
                source_basis=basis,
                low_p_moduli=tuple(low_p_moduli),
                return_prime=return_prime,
                return_p_moduli=tuple(return_p_moduli),
            )
        to_intermediate, to_source = (
            EncapsulationKey(
                data=key.data,
                prime_ids=key.prime_ids,
                digit_prime_ids=key.digit_prime_ids,
                seed=key.seed,
                seed_spec=key.seed_spec,
                direction=direction,
            )
            for key, direction in zip(
                keys, ("to_intermediate", "to_source"), strict=True
            )
        )
        return to_intermediate, to_source

    def create_public_key(
        self,
        secret_key: SecretKey,
        *,
        modulus_basis: Literal["Q", "QP"] = "Q",
        uniform_component: torch.Tensor | None = None,
        uniform_seed: torch.Tensor | None = None,
        device: torch.device | str | None = None,
    ) -> PublicKey:
        r"""Generate a public-key pair for a secret polynomial.

        For a uniform polynomial $a$ and error $e$, the returned
        $(k_0,k_1)=(-as+e,a)$ satisfies $k_0+k_1s=e$ modulo each selected
        Q or QP prime of the first chain basis.  Components are stored in NTT/Montgomery form by
        ``CkksKeyGenerator.create_public_key``. By default $a$ is sampled; a
        caller supplies it as NTT/Montgomery ``uniform_component`` ``[limb, N]``
        on the key rows, or as an int64 ``[5]`` ``uniform_seed`` whose
        expansion (:meth:`expand_seed`) becomes $a$ and which the key carries,
        so that serialization stores $k_0$ and the seed. Parties that share
        $a$ through a common seed thus obtain keys with equal $k_1$."""

        self._validator.validate_secret_key(secret_key)
        selected_secret = (
            secret_key.to(device) if device is not None else secret_key
        )
        dispatcher = self._dispatcher_for(selected_secret.device)
        with dispatcher.random_lock:
            return self._key_generator.create_public_key(
                dispatcher.key_generation,
                selected_secret,
                modulus_basis=modulus_basis,
                uniform_component=(
                    None
                    if uniform_component is None
                    else uniform_component.to(selected_secret.device)
                ),
                uniform_seed=uniform_seed,
            )

    def create_key_switch_key(
        self,
        source_secret_key: SecretKey,
        destination_secret_key: SecretKey,
        *,
        uniform_component_by_key_digit: torch.Tensor | None = None,
        digit_prime_ids: tuple[tuple[int, ...], ...] | None = None,
        p_prime_ids: tuple[int, ...] | None = None,
        source_multiplier: int = 1,
        source_basis: Sequence[int] | None = None,
        uniform_seed: torch.Tensor | None = None,
        device: torch.device | str | None = None,
    ) -> KeySwitchKey:
        r"""Generate hybrid-RNS material from one secret relation to another.

        For source and destination secrets $s_{src}$ and $s_{dst}$, key digit
        $d$ satisfies
        $k_{d,0}+k_{d,1}s_{dst}=P m s_{src}+e_d$ on that digit's embedded source rows,
        where $P$ is the selected auxiliary-prime product and m is source_multiplier.
        An optional ordered Q-row partition selects key digits; the consumer
        must use that same partition. p_prime_ids selects auxiliary catalog rows
        outside active Q; omission preserves the original P. The generator returns
        ``[digit, component=2, QP row, NTT index]`` data in NTT/Montgomery form.

        The uniform components $k_{d,1}$ are sampled unless the caller supplies
        them as ``uniform_component_by_key_digit``, an NTT/Montgomery
        ``[digit, QP row of the first chain basis, N]`` Tensor whose key rows are read, or
        as an int64 ``[5]`` ``uniform_seed``: digit $d$ then uses entry $d$ of
        :meth:`expand_seed` on the key rows and the key carries the seed rows,
        like a generated key with a seed."""

        self._validator.validate_secret_key(source_secret_key)
        self._validator.validate_secret_key(destination_secret_key)
        if device is None:
            source = source_secret_key
            destination = destination_secret_key
        else:
            source = source_secret_key.to(device)
            destination = destination_secret_key.to(device)
            if uniform_component_by_key_digit is not None:
                uniform_component_by_key_digit = (
                    uniform_component_by_key_digit.to(device)
                )
        dispatcher = self._dispatcher_for(source.device)
        with dispatcher.random_lock:
            return self._key_generator.create_key_switch_key(
                dispatcher.key_generation,
                source,
                destination,
                uniform_component_by_key_digit=uniform_component_by_key_digit,
                digit_prime_ids=digit_prime_ids,
                p_prime_ids=p_prime_ids,
                source_basis=source_basis,
                source_multiplier=source_multiplier,
                uniform_seed=uniform_seed,
            )

    def create_relinearization_key(
        self,
        secret_key: SecretKey,
        *,
        source_basis: Sequence[int] | None = None,
        digit_prime_ids: tuple[tuple[int, ...], ...] | None = None,
        p_prime_ids: tuple[int, ...] | None = None,
        uniform_component_by_key_digit: torch.Tensor | None = None,
        uniform_seed: torch.Tensor | None = None,
        device: torch.device | str | None = None,
    ) -> RelinearizationKey:
        r"""Generate key-switch material from $s^2$ to $s$.

        This is the evaluation key used to replace the $c_2s^2$ phase term of a CT3
        product by two CT2 correction components.  The QP key digits are generated by
        ``CkksKeyGenerator.create_relinearization_key`` in NTT/Montgomery form.
        ``uniform_component_by_key_digit`` and ``uniform_seed`` supply the
        uniform components as in :meth:`create_key_switch_key`."""

        self._validator.validate_secret_key(secret_key)
        selected = secret_key.to(device) if device is not None else secret_key
        dispatcher = self._dispatcher_for(selected.device)
        with dispatcher.random_lock:
            return self._key_generator.create_relinearization_key(
                dispatcher.key_generation,
                selected,
                source_basis=source_basis,
                digit_prime_ids=digit_prime_ids,
                p_prime_ids=p_prime_ids,
                uniform_component_by_key_digit=(
                    None
                    if uniform_component_by_key_digit is None
                    else uniform_component_by_key_digit.to(selected.device)
                ),
                uniform_seed=uniform_seed,
            )

    def create_rotation_key(
        self,
        rotation_step: int,
        secret_key: SecretKey,
        *,
        source_basis: Sequence[int] | None = None,
        digit_prime_ids: tuple[tuple[int, ...], ...] | None = None,
        p_prime_ids: tuple[int, ...] | None = None,
        uniform_component_by_key_digit: torch.Tensor | None = None,
        uniform_seed: torch.Tensor | None = None,
        device: torch.device | str | None = None,
    ) -> RotationKey:
        r"""Generate key-switch material from $\sigma_g(s)$ to $s$.

        The signed slot displacement is normalized modulo the slot count and mapped to
        an odd Galois element $g$.  The ring automorphism
        $\sigma_g:X\mapsto X^g$ rotates the slots while changing the secret
        relation; the returned QP key digits restore the original relation.
        ``uniform_component_by_key_digit`` and ``uniform_seed`` supply the
        uniform components as in :meth:`create_key_switch_key`."""

        self._validator.validate_secret_key(secret_key)
        selected = secret_key.to(device) if device is not None else secret_key
        dispatcher = self._dispatcher_for(selected.device)
        with dispatcher.random_lock:
            return self._key_generator.create_rotation_key(
                dispatcher.key_generation,
                rotation_step,
                secret_key=selected,
                source_basis=source_basis,
                digit_prime_ids=digit_prime_ids,
                p_prime_ids=p_prime_ids,
                uniform_component_by_key_digit=(
                    None
                    if uniform_component_by_key_digit is None
                    else uniform_component_by_key_digit.to(selected.device)
                ),
                uniform_seed=uniform_seed,
            )

    def create_conjugation_key(
        self,
        secret_key: SecretKey,
        *,
        source_basis: Sequence[int] | None = None,
        digit_prime_ids: tuple[tuple[int, ...], ...] | None = None,
        p_prime_ids: tuple[int, ...] | None = None,
        uniform_component_by_key_digit: torch.Tensor | None = None,
        uniform_seed: torch.Tensor | None = None,
        device: torch.device | str | None = None,
    ) -> ConjugationKey:
        r"""Generate key-switch material from $\sigma_{2N-1}(s)$ to $s$.

        The automorphism $X\mapsto X^{-1}$ gives complex conjugation under the CKKS
        embedding.  ``CkksKeyGenerator.create_conjugation_key`` returns the QP
        NTT/Montgomery key digits needed to restore the original secret relation.
        ``uniform_component_by_key_digit`` and ``uniform_seed`` supply the
        uniform components as in :meth:`create_key_switch_key`."""

        self._validator.validate_secret_key(secret_key)
        selected = secret_key.to(device) if device is not None else secret_key
        dispatcher = self._dispatcher_for(selected.device)
        with dispatcher.random_lock:
            return self._key_generator.create_conjugation_key(
                dispatcher.key_generation,
                selected,
                source_basis=source_basis,
                digit_prime_ids=digit_prime_ids,
                p_prime_ids=p_prime_ids,
                uniform_component_by_key_digit=(
                    None
                    if uniform_component_by_key_digit is None
                    else uniform_component_by_key_digit.to(selected.device)
                ),
                uniform_seed=uniform_seed,
            )

    def declare_key(
        self,
        role: type[RotationKey]
        | type[RelinearizationKey]
        | type[ConjugationKey],
        *,
        rotation_step: int | None = None,
        source_basis: Sequence[int] | None = None,
        digit_prime_ids: tuple[tuple[int, ...], ...] | None = None,
        p_prime_ids: tuple[int, ...] | None = None,
    ) -> KeySwitchKey:
        r"""Return a key of ``role`` with the layout the matching ``create_*_key`` call generates, without key data.

        The key's ``data`` is a Tensor on the ``meta`` device of shape ``[key_digit, 2, QP_limb, N]`` and the Engine's residue dtype; ``prime_ids`` and ``digit_prime_ids`` are the rows and digit partition that :meth:`create_rotation_key`, :meth:`create_relinearization_key` or :meth:`create_conjugation_key` selects for the same ``source_basis``, ``digit_prime_ids`` and ``p_prime_ids``. :func:`fhelium.compile.compile` (through ``prepare``) and :func:`fhelium.compile.export` compile against declared keys; a declared key binds no data, so calls bind generated keys of the same role and layout in its place, for example with ``fc.load(keys=...)`` or :meth:`fhelium.compile.LoadedFunction.bind_key`. ``rotation_step`` is required for a :class:`RotationKey` and normalized modulo the slot count as in key generation.
        """
        from fhelium.backend.ckks.crypto._key_generation import (
            key_switch_key_layout,
        )

        layout = key_switch_key_layout(
            self.parameters,
            self._rns_layout,
            source_basis=source_basis,
            digit_prime_ids=digit_prime_ids,
            p_prime_ids=p_prime_ids,
        )
        data = torch.empty(
            (
                len(layout["digit_prime_ids"]),
                2,
                len(layout["prime_ids"]),
                self.parameters.ring.N,
            ),
            dtype=self.dtype,
            device="meta",
        )
        if role is RotationKey:
            if rotation_step is None:
                raise ValueError("A declared RotationKey needs rotation_step")
            return RotationKey(
                data=data,
                **layout,
                rotation_step=RotationKey.normalize_step(
                    rotation_step, ring_dimension=self.parameters.ring.N
                ),
            )
        if role not in (RelinearizationKey, ConjugationKey):
            raise ValueError(
                f"declare_key declares RotationKey, RelinearizationKey or ConjugationKey, not {role!r}"
            )
        return role(data=data, **layout)

    @staticmethod
    def _key_replica_token(
        key: PublicKey | SecretKey | KeySwitchKey,
    ) -> tuple[int, int, int]:
        data = key.data
        return id(key), id(data), data._version

    def _key_on_device(
        self,
        key: PublicKey | SecretKey | KeySwitchKey,
        device: torch.device,
        *,
        operation_name: str,
    ) -> PublicKey | SecretKey | KeySwitchKey:
        if key.device == device:
            return key
        if not self.allow_automatic_key_replication:
            raise ValueError(
                f"{operation_name} requires {type(key).__name__} material on "
                f"{device}, but the selected key is on {key.device}. Create "
                f"a device copy with key.to({str(device)!r}) and pass or "
                "install that copy, or enable "
                "Engine(allow_automatic_key_replication=True)."
            )
        if not self._owns_key(key):
            return key.to(device)
        token = (*self._key_replica_token(key), device)
        self._key_replicas = {
            cached_token: replica
            for cached_token, replica in self._key_replicas.items()
            if cached_token[0] != id(key) or cached_token == token
        }
        replica = self._key_replicas.get(token)
        if replica is None:
            replica = key.to(device)
            self._key_replicas[token] = replica
        return replica

    def _owns_key(
        self,
        key: PublicKey | SecretKey | KeySwitchKey,
    ) -> bool:
        """Return whether the Engine inventory owns a key's lifecycle."""

        return (
            key is self._secret_key
            or key is self._public_key
            or any(key is entry for entry in self._keys)
        )

    def plaintext(
        self,
        message: Sequence[object] | torch.Tensor | complex | float | int,
        *,
        basis: Sequence[int] | Ciphertext | Plaintext | None = None,
        scale: float | None = None,
        device: torch.device | str | None = None,
    ) -> Plaintext:
        r"""Wrap ordered public slots with a planned Q basis and actual scale.

        This method stores the message tensor without applying the CKKS embedding.
        ``encode`` later maps the slots to a polynomial on ``basis``: prime ids,
        or the Q basis of a value, defaulting to the first chain basis.
        ``scale`` defaults to the chain's scale of a chain basis and is stored
        on this plaintext as its own actual scale."""

        prime_ids = self._basis(basis)
        actual_scale = coerce_scale(
            self.parameters.chain.scale(prime_ids) if scale is None else scale,
            value_name="Plaintext",
        )
        return Plaintext(
            message=message_tensor(message, device).detach().clone(),
            scale=actual_scale,
            prime_ids=prime_ids,
        )

    @torch.no_grad()
    def encode(
        self,
        message: Sequence[object] | torch.Tensor | complex | float | int,
        *,
        basis: Sequence[int] | Ciphertext | Plaintext | None = None,
        scale: float | None = None,
        device: torch.device | str | None = None,
    ) -> Plaintext:
        r"""Encode ordered CKKS slots as scaled integer coefficients.

        For the configured embedding $\sigma$, message $m$, and this value's actual
        scale $\Delta$, the returned polynomial is
        $a=\operatorname{RandRound}(\Delta\sigma^{-1}(m))$.  The method dispatches
        ``fhelium_ckks.encode`` to ``native-ckks-encode`` and returns coefficient-domain
        ``integer_coefficients`` state planned for the Q basis $B$ given by
        ``basis`` (prime ids, or the Q basis of a value; default the first
        chain basis), stored as integer-valued float64; no RNS prime rows
        exist yet. Every coefficient satisfies $|a_j| < Q_B/2$ for the
        product $Q_B$ of the primes of $B$, which bounds $\Delta$ by the
        modulus rather than by an integer width. ``scale`` defaults to the
        chain's scale of a chain basis."""

        prime_ids = self._basis(basis)
        actual_scale = coerce_scale(
            self.parameters.chain.scale(prime_ids) if scale is None else scale,
            value_name="encode scale",
        )
        coefficients = cast(
            torch.Tensor,
            self._execute(
                "fhelium_ckks.encode",
                message_tensor(message, device),
                attributes={"prime_ids": prime_ids, "scale": actual_scale},
            ),
        )
        return Plaintext._from_fields(
            message=None,
            scale=actual_scale,
            data=coefficients,
            representation="integer_coefficients",
            polynomial_domain="coefficient",
            modulus_basis=None,
            residue_representation=None,
            prime_ids=prime_ids,
        )

    @torch.no_grad()
    def prepare_compressed_plaintext(
        self,
        message: Sequence[object] | torch.Tensor | complex | float | int,
        *,
        basis: Sequence[int] | Ciphertext | Plaintext | None = None,
        scale: float | None = None,
        modulus_basis: Literal["Q", "QP"] = "Q",
        polynomial_domain: Literal["coefficient", "ntt"] = "ntt",
        device: torch.device | str | None = None,
    ) -> CompressedPlaintext | Plaintext:
        r"""Prepare compact Montgomery plaintext from one period of slots.

        The last message axis is repeated semantically to fill N/2 slots. For
        U=2r and R=N/U, p(X)=a(X^R) is encoded
        using only U coefficients and U values per prime row. Random rounding
        uses the full-ring coefficient word positions and advances by N words
        per batch item. Coefficient output stores U coefficients with zero
        implicit rows in strided-sparse layout. NTT output stores U values
        in contiguous layout, each representing R repeated evaluations.
        The selected Q/QP rows and actual scale are retained; ``basis`` and
        ``scale`` select them as in :meth:`encode`. The reduced FFT can differ in floating-point roundoff from
        encoding a fully expanded message near quantization thresholds.

        A period of N/2 slots gives U=N and R=1, which admits no compression;
        the result is then the ordinary Plaintext of :meth:`encode` followed by
        :meth:`prepare_plaintext_for_addition` with the same Q basis, scale, modulus basis
        and domain, so one call prepares messages of every period.
        """
        from fhelium.backend.ckks.codec._periodic import periodic_extent

        values = message_tensor(message, device)
        if values.ndim == 0:
            values = values.reshape(1)
        if values.size(-1) == self.parameters.ring.N // 2:
            return self.prepare_plaintext_for_addition(
                self.encode(values, basis=basis, scale=scale),
                modulus_basis=modulus_basis,
                polynomial_domain=polynomial_domain,
            )
        periodic_extent(values.size(-1), self.parameters.ring.N)
        q_basis = self._basis(basis)
        actual_scale = coerce_scale(
            self.parameters.chain.scale(q_basis) if scale is None else scale,
            value_name="encode scale",
        )
        if modulus_basis not in ("Q", "QP"):
            raise ValueError("modulus_basis must be 'Q' or 'QP'")
        if polynomial_domain not in ("coefficient", "ntt"):
            raise ValueError("polynomial_domain must be coefficient or ntt")
        ids = self._rns_layout.prime_ids(
            q_basis, include_p=modulus_basis == "QP"
        )
        output = cast(
            torch.Tensor | tuple[torch.Tensor, torch.Tensor],
            self._execute(
                "fhelium_ckks.prepare_compressed",
                values,
                attributes={
                    "prime_ids": q_basis,
                    "scale": actual_scale,
                    "ring_dimension": self.parameters.ring.N,
                    "modulus_basis": modulus_basis,
                    "polynomial_domain": polynomial_domain,
                },
                result_count=2 if polynomial_domain == "coefficient" else 1,
            ),
        )
        data, implicit = (
            (output[0], output[1].squeeze(-1))
            if isinstance(output, tuple)
            else (output, None)
        )
        return CompressedPlaintext._from_fields(
            data=data,
            ring_dimension=self.parameters.ring.N,
            compression_layout="strided_sparse"
            if polynomial_domain == "coefficient"
            else "contiguous",
            implicit_data=implicit,
            scale=actual_scale,
            polynomial_domain=polynomial_domain,
            modulus_basis=modulus_basis,
            residue_representation="montgomery",
            prime_ids=ids,
        )

    def integer_coefficients_to_rns(
        self,
        plaintext: Plaintext,
        *,
        modulus_basis: Literal["Q", "QP"] = "Q",
    ) -> Plaintext:
        r"""Reduce an integer plaintext polynomial into active prime rows.

        On the plaintext's planned Q basis, every coefficient $a_j$ becomes
        $a_j\bmod q_i$ in each Q row and, for ``QP``,
        $a_j\bmod p_i$ in each auxiliary row.  ``fhelium_ckks.integer_coefficients_to_rns``
        dispatches to ``native-ckks-integer-coefficients-to-rns``.  The result is
        coefficient-domain standard RNS with unchanged actual scale."""

        if plaintext.is_slots:
            if plaintext.message is None:
                raise ValueError("slots plaintext has no message Tensor")
            plaintext = self.encode(
                plaintext.message,
                basis=plaintext,
                scale=plaintext.scale,
                device=plaintext.message.device,
            )
        if not plaintext.is_integer_coefficients or plaintext.data is None:
            raise ValueError(
                "operation requires integer_coefficients plaintext"
            )
        data = cast(
            torch.Tensor,
            self._execute(
                "fhelium_ckks.integer_coefficients_to_rns",
                plaintext.data,
                attributes={
                    "prime_ids": self._q_basis(plaintext),
                    "modulus_basis": modulus_basis,
                },
            ),
        )
        return Plaintext._from_fields(
            message=None,
            scale=plaintext.scale,
            data=data,
            representation="rns",
            polynomial_domain="coefficient",
            modulus_basis=modulus_basis,
            residue_representation="standard",
            prime_ids=self._rns_layout.prime_ids(
                self._q_basis(plaintext),
                include_p=modulus_basis == "QP",
            ),
        )

    def prepare_plaintext_for_addition(
        self,
        plaintext: Plaintext,
        *,
        modulus_basis: Literal["Q", "QP"] = "Q",
        polynomial_domain: PolynomialDomain = "coefficient",
    ) -> Plaintext:
        r"""Prepare a plaintext for modular addition to component zero.

        The method first issues ``fhelium_ckks.integer_coefficients_to_rns`` as needed,
        then ``fhelium_rns.standard_to_montgomery``. ``polynomial_domain="ntt"`` also
        transforms the prepared polynomial for direct addition to an
        NTT/Montgomery ciphertext. Message, actual scale, and requested
        Q or QP rows are unchanged."""

        if polynomial_domain not in ("coefficient", "ntt"):
            raise ValueError("polynomial_domain must be 'coefficient' or 'ntt'")
        standard = self.integer_coefficients_to_rns(
            plaintext,
            modulus_basis=modulus_basis,
        )
        prepared = self.standard_residues_to_montgomery_residues(standard)
        if polynomial_domain == "ntt":
            return cast(
                Plaintext,
                self.coefficient_domain_to_ntt_domain(prepared),
            )
        return prepared

    def prepare_plaintext_for_multiplication(
        self,
        plaintext: Plaintext,
        *,
        modulus_basis: Literal["Q", "QP"] = "Q",
    ) -> Plaintext:
        r"""Prepare a plaintext for pointwise NTT ciphertext multiplication.

        After addition preparation, the method dispatches
        ``fhelium_ntt.coefficient_montgomery_to_ntt_montgomery``.  Every active-prime polynomial
        is transformed while retaining its Montgomery factor.  The rows and plaintext
        actual scale remain unchanged for the eventual ``fhelium_rns.multiply_plaintext``."""

        addition_ready = self.prepare_plaintext_for_addition(
            plaintext,
            modulus_basis=modulus_basis,
        )
        return cast(
            Plaintext,
            self.coefficient_domain_to_ntt_domain(addition_ready),
        )

    def prepare_public_operand(
        self,
        public: object,
        ciphertext: Ciphertext,
        *,
        operation: Literal["add", "multiply"],
        source_role: Literal["message", "plaintext", "static"],
        scale_mode: Literal[
            "runtime_plaintext_scale",
            "default_scale",
            "ciphertext_scale",
        ],
    ) -> Plaintext:
        r"""Prepare a typed public value for encrypted addition or multiplication.

        Addition selects the ciphertext actual scale so the prepared plaintext can be
        added to component zero.  Multiplication retains a supplied plaintext scale or,
        with ``default_scale``, uses the chain's scale of the ciphertext basis for a
        message/static value; its scale later
        multiplies the ciphertext scale.  This Eager method composes ``fhelium_ckks.encode``
        and registered RNS/NTT transitions."""

        if type(ciphertext) is not Ciphertext:
            raise TypeError("prepare_public_operand requires Ciphertext")
        if operation not in {"add", "multiply"}:
            raise ValueError("Public operand operation is unsupported")
        if source_role not in {"message", "plaintext", "static"}:
            raise ValueError("Public operand source_role is unsupported")
        if scale_mode not in {
            "runtime_plaintext_scale",
            "default_scale",
            "ciphertext_scale",
        }:
            raise ValueError("Public operand scale_mode is unsupported")
        if source_role == "plaintext" and not isinstance(public, Plaintext):
            raise TypeError("plaintext source_role requires a Plaintext value")
        if source_role != "plaintext" and isinstance(public, Plaintext):
            raise TypeError(
                f"{source_role} source_role does not accept a Plaintext value"
            )
        if scale_mode == "runtime_plaintext_scale":
            if not isinstance(public, Plaintext):
                raise TypeError(
                    "runtime_plaintext_scale requires a Plaintext value"
                )
            scale = public.scale
        elif scale_mode == "default_scale":
            scale = self.parameters.chain.scale(ciphertext.prime_ids)
        else:
            scale = ciphertext.scale
        return self._prepare_public_value(
            public,
            ciphertext,
            operation,
            float(scale),
        )

    def _prepare_public_value(
        self,
        public: object,
        ciphertext: Ciphertext,
        operation: str,
        scale: float,
    ) -> Plaintext:
        r"""Execute encoding and representation changes selected for a public operand.

        The result has the ciphertext's Q or QP rows and device.  Addition
        returns coefficient/Montgomery RNS at matching actual scale; multiplication
        returns NTT/Montgomery RNS at its selected plaintext scale.  Existing prepared
        RNS payloads are reused when their represented state already fits."""

        if operation not in {"add", "multiply"}:
            raise ValueError(
                "Public-value preparation operation is unsupported"
            )
        if isinstance(public, Plaintext):
            if public.is_approximate_coefficients:
                raise ValueError(
                    "approximate_coefficients Plaintext is decode-only"
                )
            if self._q_basis(public) != self._q_basis(ciphertext):
                raise ValueError("Plaintext and ciphertext Q bases differ")
            if operation == "add" and public.scale != ciphertext.scale:
                raise ValueError("Plaintext addition requires equal scales")
            if public.is_slots:
                assert public.message is not None
                prepared_source = self.encode(
                    public.message,
                    basis=public,
                    scale=public.scale,
                    device=ciphertext.device,
                )
            elif public.is_integer_coefficients:
                prepared_source = public
            else:
                assert public.is_rns
                if public.modulus_basis != ciphertext.modulus_basis:
                    raise ValueError("Plaintext and ciphertext bases differ")
                if public.prime_ids != ciphertext.prime_ids:
                    raise ValueError(
                        "Plaintext and ciphertext prime IDs differ"
                    )
                prepared = public
                if operation == "add" and prepared.polynomial_domain == "ntt":
                    converted = self.ntt_domain_to_coefficient_domain(prepared)
                    prepared = cast(Plaintext, converted)
                if prepared.residue_representation == "standard":
                    prepared = self.standard_residues_to_montgomery_residues(
                        prepared
                    )
                if (
                    operation == "multiply"
                    and prepared.polynomial_domain == "coefficient"
                ):
                    converted = self.coefficient_domain_to_ntt_domain(prepared)
                    prepared = cast(Plaintext, converted)
                return prepared
        else:
            if not isinstance(
                public,
                (Sequence, torch.Tensor, complex, float, int),
            ):
                raise TypeError(
                    "Public CKKS operand is not an encodable message"
                )
            prepared_source = self.encode(
                public,
                basis=ciphertext,
                scale=scale,
                device=ciphertext.device,
            )
        prepare = (
            self.prepare_plaintext_for_addition
            if operation == "add"
            else self.prepare_plaintext_for_multiplication
        )
        return prepare(
            prepared_source,
            modulus_basis=cast(Literal["Q", "QP"], ciphertext.modulus_basis),
        )

    def decode(
        self,
        plaintext: Plaintext,
        *,
        is_real: bool = False,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        r"""Decode coefficient data into the configured CKKS slot order.

        For coefficient polynomial $a$ at actual scale $\Delta$, the result is
        $\sigma(a/\Delta)$, restricted to the configured number of slots.
        ``is_real`` takes the real part after embedding.  The method dispatches
        ``fhelium_ckks.decode`` to ``native-ckks-decode``; RNS plaintexts must first be
        reconstructed to bounded coefficient data."""

        if device is not None:
            plaintext = plaintext.to(device)
        target = plaintext.device
        if plaintext.is_slots:
            if plaintext.message is None:
                raise ValueError("slots plaintext has no message Tensor")
            plaintext = self.encode(
                plaintext.message,
                basis=plaintext,
                scale=plaintext.scale,
                device=target,
            )
        if (
            plaintext.representation
            not in {
                "integer_coefficients",
                "approximate_coefficients",
            }
            or plaintext.data is None
        ):
            raise ValueError("decode requires coefficient plaintext data")
        return cast(
            torch.Tensor,
            self._execute(
                "fhelium_ckks.decode",
                plaintext.data,
                attributes={
                    "scale": plaintext.scale,
                    "is_real": int(is_real),
                },
            ),
        )

    def encrypt(
        self,
        plaintext: Plaintext,
        public_key: PublicKey | None = None,
        *,
        secret_key: SecretKey | None = None,
        seed: torch.Tensor | None = None,
        device: torch.device | str | None = None,
        output_domain: PolynomialDomain | None = None,
    ) -> Ciphertext:
        r"""Encrypt an integer coefficient plaintext under a public or secret key.

        For public key $(k_0,k_1)$, sampled binary $v$, and errors $e_0,e_1$,
        ``fhelium_ckks.encrypt`` computes
        $(c_0,c_1)=(k_0v+a+e_0,\ k_1v+e_1)$ modulo each active prime.  The
        ``native-ckks-encrypt`` implementation returns a CT2 Q or QP
        ciphertext on the plaintext's Q basis with its actual scale.
        ``output_domain`` selects coefficient/standard (the default) or
        NTT/Montgomery output. NTT output transforms the error-and-message
        terms and adds them directly to the public-key products.

        With ``secret_key`` $s$, the result is the Q-basis ciphertext
        $(c_0,c_1)=(-as+m+e,\ a)$ for error $e$ and uniform $a$, the
        expansion of an int64 ``[5]`` ``seed`` (:meth:`expand_seed`; batch
        entry $b$ uses seed row $b$) drawn from the Engine random stream when
        omitted. The output is NTT/Montgomery by default and records the seed
        as :attr:`Ciphertext.uniform_seed
        <fhelium.values.Ciphertext.uniform_seed>`, so serialization stores
        $c_0$ and the seed, about half the size; loading regenerates $c_1$
        and returns an ordinary ciphertext. Coefficient output transforms both
        components and does not record the seed."""

        if device is not None:
            plaintext = plaintext.to(device)
        target = plaintext.device
        if secret_key is not None:
            return self._encrypt_symmetric(
                plaintext, secret_key, seed, output_domain or "ntt"
            )
        output_domain = output_domain or "coefficient"
        if output_domain not in ("coefficient", "ntt"):
            raise ValueError("output_domain must be 'coefficient' or 'ntt'")
        key = self._public_for(target) if public_key is None else public_key
        key = cast(
            PublicKey,
            self._key_on_device(
                key,
                target,
                operation_name="encrypt",
            ),
        )
        self._validator.validate_public_key(key)
        if plaintext.is_slots:
            if plaintext.message is None:
                raise ValueError("slots plaintext has no message Tensor")
            plaintext = self.encode(
                plaintext.message,
                basis=plaintext,
                scale=plaintext.scale,
                device=target,
            )
        if not plaintext.is_integer_coefficients or plaintext.data is None:
            raise ValueError("encrypt requires integer_coefficients plaintext")
        data = cast(
            torch.Tensor,
            self._execute(
                "fhelium_ckks.encrypt",
                plaintext.data,
                key.data,
                attributes={
                    "modulus_basis": key.modulus_basis,
                    "prime_ids": self._q_basis(plaintext),
                    "output_domain": output_domain,
                },
            ),
        )
        basis = key.modulus_basis
        return Ciphertext._from_fields(
            data=data,
            scale=plaintext.scale,
            prime_ids=self._rns_layout.prime_ids(
                self._q_basis(plaintext), include_p=basis == "QP"
            ),
            polynomial_domain=output_domain,
            modulus_basis=basis,
            residue_representation=output_residues(output_domain),
            engine=self,
        )

    def _encrypt_symmetric(
        self,
        plaintext: Plaintext,
        secret_key: SecretKey,
        seed: torch.Tensor | None,
        output_domain: PolynomialDomain,
    ) -> Ciphertext:
        """Secret-key encryption with a seed-generated $c_1$."""

        target = plaintext.device
        key = cast(
            SecretKey,
            self._key_on_device(secret_key, target, operation_name="encrypt"),
        )
        self._validator.validate_secret_key(key)
        if plaintext.is_slots:
            if plaintext.message is None:
                raise ValueError("slots plaintext has no message Tensor")
            plaintext = self.encode(
                plaintext.message,
                basis=plaintext,
                scale=plaintext.scale,
                device=target,
            )
        if not plaintext.is_integer_coefficients or plaintext.data is None:
            raise ValueError("encrypt requires integer_coefficients plaintext")
        dispatcher = self._dispatcher_for(target)
        rns = dispatcher.rns_context
        rng = dispatcher.rng
        rows = self._q_basis(plaintext)
        params = rns.rns_parameters_for_prime_ids(rows)
        batch = tuple(plaintext.data.shape[:-1])
        with dispatcher.random_lock:
            if seed is None:
                seed = draw_seed(rng.seed)
            message = rns.lift_integer_coefficients(
                plaintext.data, rows
            ).contiguous()
            rng.add_discrete_gaussian_(message, params)
        uniform_rows = seed_rows(seed.to(target), math.prod(batch))
        spec = SeedSpec(moduli=tuple(self.parameters.primes[i] for i in rows))
        uniform = expand_seed_rows(
            uniform_rows, spec.moduli, self.ring_dimension, self.dtype
        ).reshape(*batch, len(rows), self.ring_dimension)
        dispatcher.ntt_context.forward_to_montgomery_(message, prime_ids=rows)
        secret = key.data.index_select(
            0,
            torch.tensor([key.prime_ids.index(i) for i in rows], device=target),
        )
        product = rns_ops.montgomery_mul(
            uniform, secret.expand_as(uniform).contiguous(), params
        )
        data = torch.stack(
            (rns_ops.sub_lazy(message, product, params), uniform)
        )
        if output_domain == "coefficient":
            dispatcher.ntt_context.inverse_to_standard_(data, prime_ids=rows)
        elif output_domain != "ntt":
            raise ValueError("output_domain must be 'coefficient' or 'ntt'")
        ciphertext = Ciphertext._from_fields(
            data=data,
            scale=plaintext.scale,
            prime_ids=rows,
            polynomial_domain=output_domain,
            modulus_basis="Q",
            residue_representation=output_residues(output_domain),
            engine=self,
        )
        if output_domain == "ntt":
            ciphertext._record_uniform_seed(uniform_rows, spec)
        return ciphertext

    def _flooded(
        self, ciphertext: Ciphertext, flooding: FloodingProfile
    ) -> Ciphertext:
        """Return ``ciphertext`` with flooding noise added to $c_0$."""

        dispatcher = self._dispatcher_for(ciphertext.device)
        rows = ciphertext.prime_ids
        params = dispatcher.rns_context.rns_parameters_for_prime_ids(rows)
        with dispatcher.random_lock:
            noise = sample_discrete_gaussian_residues(
                dispatcher.rng,
                dispatcher.rns_context,
                list(ciphertext.data.shape[1:-2]) + [self.ring_dimension],
                rows,
                flooding.sigma,
            )
        if ciphertext.polynomial_domain == "ntt":
            dispatcher.ntt_context.forward_to_montgomery_(noise, prime_ids=rows)
        component0 = rns_ops.add_lazy(ciphertext.data[0], noise, params)
        if ciphertext.polynomial_domain == "coefficient":
            rns_ops.reduce_to_standard_(component0, params)
        return ciphertext.with_data(
            torch.cat((component0[None], ciphertext.data[1:]))
        )

    def measure_flooding_profile(
        self,
        ciphertexts: Sequence[Ciphertext],
        messages: Sequence[torch.Tensor],
        *,
        statistical_security: int = 40,
        margin_bits: float = 1.0,
        secret_key: SecretKey | None = None,
    ) -> FloodingProfile:
        r"""Measure a phase-error bound $B$ from ciphertexts of known messages and return its flooding profile.

        For each ciphertext, the decryption phase $\langle c,s\rangle$ is compared with the encoding $\Delta m$ of its known slot message on the ciphertext's Q basis at its actual scale; $B=2^{\mathtt{margin\_bits}}\max_k|\langle c,s\rangle_k-\Delta m_k|$ over all coefficients. The ciphertexts should come from representative inputs passed through the computation whose outputs will be decrypted with flooding, since $B$ is valid only for errors that do not exceed those observed.
        """

        observed = 0.0
        for ciphertext, message in zip(ciphertexts, messages, strict=True):
            phase = cast(
                torch.Tensor, self.decrypt(ciphertext, secret_key).data
            )
            expected = cast(
                torch.Tensor,
                self.encode(
                    message.to(phase.device),
                    basis=ciphertext,
                    scale=ciphertext.scale,
                    device=phase.device,
                ).data,
            )
            observed = max(
                observed, float((phase - expected).abs().max().item())
            )
        return FloodingProfile(
            max(observed, 1.0) * 2.0**margin_bits,
            int(statistical_security),
            "measured",
        )

    def decrypt(
        self,
        ciphertext: Ciphertext,
        secret_key: SecretKey | None = None,
        *,
        flooding: FloodingProfile | None = None,
        device: torch.device | str | None = None,
    ) -> Plaintext:
        r"""Evaluate the ciphertext phase and reconstruct bounded coefficients.

        For CT2 the phase is $c_0+c_1s$; for CT3 it is
        $c_0+c_1s+c_2s^2$, evaluated in every active prime. Both component
        counts may use coefficient/standard or NTT/Montgomery input. NTT input
        is summed before one inverse transform; coefficient input transforms
        each nonconstant term for multiplication by the matching secret power.
        The returned approximate-coefficient plaintext records the ciphertext's
        Q basis and actual scale.

        ``flooding`` adds a fresh discrete Gaussian of standard deviation
        $\sigma=$ ``flooding.sigma`` to every coefficient of the phase before
        reconstruction, sampled in RNS from the Engine random stream so that
        $\sigma$ is not limited by binary64. The revealed coefficients then
        depend on the phase error $e$ with $\|e\|_\infty\le B$ only up to
        statistical distance $2^{-\lambda}$ per coefficient (see
        :class:`~fhelium.eager.FloodingProfile`), at a precision loss of
        $\lambda$ bits."""

        if device is not None:
            ciphertext = ciphertext.to(device)
        target = ciphertext.device
        if flooding is not None:
            ciphertext = self._flooded(ciphertext, flooding)
        key = self._secret_for(target) if secret_key is None else secret_key
        key = cast(
            SecretKey,
            self._key_on_device(
                key,
                target,
                operation_name="decrypt",
            ),
        )
        self._validator.validate_ciphertext(ciphertext)
        self._validator.validate_secret_key(key)
        coefficients = cast(
            torch.Tensor,
            self._execute(
                "fhelium_ckks.decrypt",
                ciphertext.data,
                key.data,
                attributes={
                    "prime_ids": self._q_basis(ciphertext),
                    "modulus_basis": ciphertext.modulus_basis,
                    "input_domain": ciphertext.polynomial_domain,
                },
            ),
        )
        return Plaintext._from_fields(
            message=None,
            scale=ciphertext.scale,
            data=coefficients,
            representation="approximate_coefficients",
            polynomial_domain="coefficient",
            modulus_basis=None,
            residue_representation=None,
            prime_ids=self._q_basis(ciphertext),
        )

    def encrypt_message(
        self,
        message: Sequence[object] | torch.Tensor | complex | float | int,
        public_key: PublicKey | None = None,
        *,
        basis: Sequence[int] | Ciphertext | Plaintext | None = None,
        scale: float | None = None,
        device: torch.device | str | None = None,
        output_domain: PolynomialDomain = "coefficient",
    ) -> Ciphertext:
        r"""Encode slots and encrypt the resulting polynomial.

        This composes ``encode`` and ``encrypt``: it forms
        $a=\operatorname{RandRound}(\Delta\sigma^{-1}(m))$, then encrypts $a$ as
        a randomized CT2 value through ``fhelium_ckks.encode`` and ``fhelium_ckks.encrypt``.  The
        output records the selected Q basis, actual scale, public-key basis, and
        coefficient/standard representation."""

        return self.encrypt(
            self.encode(message, basis=basis, scale=scale, device=device),
            public_key,
            device=device,
            output_domain=output_domain,
        )

    def decrypt_message(
        self,
        ciphertext: Ciphertext,
        secret_key: SecretKey | None = None,
        *,
        is_real: bool = False,
        flooding: FloodingProfile | None = None,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        r"""Decrypt a ciphertext phase and decode its CKKS slots.

        This composes ``fhelium_ckks.decrypt`` with ``fhelium_ckks.decode``.  It reconstructs an
        approximate coefficient polynomial $a$, then returns
        $\sigma(a/\Delta)$ using the ciphertext's actual scale $\Delta$.
        ``is_real`` projects the decoded slots to their real parts;
        ``flooding`` has the meaning of :meth:`decrypt`."""

        return self.decode(
            self.decrypt(
                ciphertext, secret_key, flooding=flooding, device=device
            ),
            is_real=is_real,
            device=device,
        )

    @overload
    def zero_plaintext_like(self, plaintext: Plaintext) -> Plaintext: ...

    @overload
    def zero_plaintext_like(
        self, plaintext: CompressedPlaintext
    ) -> CompressedPlaintext: ...

    def zero_plaintext_like(
        self, plaintext: Plaintext | CompressedPlaintext
    ) -> Plaintext | CompressedPlaintext:
        """Create independent zero storage in the input's represented state.

        Compact explicit entries and sparse implicit rows are both zeroed.
        Scale, layout, prime rows, domain and residue form are retained.
        """
        result = plaintext.clone()
        for tensor in result._resident_tensors:
            tensor.zero_()
        return result

    def encrypt_zero_like(
        self,
        ciphertext: Ciphertext,
        public_key: PublicKey | None = None,
    ) -> Ciphertext:
        r"""Return a randomized encryption of zero in a ciphertext's represented state.

        The method encodes and encrypts a zero slot vector on the reference Q basis at its
        actual scale, then applies the same registered NTT transition if the reference
        is in NTT/Montgomery form.  The result decrypts to encryption noise around
        zero and has matching Q or QP rows and representation."""

        self._validator.validate_ciphertext(ciphertext)
        zero = torch.zeros(
            (*ciphertext.batch_shape, self.num_slots),
            dtype=torch.complex128,
            device=ciphertext.device,
        )
        result = self.encrypt_message(
            zero,
            public_key,
            basis=ciphertext,
            scale=ciphertext.scale,
            device=ciphertext.device,
        )
        if result.modulus_basis != ciphertext.modulus_basis:
            raise ValueError(
                "Public-key basis differs from the reference ciphertext basis"
            )
        if ciphertext.polynomial_domain == "ntt":
            result = cast(
                Ciphertext,
                self.coefficient_domain_to_ntt_domain(result),
            )
        return result

    @property
    def expand_keys(self) -> bool:
        """Whether key-switching keys that this Engine generates hold their uniform component."""

        return self._expand_keys

    @property
    def keys(self) -> EvaluationKeySet:
        """The evaluation keys that this Engine's operations select from.

        Relinearization, rotation and conjugation select a key of the
        operation's role, rotation step, Q rows and device from this set
        (:meth:`EvaluationKeySet.select_rotations`). When none matches, a key
        on another device is copied to the operation's device under
        ``allow_automatic_key_replication``, otherwise a key is generated
        from :attr:`secret_key` under ``allow_automatic_key_generation``;
        either result is added to this set. With both disabled the operation
        raises :class:`KeyError` naming the missing key. Keys enter
        operations after one validation against this Engine's configuration.
        The set is the one passed as ``Engine(keys=...)`` or, without it, an
        empty set that this Engine created.
        """

        return self._keys

    @property
    def secret_key(self) -> SecretKey:
        """Return the installed secret key, generating one on PyTorch's default device when permitted."""

        return self._secret_for(torch.get_default_device())

    def _secret_for(self, device: torch.device) -> SecretKey:
        """The installed secret key; a missing key is generated on ``device``, the device of the operation that needs it, when permitted."""

        key = self._secret_key
        if key is None:
            if not self.allow_automatic_key_generation:
                raise RuntimeError("Secret-key generation is disabled")
            key = self.create_secret_key(device=device)
            self.set_secret_key(key)
        return key

    def _public_for(self, device: torch.device) -> PublicKey:
        key = self._public_key
        if key is None:
            key = self.create_public_key(
                self._secret_for(device), device=device
            )
            self._public_key = key
        return key

    def set_secret_key(self, key: SecretKey | None) -> None:
        """Install or remove the secret key.

        The public key is removed. When this Engine created :attr:`keys`,
        the set is cleared; an application-owned set keeps its entries, and
        operations stop selecting the keys this Engine generated under the
        previous secret key.
        """

        if key is self._secret_key:
            return
        if key is not None:
            self._validator.validate_secret_key(key)
        self._secret_key = key
        self._public_key = None
        self._key_replicas.clear()
        self._selected.clear()
        self._expanded.clear()
        if self._owns_keys:
            self._keys.clear()
        else:
            self._retired.update(self._generated)
        self._generated = {}

    @property
    def public_key(self) -> PublicKey:
        """Return the installed public key, generating one when absent."""

        return self._public_for(torch.get_default_device())

    def set_public_key(self, key: PublicKey | None) -> None:
        """Install or remove the public encryption key."""

        if key is not None:
            self._validator.validate_public_key(key)
        self._key_replicas.clear()
        self._public_key = key

    @property
    def relinearization_key(self) -> RelinearizationKey:
        """Return the relinearization key that an operation on the first chain basis on PyTorch's default device selects from :attr:`keys`, adding one as such an operation would."""

        return cast(
            RelinearizationKey,
            self._evaluation_key(
                RelinearizationKey,
                None,
                self.parameters.chain[-1],
                torch.get_default_device(),
            ),
        )

    def rotation_key(
        self, step: int, *, device: torch.device | str | None = None
    ) -> RotationKey:
        """Return the key for rotation ``step`` that an operation on the first chain basis on ``device`` (default PyTorch's default device) selects from :attr:`keys`, adding one as such an operation would."""

        return cast(
            RotationKey,
            self._evaluation_key(
                RotationKey,
                RotationKey.normalize_step(
                    step, ring_dimension=self.ring_dimension
                ),
                self.parameters.chain[-1],
                torch.get_default_device()
                if device is None
                else torch.device(device),
            ),
        )

    @property
    def conjugation_key(self) -> ConjugationKey:
        """Return the conjugation key that an operation on the first chain basis on PyTorch's default device selects from :attr:`keys`, adding one as such an operation would."""

        return cast(
            ConjugationKey,
            self._evaluation_key(
                ConjugationKey,
                None,
                self.parameters.chain[-1],
                torch.get_default_device(),
            ),
        )

    def create_keys(
        self,
        requirements: EvaluationKeyRequirements,
        secret_key: SecretKey | None = None,
        *,
        basis: Sequence[int] | None = None,
        device: torch.device | str | None = None,
    ) -> EvaluationKeySet:
        """Generate the declared layouts and uncovered roles of ``requirements`` as a new key set.

        Entries in ``requirements.layouts`` use their declared source basis, auxiliary rows and digit partition. Roles without a declared layout receive one key whose source is the last chain basis, no later on the chain than the role's first use, that covers the Q basis of every requested use. ``basis`` instead generates these roles with the supplied source basis. Keys come from ``secret_key`` (default :attr:`secret_key`) on ``device`` (default PyTorch's default device). The roles in ``requirements.other`` are generated by their own provisioning, such as :func:`fhelium.bootstrap.create_evaluation_keys`. Requirements come from :meth:`fhelium.compile.CompiledCallable.required_keys`, algorithm plans or the application; merge the result with ``engine.keys.update(...)`` or pass it as ``Engine(keys=...)``.
        """

        secret = self.secret_key if secret_key is None else secret_key
        target = (
            torch.get_default_device()
            if device is None
            else torch.device(device)
        )

        chain = self.parameters.chain

        def at(uses: frozenset[tuple[int, ...]]) -> tuple[int, ...]:
            if basis is not None:
                return tuple(basis)
            used = set().union(*uses)
            first = max(chain.level(use) for use in uses)
            return next(
                chain[p]
                for p in range(first, len(chain))
                if used <= set(chain[p])
            )

        result = EvaluationKeySet()
        declared: dict[tuple[str, int | None], set[tuple[int, ...]]] = {}
        for layout in requirements.layouts:
            options: dict[str, Any] = dict(
                source_basis=layout.source_basis,
                digit_prime_ids=layout.digit_prime_ids,
                p_prime_ids=layout.p_prime_ids,
                device=target,
            )
            if layout.role == "rotation":
                key = self.create_rotation_key(
                    cast(int, layout.rotation_step), secret, **options
                )
            elif layout.role == "relinearization":
                key = self.create_relinearization_key(secret, **options)
            elif layout.role == "conjugation":
                key = self.create_conjugation_key(secret, **options)
            else:
                continue
            result.add(key)
            uses = (
                requirements.rotations.get(
                    cast(int, layout.rotation_step), frozenset()
                )
                if layout.role == "rotation"
                else requirements.relinearization
                if layout.role == "relinearization"
                else requirements.conjugation
            )
            declared.setdefault(
                (layout.role, layout.rotation_step), set()
            ).update(use for use in uses if key.covers(use))
        remaining_relin = requirements.relinearization - declared.get(
            ("relinearization", None), set()
        )
        remaining_conjugation = requirements.conjugation - declared.get(
            ("conjugation", None), set()
        )
        if remaining_relin:
            result.add(
                self.create_relinearization_key(
                    secret,
                    source_basis=at(frozenset(remaining_relin)),
                    device=target,
                )
            )
        steps: dict[int, frozenset[tuple[int, ...]]] = {}
        for step, uses in requirements.rotations.items():
            uses = uses - declared.get(("rotation", step), set())
            if not uses:
                continue
            normal = RotationKey.normalize_step(
                step, ring_dimension=self.ring_dimension
            )
            if normal:
                steps[normal] = steps.get(normal, frozenset()) | uses
        for step in sorted(steps):
            result.add(
                self.create_rotation_key(
                    step, secret, source_basis=at(steps[step]), device=target
                )
            )
        if remaining_conjugation:
            result.add(
                self.create_conjugation_key(
                    secret,
                    source_basis=at(frozenset(remaining_conjugation)),
                    device=target,
                )
            )
        return result

    def select_key_layout(self, layout, *, device=None) -> KeySwitchKey | None:
        """Query this Engine's inventory for a layout with its dtype and ring dimension."""
        return self.keys.select_layout(
            layout,
            dtype=self.dtype,
            ring_dimension=self.parameters.ring.N,
            device=torch.get_default_device() if device is None else device,
        )

    def _trust(self, key: KeySwitchKey) -> None:
        """Validate ``key`` against this Engine the first time an operation uses it."""

        entry = self._trusted.get(id(key))
        if entry is not None and entry() is key:
            return
        self._validator.validate_key_switch_key(key)
        self._remember(self._trusted, key)

    @staticmethod
    def _remember(table: dict[int, weakref.ref], key: KeySwitchKey) -> None:
        identity = id(key)
        table[identity] = weakref.ref(
            key,
            lambda _, table=table, identity=identity: table.pop(identity, None),
        )

    def _evaluation_key(
        self,
        role: type[_Key],
        step: int | None,
        rows: tuple[int, ...],
        device: torch.device,
        *,
        rescale: bool = False,
    ) -> _Key:
        """Select, copy or generate the key of ``role`` (and normalized ``step``) for Q ``rows`` on ``device``."""

        keys = self._keys
        declaration = _DECLARING_KEYS.get()
        token = (role, step, rows, device, rescale)
        if declaration is not None and declaration[0]:
            key = None
        else:
            if self._selected_version != keys._version:
                self._selected.clear()
                self._selected_version = keys._version
            key = self._selected.get(token)
            if key is not None:
                if declaration is not None:
                    declaration[2][id(key)] = key
                return cast(_Key, key)
            key = self._select(
                role,
                step,
                rows,
                device,
                rescale=rescale,
            )
        # Copying, expanding and generating keys provision data; an active
        # dispatch mode such as Compile capture receives the resulting key
        # Tensors rather than the calls that produced them.
        with _disable_current_modes():
            if key is None and declaration is not None:
                declared = declaration[1]
                selection = (role, step, rows, device)
                if selection not in declared:
                    declared[selection] = self.declare_key(
                        role,  # type: ignore[arg-type]
                        rotation_step=step,
                        source_basis=rows,
                    )
                key = declared[selection]
                declaration[2][id(key)] = key
                return cast(_Key, key)
            if key is None:
                key = self._provide(
                    role,
                    step,
                    rows,
                    device,
                    rescale=rescale,
                )
                self._selected.clear()
                self._selected_version = keys._version
            else:
                self._trust(key)
                if self._expand_keys and not key.is_expanded:
                    key = self._expansion(key)
        self._selected[token] = key
        if declaration is not None:
            declaration[2][id(key)] = key
        return cast(_Key, key)

    @staticmethod
    @contextmanager
    def _declaring_keys(
        *, default_layout: bool = False
    ) -> Generator[dict[int, KeySwitchKey], None, None]:
        """Within the block, a key selection that finds no key in :attr:`keys` returns a key declared without data (:meth:`declare_key`) for the selected Q basis instead of copying or generating one; repeated selections return the same declared key. With ``default_layout``, every implicit selection declares the parameters's layout for its use basis, so planning is independent of the installed inventory. The yielded mapping contains every key returned by implicit selection in this scope, including nested declaration scopes."""

        parent = _DECLARING_KEYS.get()
        selected: dict[int, KeySwitchKey] = {}
        token = _DECLARING_KEYS.set((default_layout, {}, selected))
        try:
            yield selected
        finally:
            _DECLARING_KEYS.reset(token)
            if parent is not None:
                parent[2].update(selected)

    def _expansion(self, key: KeySwitchKey) -> KeySwitchKey:
        """The expansion of a compact ``key`` of :attr:`keys`, kept while ``key`` is alive."""

        entry = self._expanded.get(id(key))
        if entry is not None and entry[0]() is key:
            return entry[1]
        expanded = key.expand()
        identity = id(key)
        self._expanded[identity] = (
            weakref.ref(
                key,
                lambda _, table=self._expanded, identity=identity: table.pop(
                    identity, None
                ),
            ),
            expanded,
        )
        self._remember(self._trusted, expanded)
        return expanded

    def _select(
        self,
        role: type[KeySwitchKey],
        step: int | None,
        rows: tuple[int, ...],
        device: torch.device,
        *,
        rescale: bool = False,
    ) -> KeySwitchKey | None:
        pool = self._keys
        if self._retired:
            pool = EvaluationKeySet(
                key
                for key in pool
                if (entry := self._retired.get(id(key))) is None
                or entry() is not key
            )
        from fhelium.config.key_switch import select_key

        candidates = pool._matching(
            role,
            q_prime_ids=rows,
            p_prime_ids=None,
            ring_dimension=self.parameters.ring.N,
            dtype=self.dtype,
            device=device,
            key_prime_ids=None,
            digit_prime_ids=None,
        )
        if role is RotationKey:
            candidates = (
                key
                for key in candidates
                if cast(RotationKey, key).rotation_step == step
            )
        return select_key(
            self.parameters,
            rows,
            candidates,
            rescale=rescale,
        )

    def _provide(
        self,
        role: type[KeySwitchKey],
        step: int | None,
        rows: tuple[int, ...],
        device: torch.device,
        *,
        rescale: bool = False,
    ) -> KeySwitchKey:
        """Copy a matching key from another device or generate one, and add it to :attr:`keys`."""

        if self.allow_automatic_key_replication:
            devices = dict.fromkeys(
                key.device for key in self._keys if isinstance(key, role)
            )
            for other in devices:
                found = (
                    None
                    if other == device
                    else self._select(
                        role,
                        step,
                        rows,
                        other,
                        rescale=rescale,
                    )
                )
                if found is not None:
                    self._trust(found)
                    replica = cast(_EvaluationKey, found.to(device))
                    self._remember(self._trusted, replica)
                    self._keys.add(replica)
                    return replica
        name = (
            f"rotation key for step {step}"
            if role is RotationKey
            else f"{role.__name__}"
        )
        if not self.allow_automatic_key_generation:
            steps = sorted(self._keys.rotation_steps())
            raise KeyError(
                f"engine.keys has no {name} for the Q basis "
                f"{list(rows)} on {device}"
                + (
                    f"; it holds rotation steps {steps}"
                    if role is RotationKey
                    else ""
                )
                + ". Add the key to engine.keys, for example from "
                "engine.create_keys(requirements), or enable "
                "allow_automatic_key_generation."
            )
        secret = self._secret_for(device)
        if role is RotationKey:
            key: KeySwitchKey = self.create_rotation_key(
                cast(int, step),
                secret,
                source_basis=rows,
                device=device,
            )
        elif role is RelinearizationKey:
            key = self.create_relinearization_key(
                secret, source_basis=rows, device=device
            )
        else:
            key = self.create_conjugation_key(
                secret, source_basis=rows, device=device
            )
        self._remember(self._trusted, key)
        self._remember(self._generated, key)
        self._keys.add(key)
        log = knobs.logger("keys")
        if log is not None:
            log.info(
                "generated %s on %s (%.1f MiB); engine.keys holds %d keys",
                name,
                device,
                key.nbytes / 2**20,
                len(self._keys),
            )
        return key

    def attach(self, ciphertext: Ciphertext) -> Ciphertext:
        """Bind ``ciphertext`` to this Engine for its operators and return it.

        Values that an Engine produces are bound already; a ciphertext that
        was deserialized or received from another process is validated
        against this Engine's configuration and bound. The binding holds this
        Engine, its keys and tables alive while the ciphertext is.
        """

        self._validator.validate_ciphertext(ciphertext)
        ciphertext._engine = self
        return ciphertext

    def validate_ciphertext(self, value: Ciphertext) -> None:
        """Validate a ciphertext against this runtime's complete RNS layout."""

        self._validator.validate_ciphertext(value)

    def validate_public_key(self, key: PublicKey) -> None:
        """Validate public encryption material against this runtime."""

        self._validator.validate_public_key(key)

    def validate_secret_key(self, key: SecretKey) -> None:
        """Validate secret-key storage and context against this runtime."""

        self._validator.validate_secret_key(key)

    def validate_key_switch_key(self, key: KeySwitchKey) -> None:
        """Validate key-switch material against this runtime."""

        self._validator.validate_key_switch_key(key)

    def _key_switch_attributes(
        self, value: Ciphertext, keys: Sequence[KeySwitchKey]
    ) -> _KeySwitchAttributes:
        """Expose the source rows and check that the shared execution group's keys cover them."""
        rows = value.prime_ids
        if not keys:
            return {"prime_ids": rows}
        first = keys[0]
        identity = (
            first.prime_ids,
            first.digit_prime_ids,
            first.generated_rounds,
        )
        for key in keys:
            self._trust(key)
            if (
                key.prime_ids,
                key.digit_prime_ids,
                key.generated_rounds,
            ) != identity:
                raise ValueError(
                    "A shared key-switch execution group requires matching key rows, digit supports and storage form"
                )
        if not first.covers(rows):
            raise ValueError(key_coverage_error(first, rows))
        return {
            "prime_ids": rows,
            "key_prime_ids": first.prime_ids,
            "digit_prime_ids": first.digit_prime_ids,
            "key_rounds": first.generated_rounds,
        }

    @staticmethod
    def _key_seeds(keys: Sequence[KeySwitchKey]) -> tuple[torch.Tensor, ...]:
        """Seed operands of compact keys, which follow the other operands."""
        return tuple(
            cast(torch.Tensor, key.generated_seed)
            for key in keys
            if not key.is_expanded
        )

    def reconstruct_q_coefficients(
        self,
        residues: torch.Tensor,
        ciphertext: Ciphertext,
    ) -> torch.Tensor:
        r"""Reconstruct centered coefficients from all active Q rows.

        The active Q basis represents each coefficient modulo its product $M$.
        Mixed-radix reconstruction returns its centered representative in
        $(-M/2,M/2]$.  This utility delegates to the decryption reconstruction
        routine and does not decode slots or divide by the CKKS scale."""

        self.validate_ciphertext(ciphertext)
        ciphertext.assert_state(
            polynomial_domain="coefficient",
            modulus_basis="Q",
            residue_representation="standard",
            components=2,
        )
        if not isinstance(residues, torch.Tensor):
            raise TypeError("residues must be a torch.Tensor")
        if tuple(residues.shape) != tuple(ciphertext.c0.shape):
            raise ValueError(
                "residue shape differs from the ciphertext component: "
                f"{tuple(residues.shape)} != {tuple(ciphertext.c0.shape)}"
            )
        if residues.dtype != ciphertext.data.dtype:
            raise TypeError("residue dtype differs from the ciphertext")
        if residues.device != ciphertext.data.device:
            raise ValueError("residue device differs from the ciphertext")
        dispatcher = self._dispatcher_for(residues.device)
        return ckks_ops.reconstruct_q_coefficients(
            residues,
            *dispatcher.device_resources.reconstruction_operands(
                ciphertext.prime_ids
            ),
        )

    @staticmethod
    def _replace_plaintext_(target: Plaintext, source: Plaintext) -> Plaintext:
        target.message = source.message
        target.scale = source.scale
        target.data = source.data
        target.representation = source.representation
        target.polynomial_domain = source.polynomial_domain
        target.modulus_basis = source.modulus_basis
        target.residue_representation = source.residue_representation
        target.prime_ids = source.prime_ids
        return target

    def _replace_value_(
        self,
        target: Ciphertext | Plaintext,
        source: Ciphertext | Plaintext,
    ) -> Ciphertext | Plaintext:
        if isinstance(target, Ciphertext) and isinstance(source, Ciphertext):
            return target.replace_(source)
        if isinstance(target, Plaintext) and isinstance(source, Plaintext):
            return self._replace_plaintext_(target, source)
        raise TypeError("CKKS in-place result kind differs from its input")

    @staticmethod
    def _operand_bases(
        *values: Ciphertext | Plaintext | CompressedPlaintext,
    ) -> tuple[str | None, ...]:
        return tuple(value.modulus_basis for value in values)

    def add(
        self,
        lhs: Ciphertext,
        rhs: Ciphertext,
        *,
        inplace: bool = False,
    ) -> Ciphertext:
        r"""Add ciphertext components modulo every active prime.

        Inputs have matching row, polynomial-domain, residue, and scale state,
        with residues in each prime's standard storage range.  For each
        component $j$, row $q_i$, and stored position,
        $c'_j=c^{(lhs)}_j+c^{(rhs)}_j\pmod {q_i}$, where a component beyond an
        operand's count is zero; the result has the larger component count, so
        a three-component product and a two-component ciphertext add without
        relinearization.  The method dispatches ``fhelium_rns.add_standard`` to
        ``native-rns-linear``.  Prime rows, polynomial domain, residue
        representation, and actual scale are preserved; ``inplace=True`` writes
        the result into ``lhs``, whose component count must not be smaller.

        Operand batch shapes broadcast as in :func:`torch.broadcast_shapes`: right-aligned, with a missing or size-one axis repeated, and the result has the broadcast batch shape. ``inplace=True`` requires ``lhs`` to have that batch shape."""

        require_matching_operands("add", lhs, rhs, scale=True, components=False)
        bases = self._operand_bases(lhs, rhs)
        lhs_data, rhs_data = _batch_aligned(lhs, rhs), _batch_aligned(rhs, lhs)
        lhs_count, rhs_count = lhs_data.size(0), rhs_data.size(0)
        if lhs_count != rhs_count:
            if inplace and lhs_count < rhs_count:
                raise ValueError(
                    "In-place addition cannot add components to lhs"
                )
            wide, narrow = (
                (lhs_data, rhs_data)
                if lhs_count > rhs_count
                else (rhs_data, lhs_data)
            )
            if inplace:
                data = wide
            else:
                batch = torch.broadcast_shapes(lhs.batch_shape, rhs.batch_shape)
                data = wide.new_empty((wide.size(0), *batch, *wide.shape[-2:]))
                data.copy_(wide)
            count = narrow.size(0)
            self._execute(
                "fhelium_rns.add_standard",
                data[:count],
                narrow,
                prime_ids=lhs.prime_ids,
                bases=bases,
                in_place=True,
            )
            if inplace:
                return lhs
            return _ciphertext_result(lhs if wide is lhs_data else rhs, data)
        data = cast(
            torch.Tensor,
            self._execute(
                "fhelium_rns.add_standard",
                lhs_data,
                rhs_data,
                prime_ids=lhs.prime_ids,
                bases=bases,
                in_place=inplace,
            ),
        )
        if inplace:
            return lhs
        return _ciphertext_result(lhs, data)

    def add_(self, lhs: Ciphertext, rhs: Ciphertext) -> Ciphertext:
        r"""Add $rhs$ componentwise into $lhs$ and return $lhs$.

        This is the in-place form of ``add`` and dispatches ``fhelium_rns.add_standard``.
        All represented state is preserved."""

        return self.add(lhs, rhs, inplace=True)

    def add_scalar(
        self,
        ciphertext: Ciphertext,
        scalar: int | float,
        *,
        scalar_scale: float | None = None,
    ) -> Ciphertext:
        r"""Add a quantized real scalar to the constant coefficient of $c_0$.

        For scalar $u$ and scalar scale $\delta$, ``fhelium_ckks.add_scalar`` samples
        $k=\operatorname{RandRound}(u\delta)$ and adds $k\bmod q_i$ to component
        zero's constant coefficient in every active row.  The ciphertext actual scale
        $\Delta$ stays unchanged, so its decoded increment is $k/\Delta$;
        $\delta=\Delta$ approximates addition by $u$."""

        if (
            ciphertext.polynomial_domain != "coefficient"
            or ciphertext.residue_representation != "standard"
        ):
            raise ValueError(
                "add_scalar requires coefficient-domain standard residues"
            )
        actual_scalar_scale = coerce_scale(
            ciphertext.scale if scalar_scale is None else scalar_scale,
            value_name="add_scalar scalar scale",
        )
        self._require_coefficient_bound(
            abs(float(scalar)) * actual_scalar_scale, ciphertext.prime_ids
        )
        data = cast(
            torch.Tensor,
            self._execute(
                "fhelium_ckks.add_scalar",
                ciphertext.data,
                attributes={
                    "scalar": float(scalar),
                    "scalar_scale": actual_scalar_scale,
                },
                prime_ids=ciphertext.prime_ids,
                bases=self._operand_bases(ciphertext),
            ),
        )
        return _ciphertext_result(ciphertext, data)

    def sum_ciphertexts(
        self,
        ciphertexts: Sequence[Ciphertext],
    ) -> Ciphertext:
        r"""Sum a non-empty sequence by repeated modular ciphertext addition.

        The method clones the first value and repeatedly dispatches
        ``fhelium_rns.add_standard``.  Mathematically each output component is
        $\sum_t c^{(t)}_j\pmod {q_i}$.  Compatible rows, representation,
        component count, and actual scale are preserved."""

        if not ciphertexts:
            raise ValueError("sum_ciphertexts requires at least one value")
        if len(ciphertexts) == 1:
            value = ciphertexts[0]
            return _ciphertext_result(value, value.data.clone())
        first = ciphertexts[0]
        result = _ciphertext_result(first, first.data.clone())
        for ciphertext in ciphertexts[1:]:
            self.add_(result, ciphertext)
        return result

    def sum_ciphertext_batch(
        self,
        batch: Ciphertext,
        *,
        dim: int = 0,
    ) -> Ciphertext:
        r"""Reduce one batch axis by modular ciphertext addition.

        ``fhelium_rns.sum_standard_batch`` computes, for every component $j$, prime row
        $q_i$, and coefficient, the sum of the selected axis with each partial
        sum reduced to $[0,q_i)$:
        $c'_j=\sum_k c^{(k)}_j\bmod q_i$.  The operation equals any association
        order of standard modular additions.  Pairing changes evaluation order but
        not modular addition.  The selected batch axis is removed; CKKS actual
        scale, rows, and representation remain unchanged."""

        if not batch.is_batched:
            raise ValueError("sum_ciphertext_batch requires a batched value")
        logical_dim = dim if dim >= 0 else dim + len(batch.batch_shape)
        if not 0 <= logical_dim < len(batch.batch_shape):
            raise IndexError(
                f"Batch dimension {dim} is outside shape {batch.batch_shape}"
            )
        data_dim = logical_dim + 1
        bases = self._operand_bases(batch)
        data = cast(
            torch.Tensor,
            self._execute(
                "fhelium_rns.sum_standard_batch",
                batch.data,
                attributes={"dim": data_dim},
                prime_ids=batch.prime_ids,
                bases=bases,
            ),
        )
        return _ciphertext_result(batch, data)

    def subtract(
        self,
        lhs: Ciphertext,
        rhs: Ciphertext,
        *,
        inplace: bool = False,
    ) -> Ciphertext:
        r"""Subtract ciphertext components modulo every active prime.

        Inputs have matching component, row, polynomial-domain, residue, and scale
        state, with residues in each prime's standard storage range.  For each
        component $j$ and row $q_i$,
        $c'_j=c^{(lhs)}_j-c^{(rhs)}_j\pmod {q_i}$.  The method dispatches
        ``fhelium_rns.subtract_standard`` to ``native-rns-linear`` and preserves scale,
        prime rows, component count, polynomial domain, and residue representation.
        ``inplace=True`` writes into ``lhs``.

        Operand batch shapes broadcast as in :func:`torch.broadcast_shapes`: right-aligned, with a missing or size-one axis repeated, and the result has the broadcast batch shape. ``inplace=True`` requires ``lhs`` to have that batch shape."""

        require_matching_operands("subtract", lhs, rhs, scale=True)
        bases = self._operand_bases(lhs, rhs)
        data = cast(
            torch.Tensor,
            self._execute(
                "fhelium_rns.subtract_standard",
                _batch_aligned(lhs, rhs),
                _batch_aligned(rhs, lhs),
                prime_ids=lhs.prime_ids,
                bases=bases,
                in_place=inplace,
            ),
        )
        if inplace:
            return lhs
        return _ciphertext_result(lhs, data)

    def subtract_(self, lhs: Ciphertext, rhs: Ciphertext) -> Ciphertext:
        r"""Subtract $rhs$ componentwise from $lhs$ and return $lhs$.

        This in-place form dispatches ``fhelium_rns.subtract_standard`` and retains the
        ciphertext's represented state."""

        return self.subtract(lhs, rhs, inplace=True)

    def negate(
        self,
        value: Ciphertext,
        *,
        inplace: bool = False,
    ) -> Ciphertext:
        r"""Negate every ciphertext component modulo its active primes.

        Residues may describe coefficient polynomials or NTT values but must be in
        each prime's standard storage range.  For each component and prime row,
        ``fhelium_rns.negate_standard`` computes
        $c'_j=-c_j\pmod {q_i}$ through ``native-rns-linear``.  The result decrypts to
        the additive inverse and preserves actual scale, rows, component count,
        and representation."""

        bases = self._operand_bases(value)
        data = cast(
            torch.Tensor,
            self._execute(
                "fhelium_rns.negate_standard",
                value.data,
                prime_ids=value.prime_ids,
                bases=bases,
                in_place=inplace,
            ),
        )
        if inplace:
            return value
        return _ciphertext_result(value, data)

    def negate_(self, value: Ciphertext) -> Ciphertext:
        r"""Negate every component of $value$ in place and return it.

        This is the in-place ``fhelium_rns.negate_standard`` path; all represented state is
        unchanged."""

        return self.negate(value, inplace=True)

    @overload
    def coefficient_domain_to_ntt_domain(
        self,
        value: Ciphertext,
        *,
        inplace: bool = False,
    ) -> Ciphertext: ...

    @overload
    def coefficient_domain_to_ntt_domain(
        self,
        value: Plaintext,
        *,
        inplace: bool = False,
    ) -> Plaintext: ...

    def coefficient_domain_to_ntt_domain(
        self,
        value: Ciphertext | Plaintext,
        *,
        inplace: bool = False,
    ) -> Ciphertext | Plaintext:
        r"""Apply the forward negacyclic NTT to every RNS polynomial.

        For ciphertext standard residues, each component dispatches
        ``fhelium_ntt.coefficient_standard_to_ntt_montgomery`` and stores
        $\operatorname{NTT}(c_j)R$.  For plaintext Montgomery residues, the method
        dispatches ``fhelium_ntt.coefficient_montgomery_to_ntt_montgomery``.  Prime rows,
        basis, component shape, and actual scale are preserved; the result state is
        NTT/Montgomery."""

        if value.data is None:
            raise ValueError("NTT execution requires RNS Tensor data")
        is_ciphertext = type(value) is Ciphertext
        result_domain, result_representation = transform_state(
            "forward", ciphertext=is_ciphertext
        )
        operation: str = (
            "fhelium_ntt.coefficient_standard_to_ntt_montgomery"
            if is_ciphertext
            else "fhelium_ntt.coefficient_montgomery_to_ntt_montgomery"
        )
        value_data = cast(torch.Tensor, value.data)
        bases = self._operand_bases(value)
        if is_ciphertext:
            data = value_data if inplace else value_data.clone()
            self._execute(
                operation,
                data,
                prime_ids=value.prime_ids,
                bases=bases,
                in_place=True,
            )
        else:
            data = cast(
                torch.Tensor,
                self._execute(
                    operation,
                    value_data,
                    prime_ids=value.prime_ids,
                    bases=bases,
                    in_place=inplace,
                ),
            )
        if inplace:
            value.data = data
            value.polynomial_domain = result_domain
            value.residue_representation = result_representation
            return value
        result: Ciphertext | Plaintext = (
            _ciphertext_result(
                cast(Ciphertext, value),
                data,
                polynomial_domain=result_domain,
                residue_representation=result_representation,
            )
            if is_ciphertext
            else _plaintext_result(
                cast(Plaintext, value),
                data,
                polynomial_domain=result_domain,
                residue_representation=result_representation,
            )
        )
        return result

    @overload
    def coefficient_domain_to_ntt_domain_(
        self,
        value: Ciphertext,
    ) -> Ciphertext: ...

    @overload
    def coefficient_domain_to_ntt_domain_(
        self,
        value: Plaintext,
    ) -> Plaintext: ...

    def coefficient_domain_to_ntt_domain_(
        self,
        value: Ciphertext | Plaintext,
    ) -> Ciphertext | Plaintext:
        r"""Transform $value$ to NTT/Montgomery form in place.

        This dispatches the same registered NTT operation as
        ``coefficient_domain_to_ntt_domain`` and returns the input object with
        unchanged prime rows and actual scale."""

        return self.coefficient_domain_to_ntt_domain(value, inplace=True)

    @overload
    def ntt_domain_to_coefficient_domain(
        self,
        value: Ciphertext,
        *,
        inplace: bool = False,
    ) -> Ciphertext: ...

    @overload
    def ntt_domain_to_coefficient_domain(
        self,
        value: Plaintext,
        *,
        inplace: bool = False,
    ) -> Plaintext: ...

    def ntt_domain_to_coefficient_domain(
        self,
        value: Ciphertext | Plaintext,
        *,
        inplace: bool = False,
    ) -> Ciphertext | Plaintext:
        r"""Apply the inverse negacyclic NTT to every RNS polynomial.

        Ciphertext components dispatch ``fhelium_ntt.ntt_montgomery_to_coefficient_standard``
        and end in coefficient/standard form.  A plaintext dispatches
        ``fhelium_ntt.ntt_montgomery_to_coefficient_montgomery`` and ends in coefficient/Montgomery form.  The ring
        element, Q or QP rows, component shape, and actual scale are preserved."""

        if value.data is None:
            raise ValueError("NTT execution requires RNS Tensor data")
        is_ciphertext = type(value) is Ciphertext
        result_domain, result_representation = transform_state(
            "inverse", ciphertext=is_ciphertext
        )
        operation = (
            "fhelium_ntt.ntt_montgomery_to_coefficient_standard"
            if is_ciphertext
            else "fhelium_ntt.ntt_montgomery_to_coefficient_montgomery"
        )
        value_data = cast(torch.Tensor, value.data)
        bases = self._operand_bases(value)
        if is_ciphertext:
            data = value_data if inplace else value_data.clone()
            self._execute(
                operation,
                data,
                prime_ids=value.prime_ids,
                bases=bases,
                in_place=True,
            )
        else:
            data = cast(
                torch.Tensor,
                self._execute(
                    operation,
                    value_data,
                    prime_ids=value.prime_ids,
                    bases=bases,
                    in_place=inplace,
                ),
            )
        if inplace:
            value.data = data
            value.polynomial_domain = result_domain
            value.residue_representation = result_representation
            return value
        result = (
            _ciphertext_result(
                cast(Ciphertext, value),
                data,
                polynomial_domain=result_domain,
                residue_representation=result_representation,
            )
            if is_ciphertext
            else _plaintext_result(
                cast(Plaintext, value),
                data,
                polynomial_domain=result_domain,
                residue_representation=result_representation,
            )
        )
        return result

    @overload
    def ntt_domain_to_coefficient_domain_(
        self,
        value: Ciphertext,
    ) -> Ciphertext: ...

    @overload
    def ntt_domain_to_coefficient_domain_(
        self,
        value: Plaintext,
    ) -> Plaintext: ...

    def ntt_domain_to_coefficient_domain_(
        self,
        value: Ciphertext | Plaintext,
    ) -> Ciphertext | Plaintext:
        r"""Transform $value$ from NTT form in place and return it.

        The method dispatches the ciphertext or plaintext inverse NTT operation used
        by ``ntt_domain_to_coefficient_domain``; it does not alter rows or
        actual scale."""

        return self.ntt_domain_to_coefficient_domain(value, inplace=True)

    @overload
    def standard_residues_to_montgomery_residues(
        self, plaintext: Plaintext, *, inplace: bool = False
    ) -> Plaintext: ...

    @overload
    def standard_residues_to_montgomery_residues(
        self, plaintext: CompressedPlaintext, *, inplace: bool = False
    ) -> CompressedPlaintext: ...

    def standard_residues_to_montgomery_residues(
        self,
        plaintext: Plaintext | CompressedPlaintext,
        *,
        inplace: bool = False,
    ) -> Plaintext | CompressedPlaintext:
        r"""Multiply each coefficient residue by its Montgomery radix.

        ``fhelium_rns.standard_to_montgomery`` maps $x_i$ to $x_iR_i\bmod q_i$ through
        ``native-rns-transition``.  The plaintext remains in coefficient domain with
        unchanged polynomial, Q or QP rows, and actual scale."""

        if isinstance(plaintext, CompressedPlaintext):
            tensors = [plaintext.data]
            if plaintext.implicit_data is not None:
                tensors.append(plaintext.implicit_data.unsqueeze(-1))
            transformed = tuple(
                cast(
                    torch.Tensor,
                    self._execute(
                        "fhelium_rns.standard_to_montgomery",
                        tensor,
                        prime_ids=plaintext.prime_ids,
                        in_place=inplace,
                    ),
                )
                for tensor in tensors
            )
            storage = (transformed[0],) + (
                (transformed[1].squeeze(-1),) if len(transformed) == 2 else ()
            )
            result = (
                plaintext
                if inplace
                else plaintext._with_resident_tensors(storage)
            )
            if inplace:
                result.data = storage[0]
                result.implicit_data = storage[1] if len(storage) == 2 else None
            result.residue_representation = "montgomery"
            return result
        if plaintext.data is None:
            raise ValueError("Residue conversion requires RNS Tensor data")
        plaintext_data = cast(torch.Tensor, plaintext.data)
        bases = self._operand_bases(plaintext)
        data = cast(
            torch.Tensor,
            self._execute(
                "fhelium_rns.standard_to_montgomery",
                plaintext_data,
                prime_ids=plaintext.prime_ids,
                bases=bases,
                in_place=inplace,
            ),
        )
        if inplace:
            plaintext.data = data
            plaintext.residue_representation = "montgomery"
            return plaintext
        return _plaintext_result(
            plaintext,
            data,
            residue_representation="montgomery",
        )

    @overload
    def standard_residues_to_montgomery_residues_(
        self, plaintext: Plaintext
    ) -> Plaintext: ...

    @overload
    def standard_residues_to_montgomery_residues_(
        self, plaintext: CompressedPlaintext
    ) -> CompressedPlaintext: ...

    def standard_residues_to_montgomery_residues_(
        self,
        plaintext: Plaintext | CompressedPlaintext,
    ) -> Plaintext | CompressedPlaintext:
        r"""Convert plaintext rows to Montgomery representation in place.

        This dispatches ``fhelium_rns.standard_to_montgomery`` and returns the input plaintext;
        its polynomial, prime rows, and actual scale do not change."""

        return self.standard_residues_to_montgomery_residues(
            plaintext,
            inplace=True,
        )

    @overload
    def montgomery_residues_to_standard_residues(
        self, plaintext: Plaintext, *, inplace: bool = False
    ) -> Plaintext: ...

    @overload
    def montgomery_residues_to_standard_residues(
        self, plaintext: CompressedPlaintext, *, inplace: bool = False
    ) -> CompressedPlaintext: ...

    def montgomery_residues_to_standard_residues(
        self,
        plaintext: Plaintext | CompressedPlaintext,
        *,
        inplace: bool = False,
    ) -> Plaintext | CompressedPlaintext:
        r"""Remove the Montgomery factor from each coefficient residue.

        ``fhelium_rns.montgomery_to_standard`` maps $x_iR_i$ to $x_i\bmod q_i$ through
        ``native-rns-transition``.  The plaintext polynomial, coefficient domain,
        Q or QP rows, and actual scale are preserved."""

        if isinstance(plaintext, CompressedPlaintext):
            if plaintext.polynomial_domain != "coefficient":
                raise ValueError(
                    "Standard compressed plaintext requires coefficient-domain data"
                )
            tensors = [plaintext.data]
            if plaintext.implicit_data is not None:
                tensors.append(plaintext.implicit_data.unsqueeze(-1))
            transformed = tuple(
                cast(
                    torch.Tensor,
                    self._execute(
                        "fhelium_rns.montgomery_to_standard",
                        tensor,
                        prime_ids=plaintext.prime_ids,
                        in_place=inplace,
                    ),
                )
                for tensor in tensors
            )
            storage = (transformed[0],) + (
                (transformed[1].squeeze(-1),) if len(transformed) == 2 else ()
            )
            result = (
                plaintext
                if inplace
                else plaintext._with_resident_tensors(storage)
            )
            if inplace:
                result.data = storage[0]
                result.implicit_data = storage[1] if len(storage) == 2 else None
            result.residue_representation = "standard"
            return result
        if plaintext.data is None:
            raise ValueError("Residue conversion requires RNS Tensor data")
        plaintext_data = cast(torch.Tensor, plaintext.data)
        bases = self._operand_bases(plaintext)
        data = cast(
            torch.Tensor,
            self._execute(
                "fhelium_rns.montgomery_to_standard",
                plaintext_data,
                prime_ids=plaintext.prime_ids,
                bases=bases,
                in_place=inplace,
            ),
        )
        if inplace:
            plaintext.data = data
            plaintext.residue_representation = "standard"
            return plaintext
        return _plaintext_result(
            plaintext,
            data,
            residue_representation="standard",
        )

    @overload
    def montgomery_residues_to_standard_residues_(
        self, plaintext: Plaintext
    ) -> Plaintext: ...

    @overload
    def montgomery_residues_to_standard_residues_(
        self, plaintext: CompressedPlaintext
    ) -> CompressedPlaintext: ...

    def montgomery_residues_to_standard_residues_(
        self,
        plaintext: Plaintext | CompressedPlaintext,
    ) -> Plaintext | CompressedPlaintext:
        r"""Convert plaintext rows to standard residues in place.

        This dispatches ``fhelium_rns.montgomery_to_standard`` and returns the input plaintext
        without changing its polynomial, rows, or actual scale."""

        return self.montgomery_residues_to_standard_residues(
            plaintext,
            inplace=True,
        )

    def rescale_divisor(
        self,
        source: Sequence[int] | Ciphertext,
        target: Sequence[int] | None = None,
    ) -> Fraction:
        r"""Return the rescale ratio $D/R$ from the Q basis ``source`` to ``target``.

        ``source`` is given as prime ids or as a ciphertext's Q basis;
        ``target`` defaults to the chain basis after ``source``. $D$ is the
        product of the primes leaving the basis and $R$ the product of the
        primes entering it. :meth:`rescale` maps each ciphertext coefficient
        $x$ to $\lfloor xR/D \rceil$ and the actual scale $\Delta$ to
        $\Delta R/D$."""

        return self.parameters.rescale_divisor(
            self._basis(source), None if target is None else tuple(target)
        )

    def rescale_output_scale(
        self,
        input_scale: float,
        source: Sequence[int] | Ciphertext,
        target: Sequence[int] | None = None,
    ) -> float:
        r"""Compute the per-value actual scale after one rescale.

        For input scale $\Delta$ and the rescale ratio $\rho=D/R$ of
        :meth:`rescale_divisor` from ``source`` to ``target``, the result is
        $\Delta'=\Delta/\rho$. This helper performs no residue arithmetic."""

        scale = coerce_scale(input_scale, value_name="input_scale")
        return coerce_scale(
            quotient_scale(scale, self.rescale_divisor(source, target)),
            value_name="rescale output",
        )

    def rescale(
        self,
        value: Ciphertext,
        basis: Sequence[int] | None = None,
        *,
        rounding: Literal["nearest", "floor"] = "nearest",
        inplace: bool = False,
    ) -> Ciphertext:
        r"""Rescale from the Q basis $B$ of ``value`` to ``basis`` $B'$, by default the chain basis after $B$.

        The input is Q or QP residue data in coefficient/standard or
        NTT/Montgomery representation. ``fhelium_rns.rescale`` maps each
        coefficient $x$ to $\lfloor (xR+H)/D \rfloor$ over $B'$, where $D$ is
        the product of $B\setminus B'$, $R$ the product of
        $B'\setminus B$, and $H=(D-1)/2$ for nearest rounding; either set may
        contain several primes. With NTT input, the dropped rows determine one
        coefficient correction, whose transform is added to the scaled target
        evaluations. The actual scale becomes $\Delta R/D$. A basis outside
        the chain requires ``basis``; :class:`~fhelium.errors.ChainEndError`
        reports a missing next basis."""

        if rounding not in {"nearest", "floor"}:
            raise ValueError("rounding must be 'nearest' or 'floor'")
        source = self._q_basis(value)
        target = (
            self.parameters.chain.next(source)
            if basis is None
            else tuple(basis)
        )
        next_prime_ids = self._rns_layout.prime_ids(
            target, include_p=value.modulus_basis == "QP"
        )
        ratio = self.parameters.transition_ratio(source, target)
        input_domain = value.polynomial_domain
        data = cast(
            torch.Tensor,
            self._execute(
                "fhelium_rns.rescale",
                value.data,
                attributes={
                    "source_prime_ids": tuple(value.prime_ids),
                    "target_prime_ids": next_prime_ids,
                    "rounding": rounding,
                    "input_domain": input_domain,
                    "output_domain": input_domain,
                },
                bases=self._operand_bases(value),
            ),
        )
        if inplace:
            value.data = data
            value.prime_ids = next_prime_ids
            value.scale = quotient_scale(value.scale, ratio)
            return value
        return _ciphertext_result(
            value,
            data,
            prime_ids=next_prime_ids,
            scale=quotient_scale(value.scale, ratio),
        )

    def rescale_(
        self,
        value: Ciphertext,
        basis: Sequence[int] | None = None,
        *,
        rounding: Literal["nearest", "floor"] = "nearest",
    ) -> Ciphertext:
        r"""Rescale $value$ in place as :meth:`rescale` and return it.

        The value's data, prime ids and scale are replaced by the result of
        :meth:`rescale`."""

        return self.rescale(value, basis, rounding=rounding, inplace=True)

    def modulus_raise(
        self, value: Ciphertext, basis: Sequence[int] | None = None
    ) -> Ciphertext:
        r"""Centered-extend each coefficient component into the Q basis ``basis``, by default the first chain basis.

        For source product q, each component uses its representative in
        [-(q-1)/2,(q-1)/2] before reduction modulo the target primes. Output
        remains CT2 coefficient/standard, with unchanged actual scale and batch
        shape. Its decryption phase includes q times an integer polynomial.
        Input storage is preserved and output owns new storage.
        """
        self._validator.validate_ciphertext(value)
        value.assert_state(
            polynomial_domain="coefficient",
            residue_representation="standard",
            modulus_basis="Q",
            components=2,
        )
        target = self._basis(basis)
        dispatcher = self._dispatcher_for(value.device)
        tensors, facts = dispatcher.device_resources.modulus_raise_operands(
            value.prime_ids, target
        )
        data = cast(
            torch.Tensor,
            self._execute(
                "fhelium_ckks.modulus_raise",
                value.data,
                *tensors.values(),
                attributes={
                    **facts,
                    "prime_ids": target,
                    "parameter_names": tuple(tensors),
                },
            ),
        )
        return _ciphertext_result(value, data, prime_ids=target)

    def encapsulated_modulus_raise(
        self,
        value: Ciphertext,
        low_key: KeySwitchKey,
        return_key: KeySwitchKey,
        *,
        low_p_moduli: tuple[int, ...],
        return_prime: int,
        return_p_moduli: tuple[int, ...],
        basis: Sequence[int] | None = None,
        moddown_rounding: Literal["nearest", "floor"] = "nearest",
    ) -> Ciphertext:
        r"""Switch to an intermediate relation, center-raise and return to the source key.

        Low digits encode P_low*E_j*s under t. The return digit encodes
        D*t under s, D=guard*P_return, across [guard, full Q, P_return]. After
        the low switch, centered components c_i feed (c0,0)+Round(c1*H/D).
        Input/output use CT2 coefficient/standard Q, with unchanged actual
        scale and batch shape. ``basis`` selects the output Q basis, by default the first chain basis.
        Both key values are supplied operands; execution generates no keys.
        """
        self._validator.validate_ciphertext(value)
        value.assert_state(
            polynomial_domain="coefficient",
            residue_representation="standard",
            modulus_basis="Q",
            components=2,
        )
        target = self._basis(basis)
        if moddown_rounding not in {"nearest", "floor"}:
            raise ValueError("moddown_rounding must be nearest or floor")
        low_p_moduli, return_p_moduli = (
            tuple(low_p_moduli),
            tuple(return_p_moduli),
        )
        low_key = cast(
            KeySwitchKey,
            self._key_on_device(
                low_key,
                value.device,
                operation_name="encapsulated_modulus_raise",
            ),
        )
        return_key = cast(
            KeySwitchKey,
            self._key_on_device(
                return_key,
                value.device,
                operation_name="encapsulated_modulus_raise",
            ),
        )
        dispatcher = self._dispatcher_for(value.device)
        tensors, facts = (
            dispatcher.device_resources.encapsulated_modulus_raise_operands(
                value.prime_ids,
                target,
                low_p_moduli,
                return_prime,
                return_p_moduli,
                rounding=moddown_rounding,
            )
        )
        if low_key.is_expanded != return_key.is_expanded:
            raise ValueError("Encapsulation keys must share one storage form")
        components = low_key.data.size(1)
        shapes = (
            (
                len(cast(tuple, facts["low_digits"])),
                components,
                value.limb_count + len(low_p_moduli),
                self.ring_dimension,
            ),
            (
                1,
                components,
                len(self.parameters.chain.prime_ids) + 1 + len(return_p_moduli),
                self.ring_dimension,
            ),
        )
        for key, shape in zip((low_key, return_key), shapes, strict=True):
            if key.data.shape != shape or key.data.dtype != value.data.dtype:
                raise ValueError(
                    "Encapsulation key shape or word format differs from the declared basis"
                )
            if (
                key.polynomial_domain != "ntt"
                or key.residue_representation != "montgomery"
                or key.modulus_basis != "QP"
            ):
                raise ValueError(
                    "Encapsulation keys must use QP NTT/Montgomery form"
                )
        data = cast(
            torch.Tensor,
            self._execute(
                "fhelium_ckks.encapsulated_modulus_raise",
                value.data,
                low_key.data,
                return_key.data,
                *self._key_seeds([low_key, return_key]),
                *tensors.values(),
                attributes={
                    **facts,
                    "key_rounds": low_key.generated_rounds,
                    "parameter_names": tuple(tensors),
                    "prime_ids": target,
                    "low_p_moduli": low_p_moduli,
                    "return_prime": return_prime,
                    "return_p_moduli": return_p_moduli,
                    "moddown_rounding": moddown_rounding,
                },
            ),
        )
        return _ciphertext_result(value, data, prime_ids=target)

    def mod_switch(
        self,
        value: Ciphertext,
        basis: Sequence[int],
        *,
        inplace: bool = False,
    ) -> Ciphertext:
        r"""Move a ciphertext from its Q basis $B$ to the Q basis ``basis`` $B'$.

        When $B'\subseteq B$, the result retains the rows of $B'$ (and the
        auxiliary rows of a QP value) with unchanged residues and actual
        scale; IR represents this row selection by
        ``fhelium_rns.restrict_basis``. Otherwise $B'$ is a chain basis with
        default scale $\Delta'$; with $\rho=D/R$ for $D=B\setminus B'$ and
        $R=B'\setminus B$, the value is multiplied by the integer
        $c=\operatorname{round}(\Delta'\rho/\Delta)$ and rescaled once from
        $B$ to $B'$; the result records $\Delta'$, whose relative difference
        from the arithmetic scale $\Delta c/\rho$ is at most $1/(2c)$."""

        target = tuple(basis)
        prime_ids = self._rns_layout.prime_ids(
            target, include_p=value.modulus_basis == "QP"
        )
        source_ids = tuple(value.prime_ids)
        if set(prime_ids) <= set(source_ids):
            start = source_ids.index(prime_ids[0])
            if source_ids[start : start + len(prime_ids)] == prime_ids:
                selected = value.data.narrow(-2, start, len(prime_ids))
                data = selected if inplace else selected.clone()
            else:
                data = value.data.index_select(
                    -2,
                    torch.tensor(
                        [source_ids.index(i) for i in prime_ids],
                        device=value.data.device,
                    ),
                )
            scale = value.scale
        else:
            source = self._q_basis(value)
            if set(source) <= set(target):
                raise ValueError(
                    "mod_switch to a basis that drops no prime requires modulus_raise"
                )
            ratio = self.parameters.transition_ratio(source, target)
            scale = self.parameters.chain.scale(target)
            multiplier = round(Fraction(scale) * ratio / Fraction(value.scale))
            scaled = self.multiply_integer_scalar(value, multiplier)
            data = cast(
                torch.Tensor,
                self._execute(
                    "fhelium_rns.rescale",
                    scaled.data,
                    attributes={
                        "source_prime_ids": source_ids,
                        "target_prime_ids": prime_ids,
                        "rounding": "nearest",
                        "input_domain": value.polynomial_domain,
                        "output_domain": value.polynomial_domain,
                    },
                    bases=self._operand_bases(value),
                ),
            )
        if inplace:
            value.data = data
            value.prime_ids = prime_ids
            value.scale = scale
            return value
        return _ciphertext_result(
            value,
            data,
            prime_ids=prime_ids,
            scale=scale,
        )

    def mod_switch_(
        self,
        value: Ciphertext,
        basis: Sequence[int],
    ) -> Ciphertext:
        r"""Move $value$ in place to the Q basis ``basis`` and return it."""

        return self.mod_switch(value, basis, inplace=True)

    def reinterpret_at_scale(
        self,
        value: Ciphertext,
        target_scale: float,
        *,
        max_relative_change: float | None = None,
        inplace: bool = False,
    ) -> Ciphertext:
        r"""Replace actual-scale metadata without arithmetic.

        The payload, prime rows, polynomial domain, and Montgomery state are
        copied unchanged while scale $\Delta$ becomes ``target_scale``
        $\Delta'$.  Decoding therefore interprets the same coefficients as
        $x/\Delta'$.  Eager performs the metadata change directly; IR represents it
        with ``fhelium_rns.reinterpret_scale``."""

        scale = reinterpreted_scale(
            value.scale, target_scale, max_relative_change
        )
        if inplace:
            value.scale = scale
            return value
        return _ciphertext_result(value, value.data.clone(), scale=scale)

    def reinterpret_at_scale_(
        self,
        value: Ciphertext,
        target_scale: float,
        *,
        max_relative_change: float | None = None,
    ) -> Ciphertext:
        r"""Replace $value$'s actual-scale metadata in place and return it.

        No residues or rows change.  ``max_relative_change`` limits the permitted
        ratio between the old and new scale."""

        return self.reinterpret_at_scale(
            value,
            target_scale,
            max_relative_change=max_relative_change,
            inplace=True,
        )

    def multiply(
        self,
        lhs: Ciphertext,
        rhs: Ciphertext,
    ) -> Ciphertext:
        r"""Multiply two CT2 ciphertexts into one CT3 ciphertext.

        Both inputs are two-component NTT/Montgomery ciphertexts with matching
        active prime rows.  For $a=(a_0,a_1)$ and $b=(b_0,b_1)$,
        ``fhelium_ckks.multiply`` computes
        $(a_0b_0,\ a_0b_1+a_1b_0,\ a_1b_1)$ in each active-prime negacyclic ring.
        The ``native-ct2-convolution`` implementation consumes NTT/Montgomery inputs.
        Prime rows are retained, and actual scale becomes
        $\Delta_a\Delta_b$; relinearization and rescaling remain separate calls.

        Operand batch shapes broadcast as in :func:`torch.broadcast_shapes`: right-aligned, with a missing or size-one axis repeated, and the result has the broadcast batch shape."""

        if any(
            value.polynomial_domain != "ntt"
            or value.residue_representation != "montgomery"
            for value in (lhs, rhs)
        ):
            raise ValueError(
                "Ciphertext multiplication requires NTT/Montgomery inputs; "
                "convert with coefficient_domain_to_ntt_domain"
            )
        result_scale = product_scale(lhs.scale, rhs.scale)
        bases = self._operand_bases(lhs, rhs)
        data = cast(
            torch.Tensor,
            self._execute(
                "fhelium_ckks.multiply",
                _batch_aligned(lhs, rhs),
                _batch_aligned(rhs, lhs),
                prime_ids=lhs.prime_ids,
                bases=bases,
                implementation="native-ct2-convolution",
            ),
        )
        return _ciphertext_result(
            lhs,
            data,
            scale=result_scale,
        )

    def _require_coefficient_bound(
        self, magnitude: float, prime_ids: Sequence[int]
    ) -> None:
        r"""Require an integer coefficient magnitude below $\prod_i q_i/2$.

        The residues modulo the primes ``prime_ids`` determine an integer
        coefficient $x$ only for $|x| < \prod_i q_i/2$."""

        modulus = 1
        for prime_id in prime_ids:
            modulus *= self.parameters.primes[prime_id]
        if not 2 * magnitude < modulus:
            raise ValueError(
                f"Encoded coefficient magnitude {magnitude:.6g} is not below "
                f"half the modulus product 2^{modulus.bit_length() - 1}"
            )

    def multiply_constant(
        self,
        ciphertext: Ciphertext,
        constant: complex | float | int,
        *,
        output_scale: float | None = None,
        rescale: bool = True,
    ) -> Ciphertext:
        r"""Multiply the represented message by a constant $u$.

        With ``rescale=True``, a ciphertext $(c,\Delta)$ on chain basis $B$ with
        rescale ratio $\rho$ to the next chain basis $B'$ and target scale
        $\Delta'$ (``output_scale``, default the chain scale of $B'$) is
        multiplied by the compact plaintext of the constant slot vector $u$
        encoded at scale $\Delta_p=\Delta'\rho/\Delta$.
        The constant polynomial is
        $\operatorname{RandRound}(\Re(u)\Delta_p)+
        \operatorname{RandRound}(\Im(u)\Delta_p)X^{N/2}$, with rounding drawn
        from the encoding stream. The product is rescaled once, so the result is
        on $B'$ with actual scale $\Delta\Delta_p/\rho=\Delta'$. Complex
        $u$ is supported; the result keeps the input polynomial domain.

        With ``rescale=False``, ``fhelium_ckks.multiply_scalar`` multiplies every
        component by the integer $k=\operatorname{RandRound}(u\delta)$ modulo
        all active primes, where $\delta=\Delta'/\Delta$ and the default
        $\Delta'=\Delta^2$ ($\delta=\Delta$). Rows, component count and
        representation are preserved and the actual scale becomes $\Delta\delta$.
        This path accepts real $u$ only.
        """

        if rescale:
            basis = ciphertext.prime_ids
            divisor = float(self.parameters.rescale_divisor(basis))
            target = (
                self.parameters.chain.scale(self.parameters.chain.next(basis))
                if output_scale is None
                else float(output_scale)
            )
            plaintext_scale = (
                ciphertext.scale
                if target == ciphertext.scale * ciphertext.scale / divisor
                else target * divisor / ciphertext.scale
            )
            value = complex(constant)
            self._require_coefficient_bound(
                max(abs(value.real), abs(value.imag)) * plaintext_scale,
                ciphertext.prime_ids,
            )
            plaintext = self.prepare_compressed_plaintext(
                torch.full(
                    (1,),
                    value,
                    dtype=torch.complex128,
                    device=ciphertext.device,
                ),
                basis=basis,
                scale=plaintext_scale,
                device=ciphertext.device,
                polynomial_domain="ntt",
            )
            coefficient = ciphertext.polynomial_domain == "coefficient"
            source = (
                self.coefficient_domain_to_ntt_domain(ciphertext)
                if coefficient
                else ciphertext
            )
            result = self.rescale(self.multiply_plaintext(source, plaintext))
            return (
                self.ntt_domain_to_coefficient_domain(result)
                if coefficient
                else result
            )
        if isinstance(constant, complex):
            raise TypeError(
                "multiply_constant without rescale requires a real constant"
            )
        return self._multiply_scalar(
            ciphertext,
            constant,
            scalar_scale=None
            if output_scale is None
            else float(output_scale) / ciphertext.scale,
        )

    def _multiply_scalar(
        self,
        ciphertext: Ciphertext,
        scalar: int | float,
        *,
        scalar_scale: float | None = None,
    ) -> Ciphertext:
        """Emit ``fhelium_ckks.multiply_scalar`` with scalar scale (default the input scale)."""

        actual_scalar_scale = coerce_scale(
            ciphertext.scale if scalar_scale is None else scalar_scale,
            value_name="multiply_constant scalar scale",
        )
        self._require_coefficient_bound(
            abs(float(scalar)) * actual_scalar_scale, ciphertext.prime_ids
        )
        result_scale = coerce_scale(
            product_scale(ciphertext.scale, actual_scalar_scale),
            value_name="multiply_constant result",
        )
        data = cast(
            torch.Tensor,
            self._execute(
                "fhelium_ckks.multiply_scalar",
                ciphertext.data,
                attributes={
                    "scalar": float(scalar),
                    "scalar_scale": actual_scalar_scale,
                },
                prime_ids=ciphertext.prime_ids,
                bases=self._operand_bases(ciphertext),
            ),
        )
        return _ciphertext_result(ciphertext, data, scale=result_scale)

    def multiply_by_monomial(
        self, ciphertext: Ciphertext, exponent: int
    ) -> Ciphertext:
        r"""Multiply every component by $X^e$ in $\mathbb{Z}[X]/(X^N+1)$.

        The coefficient axis of each component and limb is negacyclically
        shifted, $c'(X)=X^e c(X)\bmod(X^N+1)$, and reduced into $[0,q_i)$.
        $X^{N/2}$ multiplies every slot by $i$.
        No modulus is consumed: actual scale, rows and representation are
        preserved. The input uses coefficient-domain standard residues.
        """

        ciphertext.assert_state(
            polynomial_domain="coefficient", residue_representation="standard"
        )
        self.validate_ciphertext(ciphertext)
        degree = self.parameters.ring.N
        exponent %= 2 * degree
        shift = exponent % degree
        data = (
            torch.roll(ciphertext.data, shift, dims=-1)
            if shift
            else ciphertext.data.clone()
        )
        if shift:
            data = torch.cat((-data[..., :shift], data[..., shift:]), dim=-1)
        if exponent >= degree:
            data = -data
        moduli = torch.tensor(
            [self.parameters.primes[index] for index in ciphertext.prime_ids],
            dtype=data.dtype,
            device=data.device,
        ).view(*([1] * (data.ndim - 2)), -1, 1)
        return ciphertext.with_data(torch.remainder(data, moduli))

    def multiply_integer_scalar(
        self,
        ciphertext: Ciphertext,
        scalar: int,
    ) -> Ciphertext:
        r"""Multiply every ciphertext component by an integer $k$.

        ``fhelium_rns.multiply_integer_scalar`` computes $c'_j=kc_j$ modulo each active
        prime through ``native-ckks-scalar-arithmetic``.  Because $k$ is unscaled,
        actual scale, rows, component count, and representation do not change."""

        data = cast(
            torch.Tensor,
            self._execute(
                "fhelium_rns.multiply_integer_scalar",
                ciphertext.data,
                attributes={"scalar": integer_index(scalar)},
                prime_ids=ciphertext.prime_ids,
                bases=self._operand_bases(ciphertext),
            ),
        )
        return _ciphertext_result(ciphertext, data)

    def add_plaintext(
        self,
        ciphertext: Ciphertext,
        plaintext: Plaintext | CompressedPlaintext,
        *,
        inplace: bool = False,
    ) -> Ciphertext:
        r"""Add a prepared plaintext polynomial to ciphertext component zero.

        For ordinary RNS plaintext $p$, ``fhelium_rns.add_plaintext`` computes
        $(c_0+p,c_1,\ldots)$ through ``native-plaintext-arithmetic``.  Compressed
        input dispatches ``fhelium_rns.add_compressed_plaintext`` and expands the same values
        logically.  Matching prime rows and actual scale are required; output
        state and later components are preserved.

        The plaintext batch shape and the ciphertext batch shape broadcast as in :func:`torch.broadcast_shapes`: right-aligned, with a missing or size-one axis repeated. The result has the broadcast batch shape, and components after component zero repeat along the axes of the plaintext batch. ``inplace=True`` requires the ciphertext to have the broadcast batch shape."""

        require_matching_operands(
            "add_plaintext", ciphertext, plaintext, scale=True, plaintext=True
        )
        if isinstance(plaintext, CompressedPlaintext):
            if (
                plaintext.residue_representation != "montgomery"
                or plaintext.polynomial_domain != ciphertext.polynomial_domain
                or ciphertext.residue_representation
                != (
                    "montgomery"
                    if ciphertext.polynomial_domain == "ntt"
                    else "standard"
                )
            ):
                raise ValueError(
                    "Compressed addition requires matching domains and a Montgomery plaintext"
                )
            inputs = [_batch_aligned(ciphertext, plaintext), plaintext.data]
            if plaintext.implicit_data is not None:
                inputs.append(plaintext.implicit_data.unsqueeze(-1))
            data = cast(
                torch.Tensor,
                self._execute(
                    "fhelium_rns.add_compressed_plaintext",
                    *inputs,
                    attributes={
                        "compression_layout": plaintext.compression_layout,
                        "polynomial_domain": ciphertext.polynomial_domain,
                    },
                    prime_ids=ciphertext.prime_ids,
                    in_place=inplace,
                ),
            )
            return (
                ciphertext if inplace else _ciphertext_result(ciphertext, data)
            )
        prepared = plaintext
        if prepared.data is None:
            raise ValueError("Plaintext addition requires RNS Tensor data")
        if prepared.polynomial_domain != ciphertext.polynomial_domain:
            raise ValueError(
                "Plaintext addition requires matching polynomial domains"
            )
        if (
            prepared.residue_representation != "montgomery"
            or (
                ciphertext.polynomial_domain == "coefficient"
                and ciphertext.residue_representation != "standard"
            )
            or (
                ciphertext.polynomial_domain == "ntt"
                and ciphertext.residue_representation != "montgomery"
            )
        ):
            raise ValueError(
                "Plaintext addition requires a Montgomery plaintext and a "
                "coefficient/standard or NTT/Montgomery ciphertext"
            )
        prepared_data = cast(torch.Tensor, prepared.data)
        bases = self._operand_bases(ciphertext, prepared)
        data = cast(
            torch.Tensor,
            self._execute(
                "fhelium_rns.add_plaintext",
                _batch_aligned(ciphertext, prepared),
                prepared_data,
                attributes={"polynomial_domain": ciphertext.polynomial_domain},
                prime_ids=ciphertext.prime_ids,
                bases=bases,
                in_place=inplace,
            ),
        )
        if inplace:
            return ciphertext
        return _ciphertext_result(ciphertext, data)

    def add_plaintext_(
        self,
        ciphertext: Ciphertext,
        plaintext: Plaintext | CompressedPlaintext,
    ) -> Ciphertext:
        r"""Add prepared plaintext $p$ into ciphertext component zero in place.

        This is the in-place ordinary/compressed plaintext addition path and returns
        the input ciphertext with unchanged represented state."""

        return self.add_plaintext(ciphertext, plaintext, inplace=True)

    def multiply_plaintext(
        self,
        ciphertext: Ciphertext,
        plaintext: Plaintext | CompressedPlaintext,
        *,
        inplace: bool = False,
    ) -> Ciphertext:
        r"""Multiply each ciphertext component by a prepared plaintext.

        For NTT/Montgomery plaintext $p$, ``fhelium_rns.multiply_plaintext`` computes
        $c'_j=c_jp$ pointwise modulo every active prime.  Compressed input dispatches
        ``fhelium_rns.multiply_compressed_plaintext`` for the same expanded polynomial.
        Prime rows, and component count remain; actual scale becomes
        $\Delta_c\Delta_p$, with no implicit rescale.

        The plaintext batch shape and the ciphertext batch shape broadcast as in :func:`torch.broadcast_shapes`: right-aligned, with a missing or size-one axis repeated, and the result has the broadcast batch shape. ``inplace=True`` requires the ciphertext to have that batch shape."""

        if isinstance(plaintext, CompressedPlaintext):
            if (
                plaintext.residue_representation != "montgomery"
                or plaintext.polynomial_domain != "ntt"
            ):
                raise ValueError(
                    "Compressed plaintext multiplication requires NTT/Montgomery data"
                )
            result_scale = product_scale(ciphertext.scale, plaintext.scale)
            data = cast(
                torch.Tensor,
                self._execute(
                    "fhelium_rns.multiply_compressed_plaintext",
                    _batch_aligned(ciphertext, plaintext),
                    plaintext.data,
                    *(
                        (plaintext.implicit_data.unsqueeze(-1),)
                        if plaintext.implicit_data is not None
                        else ()
                    ),
                    attributes={
                        "compression_layout": plaintext.compression_layout
                    },
                    prime_ids=ciphertext.prime_ids,
                    in_place=inplace,
                    bases=(
                        ciphertext.modulus_basis,
                        plaintext.modulus_basis,
                    ),
                ),
            )
            if inplace:
                ciphertext.data = data
                ciphertext.scale = result_scale
                return ciphertext
            return _ciphertext_result(
                ciphertext,
                data,
                scale=result_scale,
            )
        prepared = plaintext
        if prepared.data is None:
            raise ValueError(
                "Plaintext multiplication requires RNS Tensor data"
            )
        result_scale = product_scale(ciphertext.scale, plaintext.scale)
        prepared_data = cast(torch.Tensor, prepared.data)
        bases = self._operand_bases(ciphertext, prepared)
        data = cast(
            torch.Tensor,
            self._execute(
                "fhelium_rns.multiply_plaintext",
                _batch_aligned(ciphertext, prepared),
                prepared_data,
                prime_ids=ciphertext.prime_ids,
                bases=bases,
                in_place=inplace,
            ),
        )
        if inplace:
            ciphertext.data = data
            ciphertext.scale = result_scale
            return ciphertext
        return _ciphertext_result(
            ciphertext,
            data,
            scale=result_scale,
        )

    def multiply_plaintext_(
        self,
        ciphertext: Ciphertext,
        plaintext: Plaintext | CompressedPlaintext,
    ) -> Ciphertext:
        r"""Replace a ciphertext by its prepared-plaintext product.

        The method uses the ordinary or compressed registered multiplication path,
        updates actual scale to $\Delta_c\Delta_p$, and returns the input object."""

        return self.multiply_plaintext(ciphertext, plaintext, inplace=True)

    def _sum_plaintext_product_rows(
        self,
        ciphertexts: Sequence[Ciphertext] | Ciphertext,
        rows: Sequence[
            Sequence[Plaintext | CompressedPlaintext]
            | Plaintext
            | CompressedPlaintext
        ],
        *,
        grouped: bool,
        implementation: str | None,
        term_chunk_size: int | None,
    ) -> Ciphertext:
        ciphertexts = weighted_sum_terms(ciphertexts)
        rows = tuple(weighted_sum_terms(row) for row in rows)
        if (
            not ciphertexts
            or not rows
            or any(len(row) != len(ciphertexts) for row in rows)
        ):
            raise ValueError(
                "Weighted sums require nonempty matching ciphertext and plaintext rows"
            )
        if term_chunk_size is not None and term_chunk_size <= 0:
            raise ValueError("term_chunk_size must be positive")
        plaintexts = tuple(p for row in rows for p in row)
        first = ciphertexts[0]
        for value in ciphertexts[1:]:
            require_matching_operands("weighted sum", first, value, scale=True)
        for value in plaintexts:
            require_matching_operands(
                "weighted sum", first, value, scale=False, plaintext=True
            )
            require_matching_operands(
                "weighted sum", plaintexts[0], value, scale=True, plaintext=True
            )
        layouts = tuple(
            p.compression_layout
            if isinstance(p, CompressedPlaintext)
            else "dense"
            for p in plaintexts
        )
        if any(p.data is None for p in plaintexts):
            raise ValueError("Weighted sums require represented RNS plaintexts")
        # Each strided_sparse plaintext is followed by its implicit rows.
        payloads = tuple(
            (p, tensor)
            for p, layout in zip(plaintexts, layouts, strict=True)
            for tensor in (
                (p.data, cast(CompressedPlaintext, p).implicit_data)
                if layout == "strided_sparse"
                else (p.data,)
            )
        )
        attributes: dict[str, object] = {"term_count": len(ciphertexts)}
        if grouped:
            attributes["group_count"] = len(rows)
        if any(layout != "dense" for layout in layouts):
            attributes["plaintext_layouts"] = layouts
        if term_chunk_size is not None:
            attributes["term_chunk_size"] = term_chunk_size
        data = self._execute(
            "fhelium_rns.montgomery_weighted_sums"
            if grouped
            else "fhelium_rns.montgomery_weighted_sum",
            *(c.data for c in ciphertexts),
            *(cast(torch.Tensor, tensor) for _, tensor in payloads),
            attributes=attributes,
            prime_ids=first.prime_ids,
            bases=self._operand_bases(*ciphertexts, *(p for p, _ in payloads)),
            implementation=implementation,
        )
        return _ciphertext_result(
            first,
            cast(torch.Tensor, data),
            scale=first.scale * plaintexts[0].scale,
        )

    def sum_plaintext_products(
        self,
        ciphertexts: Sequence[Ciphertext] | Ciphertext,
        plaintexts: Sequence[Plaintext | CompressedPlaintext]
        | Plaintext
        | CompressedPlaintext,
        *,
        implementation: str | None = None,
        term_chunk_size: int | None = None,
    ) -> Ciphertext:
        r"""Compute a sum of prepared-plaintext products in one operation.

        For equally sized sequences, the result is

        $$
        y=\sum_{t=0}^{T-1}c_t p_t.
        $$

        Each argument is either a sequence of $T$ terms or one batched value
        whose first batch axis enumerates the $T$ terms; a batched value is read
        through storage-sharing views. Every ciphertext must have the same NTT/Montgomery Q or QP state,
        active rows, component shape, and actual scale.  Every prepared
        plaintext must match those rows and have a common actual scale.  The
        result preserves the ciphertext state and has scale
        $\Delta_c\Delta_p$.  The registered RNS implementation fuses the
        products and modular accumulation without materializing each product.
        ``implementation=None`` selects the registry default, the native
        kernel, which reads dense and compressed plaintexts in their stored
        layouts; a named implementation is required as requested. ``term_chunk_size`` sets the
        number of terms per launch of the Triton implementation and does not
        affect the native kernel. Compile captures the sum as one weighted-sum
        operation.
        """

        return self._sum_plaintext_product_rows(
            ciphertexts,
            (plaintexts,),
            grouped=False,
            implementation=implementation,
            term_chunk_size=term_chunk_size,
        )

    def sum_plaintext_product_groups(
        self,
        ciphertexts: Sequence[Ciphertext] | Ciphertext,
        plaintext_groups: Sequence[
            Sequence[Plaintext | CompressedPlaintext]
            | Plaintext
            | CompressedPlaintext
        ],
        *,
        implementation: str | None = None,
        term_chunk_size: int | None = None,
    ) -> Ciphertext:
        r"""Apply several prepared-plaintext rows to shared ciphertext terms.

        For $T$ ciphertexts and a caller-supplied $G\times T$ matrix of
        prepared plaintexts, batch result $g$ is

        $$
        y_g=\sum_{t=0}^{T-1}c_t p_{g,t}.
        $$

        The ciphertexts and each plaintext row are sequences or batched values
        as in :meth:`sum_plaintext_products`. Every operand follows its matching
        NTT/Montgomery state, row, shape, and scale requirements. Each
        result has scale $\Delta_c\Delta_p$ and preserves the ciphertext
        state. The output inserts the group axis as its first batch axis, so
        :meth:`Ciphertext.unbind_batch` recovers separate results. The
        operation executes the supplied rectangular matrix; it
        does not choose how a caller partitions a linear transform. A Backend
        implementation may reuse a ciphertext load across plaintext rows
        without stacking the inputs or materializing individual products.
        """

        return self._sum_plaintext_product_rows(
            ciphertexts,
            plaintext_groups,
            grouped=True,
            implementation=implementation,
            term_chunk_size=term_chunk_size,
        )

    def sum_integer_scalar_products(
        self,
        ciphertexts: Sequence[Ciphertext] | Ciphertext,
        weights: torch.Tensor | Sequence[int] | Sequence[Sequence[int]],
        *,
        weight_scale: float = 1.0,
        weight_bits: int | None = None,
    ) -> Ciphertext:
        r"""Form integer linear combinations of ciphertexts.

        For $K$ terms $c_k$ and an integer matrix $W\in\mathbb{Z}^{G\times K}$,
        ``fhelium_rns.sum_integer_scalar_products`` computes for every
        component, coefficient and active prime $q_i$

        $$
        y_g=\sum_{k=0}^{K-1}(W_{gk}\bmod q_i)\,c_k \bmod q_i .
        $$

        Each coefficient multiplies every slot of its term. The terms are a
        sequence or one batched ciphertext whose first batch axis enumerates
        them, and share rows, polynomial domain, residue
        representation and component count; the map applies in either
        domain and representation and keeps them. No rescale is applied. A
        ``[G, K]`` matrix inserts the group axis as the first batch axis;
        ``[K]`` weights return one combination.

        The result scale is $\Delta_0\,\delta$ for the first term's scale
        $\Delta_0$ and ``weight_scale`` $\delta$, the factor by which the
        integers represent real coefficients $W\approx w\delta$. Terms of
        equal scale give the decoded result $\sum_k w_{gk}m_k$; a term with
        another scale $\Delta_k$ carries the ratio $\Delta_0/\Delta_k$ in its
        weights. ``weight_bits`` $b$ declares $|W_{gk}|<2^b$ and selects the
        weight digit count of the tensor-core implementation; by default
        it is derived from host weights, while device weights and captured
        operations without it use the full digit count. With $G=K=1$ and $\delta=1$ this is
        :meth:`multiply_integer_scalar`; :meth:`sum_plaintext_product_groups`
        is the slot-dependent counterpart with plaintext coefficients.
        """

        batched = isinstance(ciphertexts, Ciphertext)
        terms = (ciphertexts,) if batched else tuple(ciphertexts)
        first = terms[0]
        matrix = torch.as_tensor(weights, dtype=torch.int64)
        if weight_bits is None and matrix.device.type == "cpu":
            weight_bits = int(matrix.abs().max()).bit_length()
        if matrix.device != first.device:
            if first.device.type == "cuda":
                matrix = matrix.pin_memory()
            matrix = matrix.to(first.device, non_blocking=True)
        count = matrix.size(-1)
        if batched and (not first.is_batched or first.batch_shape[0] != count):
            raise ValueError(
                "A batched ciphertext must enumerate the weight columns on its first batch axis"
            )
        if not batched and len(terms) != count:
            raise ValueError(
                "Integer scalar products require one weight column per term"
            )
        for value in terms[1:]:
            require_matching_operands(
                "integer scalar products", first, value, scale=False
            )
        attributes: dict[str, object] = (
            {} if weight_bits is None else {"weight_bits": int(weight_bits)}
        )
        data = self._execute(
            "fhelium_rns.sum_integer_scalar_products",
            *(value.data for value in terms),
            matrix,
            attributes=attributes,
            prime_ids=first.prime_ids,
            bases=(*self._operand_bases(*terms), None),
        )
        return _ciphertext_result(
            first,
            cast(torch.Tensor, data),
            scale=coerce_scale(
                first.scale * float(weight_scale),
                value_name="integer scalar products result",
            ),
        )

    @torch.no_grad()
    def sum_constant_products(
        self,
        ciphertexts: Sequence[Ciphertext] | Ciphertext,
        weights: torch.Tensor | Sequence[float] | Sequence[Sequence[float]],
        *,
        output_scale: float | None = None,
        rescale: bool = True,
    ) -> Ciphertext:
        r"""Form real linear combinations $y_g=\sum_k w_{gk}c_k$ of ciphertexts.

        Every coefficient multiplies all slots of its term. The terms and the
        ``[G, K]`` or ``[K]`` weights follow
        :meth:`sum_integer_scalar_products`. For a product scale $S$, each
        weight is rounded to the nearest integer
        $W_{gk}=\lfloor w_{gk}S/\Delta_k\rceil$ for the term scale $\Delta_k$,
        so the integer combination has actual scale $S$ also for terms of
        different scales.

        With ``rescale=True``, the terms on chain basis $B$ with rescale ratio
        $\rho$ to the next chain basis $B'$ and target scale $\Delta'$
        (``output_scale``, default the chain scale of $B'$) use
        $S=\Delta'\rho$, and the combination is rescaled once: the result is
        on $B'$ with actual scale $\Delta'$, as :meth:`multiply_constant`
        gives for one term. With ``rescale=False``, $S$ is ``output_scale``
        (default the square of the first term's scale), the basis is kept and
        the result has actual scale $S$. The rounding error of each
        coefficient is at most $\Delta_k/(2S)$.
        """

        batched = not isinstance(ciphertexts, Sequence)
        terms = (ciphertexts,) if batched else tuple(ciphertexts)
        first = terms[0]
        if rescale:
            basis = first.prime_ids
            target = (
                self.parameters.chain.scale(self.parameters.chain.next(basis))
                if output_scale is None
                else float(output_scale)
            )
            product_scale = target * float(
                self.parameters.rescale_divisor(basis)
            )
        else:
            product_scale = (
                first.scale * first.scale
                if output_scale is None
                else float(output_scale)
            )
        real = torch.as_tensor(weights, dtype=torch.float64)
        scales = (
            [first.scale] * real.size(-1)
            if batched
            else [value.scale for value in terms]
        )
        factors = torch.tensor(
            [product_scale / scale for scale in scales],
            dtype=torch.float64,
            device=real.device,
        )
        integers = torch.round(real * factors).to(torch.int64)
        result = self.sum_integer_scalar_products(
            ciphertexts,
            integers,
            weight_scale=product_scale / first.scale,
            # Literal weights are fixed; Tensor weights may vary per call.
            weight_bits=None
            if isinstance(weights, torch.Tensor)
            else int(integers.abs().max()).bit_length(),
        )
        return self.rescale(result) if rescale else result

    def sum_rotated_plaintext_product_groups(
        self,
        ciphertext: Ciphertext,
        rotation_keys: Sequence[RotationKey | None],
        plaintext_groups: Sequence[Sequence[Plaintext | CompressedPlaintext]],
        *,
        moddown_rounding: Literal["nearest", "floor"] = "nearest",
        basis_conversion: Literal["exact", "crt", "normalized_crt"] = "exact",
    ) -> Ciphertext:
        r"""Apply prepared-plaintext rows to one direct rotation group.

        A ``None`` key denotes the unrotated input; each other entry supplies
        its own signed rotation step. For $T$ entries and a caller-supplied
        $G\times T$ plaintext matrix, output batch $g$ is

        $$
        y_g=\sum_{t=0}^{T-1}p_{g,t}\operatorname{Rot}_{b_t}(c).
        $$

        The input is coefficient/standard Q CT2. Every direct rotation
        completes hybrid key switching and ModDown before its NTT/Montgomery
        plaintext product. The output inserts a first batch axis of length
        $G$, keeps the input rows, and has scale $\Delta_c\Delta_p$.
        The caller supplies the group membership and key inventory; Backend
        execution may reuse digit preparation and ciphertext loads within
        these supplied groups.

        ``moddown_rounding`` selects nearest (default) or floor division by
        the auxiliary-prime product during key switching. ``basis_conversion``
        selects both RNS basis conversions of key switching. ``"exact"`` lifts
        each digit to QP with its Garner representative and ``"crt"`` with the
        raw CRT sum; both remove P with the exact remainder. ``"normalized_crt"``
        uses centered CRT sums for the digit lift and for the remainder of the
        removed primes, so the quotient is nearest-rounded up to an integer
        error smaller than half the number of removed primes, and
        ``moddown_rounding`` does not apply."""

        if not rotation_keys or not plaintext_groups:
            raise ValueError(
                "sum_rotated_plaintext_product_groups requires non-empty "
                "rotations and groups"
            )
        if sum(key is None for key in rotation_keys) > 1:
            raise ValueError("the unrotated entry may occur at most once")
        term_count = len(rotation_keys)
        if any(len(group) != term_count for group in plaintext_groups):
            raise ValueError(
                "each plaintext group must contain one term per rotation"
            )
        if any(
            isinstance(p, CompressedPlaintext)
            for group in plaintext_groups
            for p in group
        ):
            keys = [key for key in rotation_keys if key is not None]
            rotated = iter(
                self.rotate_many_with_keys(
                    ciphertext,
                    keys,
                    output_domain="ntt",
                    moddown_rounding=moddown_rounding,
                    basis_conversion=basis_conversion,
                )
            )
            terms = [
                self.coefficient_domain_to_ntt_domain(ciphertext)
                if key is None
                else next(rotated)
                for key in rotation_keys
            ]
            return self.sum_plaintext_product_groups(terms, plaintext_groups)
        selected_keys = [
            cast(
                RotationKey,
                self._key_on_device(
                    key,
                    ciphertext.device,
                    operation_name="sum_rotated_plaintext_product_groups",
                ),
            )
            for key in rotation_keys
            if key is not None
        ]
        plaintexts = tuple(
            plaintext for group in plaintext_groups for plaintext in group
        )
        plaintext_data: list[torch.Tensor] = []
        for plaintext in plaintexts:
            if plaintext.data is None:
                raise ValueError(
                    "sum_rotated_plaintext_product_groups requires RNS plaintext data"
                )
            plaintext_data.append(plaintext.data)
        first_plaintext = plaintext_groups[0][0]
        baby_steps = tuple(
            0 if key is None else key.rotation_step for key in rotation_keys
        )
        data = cast(
            torch.Tensor,
            self._execute(
                "fhelium_ckks.grouped_rotation_weighted_sum",
                ciphertext.data,
                *(key.data for key in selected_keys),
                *plaintext_data,
                *self._key_seeds(selected_keys),
                attributes={
                    **self._key_switch_attributes(ciphertext, selected_keys),
                    "moddown_rounding": moddown_rounding,
                    "basis_conversion": basis_conversion,
                    "baby_steps": baby_steps,
                    "rotation_steps": tuple(
                        key.rotation_step for key in selected_keys
                    ),
                    "term_count": term_count,
                    "group_count": len(plaintext_groups),
                },
                bases=self._operand_bases(ciphertext, *plaintexts),
                implementation="native-grouped-rotation-weighted-sum",
            ),
        )
        return _ciphertext_result(
            ciphertext,
            data,
            scale=ciphertext.scale * first_plaintext.scale,
            polynomial_domain="ntt",
            residue_representation="montgomery",
        )

    def relinearize(
        self,
        value: Ciphertext,
        key: RelinearizationKey | None = None,
        *,
        rescale: bool = False,
        rescale_rounding: Literal["nearest", "floor"] = "nearest",
        output_domain: PolynomialDomain = "coefficient",
        moddown_rounding: Literal["nearest", "floor"] = "nearest",
        basis_conversion: Literal["exact", "crt", "normalized_crt"] = "exact",
    ) -> Ciphertext:
        r"""Relinearize CT3, optionally dividing by the next complete Q group.

        The input has three NTT-domain components in Montgomery representation.

        The key is selected for the input Q basis. With its auxiliary product P, products-only key accumulator v and original components a=(c0,c1), the ordinary result is floor((v+Hp)/P)+a. If rescale=True, the shared quotient is floor((v+P*a+Hp+P*Hd)/(P*D)), where D is the complete next Q-group product. moddown_rounding and rescale_rounding independently select zero or half-product offsets for the exact remainder; basis_conversion="normalized_crt" replaces the P offset with a centered CRT remainder over P and keeps the exact quotient by D under rescale_rounding. Rescaling returns CT2 on the next chain basis, Q minus D, with scale/D; otherwise those fields are preserved. output_domain selects coefficient/standard or NTT/Montgomery storage for the same equation.
        """
        if rescale_rounding not in {"nearest", "floor"}:
            raise ValueError("rescale_rounding must be nearest or floor")
        output_ids = (
            self.parameters.chain.next(value.prime_ids)
            if rescale
            else value.prime_ids
        )
        if output_domain not in ("coefficient", "ntt"):
            raise ValueError("output_domain must be 'coefficient' or 'ntt'")
        selected = (
            self._evaluation_key(
                RelinearizationKey,
                None,
                value.prime_ids,
                value.device,
                rescale=rescale,
            )
            if key is None
            else key
        )
        selected = cast(
            RelinearizationKey,
            self._key_on_device(
                selected,
                value.device,
                operation_name="relinearize",
            ),
        )
        data = cast(
            torch.Tensor,
            self._execute(
                "fhelium_ckks.relinearize",
                value.data,
                selected.data,
                *self._key_seeds([selected]),
                bases=("Q",),
                attributes={
                    **self._key_switch_attributes(value, [selected]),
                    "moddown_rounding": moddown_rounding,
                    "basis_conversion": basis_conversion,
                    "output_domain": output_domain,
                    "rescale": rescale,
                    "rescale_rounding": rescale_rounding,
                },
                implementation="native-relinearize-streaming",
            ),
        )
        return _ciphertext_result(
            value,
            data,
            prime_ids=output_ids,
            scale=quotient_scale(
                value.scale,
                self.parameters.rescale_divisor(value.prime_ids)
                if rescale
                else 1,
            ),
            polynomial_domain=output_domain,
            residue_representation=output_residues(output_domain),
        )

    def switch_key(
        self,
        value: Ciphertext,
        key: KeySwitchKey,
        *,
        output_domain: PolynomialDomain = "coefficient",
        moddown_rounding: Literal["nearest", "floor"] = "nearest",
        basis_conversion: Literal["exact", "crt", "normalized_crt"] = "exact",
    ) -> Ciphertext:
        r"""Switch a CT2 ciphertext from a source secret to a destination secret.

        The input is a two-component coefficient/standard Q ciphertext.  For
        $c_0+c_1s_{src}$, hybrid key switching maps the second term to
        corrections $(d_0,d_1)$ under $s_{dst}$, producing
        $(c_0+d_0,d_1)$. ``fhelium_ckks.switch_key`` dispatches the whole operation
        through one streaming hybrid-RNS implementation, which shares its QP
        accumulator across decomposition digits. ``output_domain="ntt"``
        combines $c_0$ with its correction before the forward transform.
        Q rows, actual scale, and CT2 shape are preserved.

        ``moddown_rounding`` selects nearest (default) or floor division by
        the auxiliary-prime product during key switching. ``basis_conversion``
        selects both RNS basis conversions of key switching. ``"exact"`` lifts
        each digit to QP with its Garner representative and ``"crt"`` with the
        raw CRT sum; both remove P with the exact remainder. ``"normalized_crt"``
        uses centered CRT sums for the digit lift and for the remainder of the
        removed primes, so the quotient is nearest-rounded up to an integer
        error smaller than half the number of removed primes, and
        ``moddown_rounding`` does not apply."""

        if output_domain not in ("coefficient", "ntt"):
            raise ValueError("output_domain must be 'coefficient' or 'ntt'")
        selected = cast(
            KeySwitchKey,
            self._key_on_device(
                key, value.device, operation_name="key switching"
            ),
        )
        data = cast(
            torch.Tensor,
            self._execute(
                "fhelium_ckks.switch_key",
                value.data,
                selected.data,
                *self._key_seeds([selected]),
                attributes={
                    **self._key_switch_attributes(value, [selected]),
                    "moddown_rounding": moddown_rounding,
                    "basis_conversion": basis_conversion,
                    "output_domain": output_domain,
                },
                bases=("Q",),
                implementation="native-key-switch-streaming",
            ),
        )
        return _ciphertext_result(
            value,
            data,
            polynomial_domain=output_domain,
            residue_representation=output_residues(output_domain),
        )

    def rotate_with_key(
        self,
        value: Ciphertext,
        key: RotationKey,
        *,
        output_domain: PolynomialDomain = "coefficient",
        moddown_rounding: Literal["nearest", "floor"] = "nearest",
        basis_conversion: Literal["exact", "crt", "normalized_crt"] = "exact",
    ) -> Ciphertext:
        r"""Apply the slot displacement carried by a direct rotation key.

        The input is a two-component coefficient/standard or NTT/Montgomery Q
        ciphertext. The call dispatches ``fhelium_ckks.rotate`` to
        ``native-rotate-streaming``. Its
        Galois automorphism $\sigma_g:X\mapsto X^g$ rotates encoded slots and hybrid
        key switching restores secret $s$ from $\sigma_g(s)$.  CT2 shape,
        active Q rows and actual scale are preserved. ``output_domain="ntt"``
        requests NTT/Montgomery output. For NTT input and output, the
        automorphism and unchanged component-zero contribution remain in NTT
        form while only component one is inverted for key switching.

        ``moddown_rounding`` selects nearest (default) or floor division by
        the auxiliary-prime product during key switching. ``basis_conversion``
        selects both RNS basis conversions of key switching. ``"exact"`` lifts
        each digit to QP with its Garner representative and ``"crt"`` with the
        raw CRT sum; both remove P with the exact remainder. ``"normalized_crt"``
        uses centered CRT sums for the digit lift and for the remainder of the
        removed primes, so the quotient is nearest-rounded up to an integer
        error smaller than half the number of removed primes, and
        ``moddown_rounding`` does not apply."""

        if output_domain not in ("coefficient", "ntt"):
            raise ValueError("output_domain must be 'coefficient' or 'ntt'")
        return self._rotate_with_key(
            value,
            key,
            output_domain=output_domain,
            moddown_rounding=moddown_rounding,
            basis_conversion=basis_conversion,
        )

    def _rotate_with_key(
        self,
        value: Ciphertext,
        key: RotationKey,
        *,
        output_domain: PolynomialDomain = "coefficient",
        moddown_rounding: Literal["nearest", "floor"] = "nearest",
        basis_conversion: Literal["exact", "crt", "normalized_crt"] = "exact",
    ) -> Ciphertext:
        r"""Execute one ``fhelium_ckks.rotate`` automorphism and key switch.

        The bound rotation key supplies its signed displacement and the corresponding
        Galois relation.  ``native-rotate-streaming`` returns a CT2 ciphertext in the
        same Q rows and actual scale, with the selected output representation."""

        key = cast(
            RotationKey,
            self._key_on_device(
                key,
                value.device,
                operation_name="rotate",
            ),
        )
        data = cast(
            torch.Tensor,
            self._execute(
                "fhelium_ckks.rotate",
                value.data,
                key.data,
                *self._key_seeds([key]),
                attributes={
                    **self._key_switch_attributes(value, [key]),
                    "moddown_rounding": moddown_rounding,
                    "basis_conversion": basis_conversion,
                    "rotation_step": key.rotation_step,
                    "input_domain": value.polynomial_domain,
                    "output_domain": output_domain,
                },
                bases=("Q",),
                implementation="native-rotate-streaming",
            ),
        )
        return _ciphertext_result(
            value,
            data,
            polynomial_domain=output_domain,
            residue_representation=output_residues(output_domain),
        )

    def rotate_by_step(
        self,
        value: Ciphertext,
        rotation_step: int,
        *,
        moddown_rounding: Literal["nearest", "floor"] = "nearest",
        basis_conversion: Literal["exact", "crt", "normalized_crt"] = "exact",
    ) -> Ciphertext:
        r"""Cyclically rotate CKKS slots by a signed displacement.

        The step is normalized modulo the slot count.  A zero step clones the input;
        an installed direct key issues one ``fhelium_ckks.rotate`` and a decomposed key path
        issues successive rotations whose displacements sum modulo the slot count.
        Each stage preserves CT2 shape, Q rows, and actual scale.

        ``moddown_rounding`` selects nearest (default) or floor division by
        the auxiliary-prime product during key switching. ``basis_conversion``
        selects both RNS basis conversions of key switching. ``"exact"`` lifts
        each digit to QP with its Garner representative and ``"crt"`` with the
        raw CRT sum; both remove P with the exact remainder. ``"normalized_crt"``
        uses centered CRT sums for the digit lift and for the remainder of the
        removed primes, so the quotient is nearest-rounded up to an integer
        error smaller than half the number of removed primes, and
        ``moddown_rounding`` does not apply."""

        normalized = RotationKey.normalize_step(
            rotation_step,
            ring_dimension=self.ring_dimension,
        )
        if normalized == 0:
            return _ciphertext_result(value, value.data.clone())
        result = value
        for key in self._rotation_key_path(value, normalized):
            result = self._rotate_with_key(
                result,
                key,
                moddown_rounding=moddown_rounding,
                basis_conversion=basis_conversion,
            )
        return result

    def _rotation_key_path(
        self, value: Ciphertext, normalized_step: int
    ) -> tuple[RotationKey, ...]:
        """Keys realizing a rotation of ``value``: a direct key when :attr:`keys` holds or can add one, otherwise the shortest path over the steps it holds."""

        rows, device = value.prime_ids, value.device
        installed = self._keys.rotation_steps()
        if (
            normalized_step in installed
            or self.allow_automatic_key_generation
            or _DECLARING_KEYS.get() is not None
        ):
            return (
                cast(
                    RotationKey,
                    self._evaluation_key(
                        RotationKey, normalized_step, rows, device
                    ),
                ),
            )
        try:
            decomposition = decompose_rotation_step(
                normalized_step, self.num_slots, dict.fromkeys(installed)
            )
        except KeyError:
            raise KeyError(
                f"engine.keys has no rotation key path for step "
                f"{normalized_step}; it holds rotation steps "
                f"{sorted(installed)}. Add the missing step to engine.keys, "
                "for example from engine.create_keys(requirements), or enable "
                "allow_automatic_key_generation."
            ) from None
        return tuple(
            cast(
                RotationKey,
                self._evaluation_key(RotationKey, step, rows, device),
            )
            for step in decomposition
        )

    def rotate_many_by_steps(
        self,
        value: Ciphertext,
        rotation_steps: Sequence[int],
        *,
        use_hoisting: bool = True,
        moddown_rounding: Literal["nearest", "floor"] = "nearest",
        basis_conversion: Literal["exact", "crt", "normalized_crt"] = "exact",
    ) -> list[Ciphertext]:
        r"""Return the requested cyclic slot rotations in caller order.

        Each normalized step denotes the same mathematical result as
        ``rotate_by_step``.  Direct single-key rotations may be grouped into one
        ``fhelium_ckks.rotate_many`` dispatched to ``native-rotate-many-hoisted``; hoisting
        shares digit decomposition and Q-to-QP basis extension but does not regroup
        or alter outputs.  Multi-key paths remain successive ``fhelium_ckks.rotate``
        calls.

        ``moddown_rounding`` selects nearest (default) or floor division by
        the auxiliary-prime product during key switching. ``basis_conversion``
        selects both RNS basis conversions of key switching. ``"exact"`` lifts
        each digit to QP with its Garner representative and ``"crt"`` with the
        raw CRT sum; both remove P with the exact remainder. ``"normalized_crt"``
        uses centered CRT sums for the digit lift and for the remainder of the
        removed primes, so the quotient is nearest-rounded up to an integer
        error smaller than half the number of removed primes, and
        ``moddown_rounding`` does not apply."""

        paths: list[tuple[RotationKey, ...]] = []
        for step in rotation_steps:
            normalized = RotationKey.normalize_step(
                step,
                ring_dimension=self.ring_dimension,
            )
            paths.append(
                ()
                if normalized == 0
                else self._rotation_key_path(value, normalized)
            )
        direct_indices = [
            index for index, path in enumerate(paths) if len(path) == 1
        ]
        direct_keys = [paths[index][0] for index in direct_indices]
        direct = (
            self._hoisted_rotate_many(
                value,
                direct_keys,
                moddown_rounding=moddown_rounding,
                basis_conversion=basis_conversion,
            )
            if use_hoisting
            else [
                self.rotate_with_key(
                    value,
                    key,
                    moddown_rounding=moddown_rounding,
                    basis_conversion=basis_conversion,
                )
                for key in direct_keys
            ]
        )
        results: dict[int, Ciphertext] = dict(
            zip(direct_indices, direct, strict=True)
        )
        for index, path in enumerate(paths):
            if index in results:
                continue
            result = _ciphertext_result(value, value.data.clone())
            for key in path:
                result = self.rotate_with_key(
                    result,
                    key,
                    moddown_rounding=moddown_rounding,
                    basis_conversion=basis_conversion,
                )
            results[index] = result
        return [results[index] for index in range(len(paths))]

    def iter_rotations_with_keys(
        self,
        value: Ciphertext,
        keys: Sequence[RotationKey | None],
        *,
        output_domain: PolynomialDomain = "coefficient",
        moddown_rounding: Literal["nearest", "floor"] = "nearest",
        basis_conversion: Literal["exact", "crt", "normalized_crt"] = "exact",
    ) -> Iterator[Ciphertext]:
        r"""Yield direct rotations while sharing the Q-to-QP digit decomposition.

        None denotes the identity. Each result is CT2 over the input Q rows,
        on the input Q rows at the input actual scale. Output representation follows
        ``output_domain``. The iterator retains prepared digits, not prior
        outputs; callers may consume and release each result before the next.
        """
        from ._rotation import iter_rotations_with_keys

        return iter_rotations_with_keys(
            self,
            value,
            keys,
            output_domain=output_domain,
            moddown_rounding=moddown_rounding,
            basis_conversion=basis_conversion,
        )

    def sum_rotations(
        self,
        terms: Iterable[tuple[Ciphertext, RotationKey | None]],
        *,
        rescale: bool = False,
        moddown_rounding: Literal["nearest", "floor"] = "nearest",
        basis_conversion: Literal["exact", "crt", "normalized_crt"] = "exact",
    ) -> Ciphertext:
        r"""Sum rotated values with one rounded quotient of their QP key products.

        Each pair supplies a CT2 and a direct rotation key; None contributes
        the value without rotation. Inputs share Q rows, scale, shape
        and representation. Terms are consumed sequentially. With key products
        $v$ over QP and ordinary components $a$ over Q, the result in
        coefficient/standard form is $\lfloor(v+Pa+h)/P\rfloor$ over Q, where
        $h=(P-1)/2$ for nearest rounding. Rescaling moves to the next chain basis
        in the same quotient: with $D$ the product of the Q primes that
        leave the basis and $R$ the product of those that enter it, the
        result is $\lfloor(R(v+Pa)+h)/(PD)\rfloor$ over the next chain
        basis with $h=(PD-1)/2$ for nearest rounding, and the actual scale
        becomes $\Delta R/D$. Independent per-rotation quotients round
        differently.
        """
        from ._rotation import sum_rotations

        return sum_rotations(
            self,
            terms,
            rescale=rescale,
            moddown_rounding=moddown_rounding,
            basis_conversion=basis_conversion,
        )

    def rotate_many_with_keys(
        self,
        value: Ciphertext,
        keys: Sequence[RotationKey],
        *,
        use_hoisting: bool = True,
        output_domain: PolynomialDomain = "coefficient",
        moddown_rounding: Literal["nearest", "floor"] = "nearest",
        basis_conversion: Literal["exact", "crt", "normalized_crt"] = "exact",
    ) -> list[Ciphertext]:
        r"""Apply each supplied rotation key and preserve its output order.

        With hoisting, one ``fhelium_ckks.rotate_many`` shares key-switch preparation while
        each result equals the corresponding independent ``fhelium_ckks.rotate``.  Without
        hoisting, keys dispatch separately.  Every output keeps CT2 shape,
        active Q rows and actual scale. ``output_domain="ntt"`` returns
        NTT/Montgomery results, equivalent to transforming each coefficient
        result. The hoisted implementation retains Q evaluations during ModDown;
        independent rotations combine c0 with the coefficient correction before
        its forward NTT.

        ``moddown_rounding`` selects nearest (default) or floor division by
        the auxiliary-prime product during key switching. ``basis_conversion``
        selects both RNS basis conversions of key switching. ``"exact"`` lifts
        each digit to QP with its Garner representative and ``"crt"`` with the
        raw CRT sum; both remove P with the exact remainder. ``"normalized_crt"``
        uses centered CRT sums for the digit lift and for the remainder of the
        removed primes, so the quotient is nearest-rounded up to an integer
        error smaller than half the number of removed primes, and
        ``moddown_rounding`` does not apply."""

        if output_domain not in ("coefficient", "ntt"):
            raise ValueError("output_domain must be 'coefficient' or 'ntt'")
        if use_hoisting:
            return self._hoisted_rotate_many(
                value,
                list(keys),
                output_domain=output_domain,
                moddown_rounding=moddown_rounding,
                basis_conversion=basis_conversion,
            )
        return [
            self.rotate_with_key(
                value,
                key,
                output_domain=output_domain,
                moddown_rounding=moddown_rounding,
                basis_conversion=basis_conversion,
            )
            for key in keys
        ]

    def _hoisted_rotate_many(
        self,
        value: Ciphertext,
        entries: Sequence[RotationKey | None],
        *,
        output_domain: PolynomialDomain = "coefficient",
        moddown_rounding: Literal["nearest", "floor"] = "nearest",
        basis_conversion: Literal["exact", "crt", "normalized_crt"] = "exact",
    ) -> list[Ciphertext]:
        r"""Execute one caller-selected group through ``fhelium_ckks.rotate_many``.

        ``native-rotate-many-hoisted`` shares hybrid decomposition of component one,
        then applies each key's Galois automorphism and key product independently.
        Each output is mathematically the requested slot rotation and retains the
        input's scale and Q rows. The selected output domain determines
        coefficient/standard or NTT/Montgomery representation. The operation
        consumes coefficient/standard Q input, so an NTT/Montgomery input is
        transformed once before the shared decomposition."""

        if value.polynomial_domain == "ntt":
            value = self.ntt_domain_to_coefficient_domain(value)
        identity = (
            self.coefficient_domain_to_ntt_domain(value)
            if output_domain == "ntt" and any(key is None for key in entries)
            else value
        )

        nonzero = [
            cast(
                RotationKey,
                self._key_on_device(
                    key,
                    value.device,
                    operation_name="rotate_many_with_keys",
                ),
            )
            for key in entries
            if key is not None
        ]
        if not nonzero:
            return [
                _ciphertext_result(identity, identity.data.clone())
                for _ in entries
            ]
        executed = self._execute(
            "fhelium_ckks.rotate_many",
            value.data,
            *(key.data for key in nonzero),
            *self._key_seeds(nonzero),
            attributes={
                **self._key_switch_attributes(value, nonzero),
                "moddown_rounding": moddown_rounding,
                "basis_conversion": basis_conversion,
                "output_domain": output_domain,
                "rotation_steps": tuple(key.rotation_step for key in nonzero),
            },
            bases=("Q",),
            result_count=len(nonzero),
            implementation="native-rotate-many-hoisted",
        )
        tensors = executed if isinstance(executed, tuple) else (executed,)
        results = [
            _ciphertext_result(
                value,
                tensor,
                polynomial_domain=output_domain,
                residue_representation="montgomery"
                if output_domain == "ntt"
                else "standard",
            )
            for tensor in tensors
        ]
        rotated = iter(results)
        output = [
            (
                _ciphertext_result(identity, identity.data.clone())
                if key is None
                else next(rotated)
            )
            for key in entries
        ]
        return output

    def rotate_by_step_(
        self,
        value: Ciphertext,
        rotation_step: int,
        *,
        moddown_rounding: Literal["nearest", "floor"] = "nearest",
        basis_conversion: Literal["exact", "crt", "normalized_crt"] = "exact",
    ) -> Ciphertext:
        r"""Replace $value$ with its cyclic slot rotation and return it.

        The method uses ``rotate_by_step`` and therefore dispatches the required
        ``fhelium_ckks.rotate`` sequence while preserving rows and actual scale.

        ``moddown_rounding`` selects nearest (default) or floor division by
        the auxiliary-prime product during key switching. ``basis_conversion``
        selects both RNS basis conversions of key switching. ``"exact"`` lifts
        each digit to QP with its Garner representative and ``"crt"`` with the
        raw CRT sum; both remove P with the exact remainder. ``"normalized_crt"``
        uses centered CRT sums for the digit lift and for the remainder of the
        removed primes, so the quotient is nearest-rounded up to an integer
        error smaller than half the number of removed primes, and
        ``moddown_rounding`` does not apply."""

        return value.replace_(
            self.rotate_by_step(
                value,
                rotation_step,
                moddown_rounding=moddown_rounding,
                basis_conversion=basis_conversion,
            )
        )

    def conjugate(
        self,
        value: Ciphertext,
        key: ConjugationKey | None = None,
        *,
        output_domain: PolynomialDomain = "coefficient",
        moddown_rounding: Literal["nearest", "floor"] = "nearest",
        basis_conversion: Literal["exact", "crt", "normalized_crt"] = "exact",
    ) -> Ciphertext:
        r"""Apply complex conjugation to every CKKS slot.

        The input is a two-component coefficient/standard Q ciphertext.  The method
        dispatches ``fhelium_ckks.conjugate`` to a whole-operation implementation. It
        applies $g=2N-1$, which substitutes $X\mapsto X^{-1}$, then uses the
        streaming hybrid-RNS key-switch path to return from $\sigma_g(s)$ to
        $s$. ``output_domain`` selects coefficient/standard or
        NTT/Montgomery output. CT2 shape, Q rows, and actual scale remain
        unchanged.

        ``moddown_rounding`` selects nearest (default) or floor division by
        the auxiliary-prime product during key switching. ``basis_conversion``
        selects both RNS basis conversions of key switching. ``"exact"`` lifts
        each digit to QP with its Garner representative and ``"crt"`` with the
        raw CRT sum; both remove P with the exact remainder. ``"normalized_crt"``
        uses centered CRT sums for the digit lift and for the remainder of the
        removed primes, so the quotient is nearest-rounded up to an integer
        error smaller than half the number of removed primes, and
        ``moddown_rounding`` does not apply."""

        if output_domain not in ("coefficient", "ntt"):
            raise ValueError("output_domain must be 'coefficient' or 'ntt'")
        selected = (
            self._evaluation_key(
                ConjugationKey, None, value.prime_ids, value.device
            )
            if key is None
            else key
        )
        selected = cast(
            ConjugationKey,
            self._key_on_device(
                selected, value.device, operation_name="conjugate"
            ),
        )
        data = cast(
            torch.Tensor,
            self._execute(
                "fhelium_ckks.conjugate",
                value.data,
                selected.data,
                *self._key_seeds([selected]),
                bases=("Q",),
                attributes={
                    **self._key_switch_attributes(value, [selected]),
                    "moddown_rounding": moddown_rounding,
                    "basis_conversion": basis_conversion,
                    "output_domain": output_domain,
                },
                implementation="native-key-switch-streaming",
            ),
        )
        return _ciphertext_result(
            value,
            data,
            polynomial_domain=output_domain,
            residue_representation=output_residues(output_domain),
        )

    def real(
        self, value: Ciphertext, key: ConjugationKey | None = None
    ) -> Ciphertext:
        r"""Return the real part of every slot, $\Re z=(z+\bar z)/2$.

        :meth:`conjugate` with ``key`` gives $\bar z$, and :meth:`add` forms
        $z+\bar z$ at actual scale $\Delta$; the factor $1/2$ is applied by
        recording the actual scale $2\Delta$ (:meth:`reinterpret_at_scale`),
        so no modulus is consumed. The input is a coefficient-domain standard
        ciphertext; its Q rows are preserved.
        """
        doubled = self.add(value, self.conjugate(value, key))
        return self.reinterpret_at_scale_(doubled, 2 * value.scale)

    def real_imag(
        self, value: Ciphertext, key: ConjugationKey | None = None
    ) -> tuple[Ciphertext, Ciphertext]:
        r"""Return $(\Re z,\Im z)$ of every slot from one conjugation.

        Both parts share one :meth:`conjugate` key switch:
        $\Re z=(z+\bar z)/2$ and $\Im z=X^{3N/2}(z-\bar z)/2$, since the
        monomial $X^{N/2}$ multiplies every slot by $i$
        (:meth:`multiply_by_monomial`). As in :meth:`real`, the factor $1/2$
        is the recorded actual scale $2\Delta$ of both results, so no modulus
        is consumed. The input is a coefficient-domain standard ciphertext;
        its Q rows are preserved.
        """
        conjugated = self.conjugate(value, key)
        real = self.add(value, conjugated)
        imaginary = self.multiply_by_monomial(
            self.subtract(value, conjugated), 3 * self.num_slots
        )
        scale = 2 * value.scale
        return (
            self.reinterpret_at_scale_(real, scale),
            self.reinterpret_at_scale_(imaginary, scale),
        )

    def __str__(self) -> str:
        """Return the CKKS configuration and initialized resource state."""

        return (
            "Engine("
            f"parameters={self.parameters}, "
            f"ntt_backend={self._ntt_backend!r}, "
            "allow_automatic_key_replication="
            f"{self.allow_automatic_key_replication}, "
            f"expand_keys={self._expand_keys}, "
            f"initialized_devices={tuple(map(str, self._dispatchers))})"
        )

    __repr__ = __str__


CaptureHandler = Callable[[str, tuple[object, ...], dict[str, object]], object]


ProcessCaptureHandler = Callable[[Engine, str, tuple, dict], object]
_process_capture_hook: ProcessCaptureHandler | None = None


@contextmanager
def observing_operations(
    handler: ProcessCaptureHandler,
) -> Generator[None, None, None]:
    """Observe operations of all Engines after their thread and instance hooks."""
    global _process_capture_hook
    previous = _process_capture_hook
    _process_capture_hook = handler
    try:
        yield
    finally:
        _process_capture_hook = previous


class _CaptureHooks(local):
    handler: CaptureHandler | None = None


# Value operations that a capture hook receives. In-place forms such as
# ``add_`` reach the hook through the operation they delegate to.
CAPTURED_OPERATIONS = (
    "add",
    "add_plaintext",
    "add_scalar",
    "coefficient_domain_to_ntt_domain",
    "conjugate",
    "decode",
    "decrypt",
    "decrypt_message",
    "encapsulated_modulus_raise",
    "encode",
    "encrypt",
    "encrypt_message",
    "integer_coefficients_to_rns",
    "iter_rotations_with_keys",
    "mod_switch",
    "modulus_raise",
    "montgomery_residues_to_standard_residues",
    "multiply",
    "multiply_by_monomial",
    "multiply_constant",
    "multiply_integer_scalar",
    "multiply_plaintext",
    "negate",
    "ntt_domain_to_coefficient_domain",
    "prepare_compressed_plaintext",
    "prepare_plaintext_for_addition",
    "prepare_plaintext_for_multiplication",
    "reinterpret_at_scale",
    "relinearize",
    "rescale",
    "rotate_by_step",
    "rotate_many_by_steps",
    "rotate_many_with_keys",
    "rotate_with_key",
    "standard_residues_to_montgomery_residues",
    "subtract",
    "sum_ciphertext_batch",
    "sum_ciphertexts",
    "sum_integer_scalar_products",
    "sum_plaintext_product_groups",
    "sum_plaintext_products",
    "sum_rotated_plaintext_product_groups",
    "sum_rotations",
    "switch_key",
    "validate_ciphertext",
    "zero_plaintext_like",
)


def _hooked(name: str, operation):
    @wraps(operation)
    def hooked(self: Engine, *args, **kwargs):
        # Read from the instance dictionary: Engine methods also run with
        # Engine-like receivers that do not own hooks.
        hooks = self.__dict__.get("_capture_hooks")
        handler = None if hooks is None else hooks.handler
        if handler is None:
            handler = self.__dict__.get("_shared_capture_hook")
        if handler is not None:
            result = handler(name, args, kwargs)
            if result is not NotImplemented:
                return result
        elif hooks is not None and _process_capture_hook is not None:
            result = _process_capture_hook(self, name, args, kwargs)
            if result is not NotImplemented:
                return result
        return operation(self, *args, **kwargs)

    return hooked


for _name in CAPTURED_OPERATIONS:
    setattr(Engine, _name, _hooked(_name, Engine.__dict__[_name]))
del _name


__all__ = ["CAPTURED_OPERATIONS", "CaptureHandler", "Engine"]
