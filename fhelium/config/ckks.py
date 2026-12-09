"""Define the CKKS ring, prime pool, modulus chain and parameter presets."""

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from functools import cached_property
from typing import Any

import torch

from fhelium._version import __version__
from fhelium.config.security import (
    SecurityAssessment,
    _lookup_maximum_modulus_bits,
    assess_parameter_security,
)
from fhelium.errors import (
    ChainEndError,
    SecurityBudgetExceededError,
    SecurityParametersUnsupportedError,
)
from fhelium.native.wrapper import ckks_ops

Basis = tuple[int, ...]
"""Increasing prime ids of the prime pool; row ``j`` of a value on the basis is modulo ``primes[basis[j]]``."""


class Preset(Enum):
    """Built-in CKKS parameter presets.

    Each member name records the complex slot capacity, the default scale bits of level 0, and the maximum level of the chain. Every preset uses NTT primes below $2^{30}$, so the Engine selects int32 residues for it; the chain bases follow the rescale-ratio construction described by :class:`ModulusChain`. A ``-bootN`` suffix marks a chain whose highest 16 levels form the segment consumed by the ``"3/38"`` bootstrap profile of :func:`fhelium.bootstrap.plan`, leaving ``N`` application rescales after a refresh. Its chain primes outside the application segment have about 25, 28 and 30 bits, and the pool lists after the chain primes every remaining prime below $2^{30}$ that fits the security budget; key layouts take their auxiliary primes from the pool primes outside the source basis. All presets select the 128-bit classical security category, Gaussian error standard deviation 3.19, and uniform-ternary secret sampling. :meth:`CkksParameters.parse` accepts keyword overrides when an application needs a derived configuration.
    """

    slots8192_scale30_levels9 = "slots8192-scale30-levels9"
    slots8192_scale40_levels7 = "slots8192-scale40-levels7"
    slots8192_scale50_levels5 = "slots8192-scale50-levels5"
    slots16384_scale30_levels22 = "slots16384-scale30-levels22"
    slots16384_scale40_levels16 = "slots16384-scale40-levels16"
    slots16384_scale50_levels11 = "slots16384-scale50-levels11"
    slots32768_scale30_levels46 = "slots32768-scale30-levels46"
    slots32768_scale40_levels34 = "slots32768-scale40-levels34"
    slots32768_scale50_levels27 = "slots32768-scale50-levels27"
    slots65536_scale30_levels100 = "slots65536-scale30-levels100"
    slots65536_scale40_levels75 = "slots65536-scale40-levels75"
    slots65536_scale50_levels55 = "slots65536-scale50-levels55"
    slots32768_scale40_levels20_boot4 = "slots32768-scale40-levels20-boot4"
    slots32768_scale40_levels24_boot8 = "slots32768-scale40-levels24-boot8"
    slots32768_scale40_levels29_boot13 = "slots32768-scale40-levels29-boot13"
    slots32768_scale50_levels24_boot8 = "slots32768-scale50-levels24-boot8"
    slots32768_scale50_levels28_boot12 = "slots32768-scale50-levels28-boot12"


def ntt_primes(
    bits: float,
    ring_dimension: int,
    count: int,
    *,
    direction: str = "down",
    exclude: Sequence[int] = (),
) -> tuple[int, ...]:
    r"""Return ``count`` primes $q\equiv1\pmod{2N}$ near $t=2^{\mathtt{bits}}$, skipping ``exclude``.

    ``"down"`` returns the largest primes below $t$ in decreasing order, ``"up"`` the smallest primes above $t$ in increasing order, and ``"nearest"`` the primes in increasing distance from $t$, testing the candidate below before the one above at each distance. ``"balanced"`` requires integer ``bits`` and alternates between primes above and below $t$, starting opposite the nearer one, so that the running product of $t/q$ stays near one. Primality uses a deterministic 64-bit Miller–Rabin test, so ``bits`` up to 61 is supported.
    """

    return tuple(
        ckks_ops.ntt_primes(
            float(bits), ring_dimension, count, direction, list(exclude)
        )
    )


def _transition(source: Basis, target: Basis) -> tuple[Basis, Basis]:
    target_ids = set(target)
    source_ids = set(source)
    return (
        tuple(i for i in source if i not in target_ids),
        tuple(i for i in target if i not in source_ids),
    )


def balanced_scales(
    primes: Sequence[int],
    bases: Sequence[Basis],
    final_scale: float,
) -> tuple[float, ...]:
    r"""Return the default scale of every basis of a chain.

    With $\rho_i=D_i/R_i$ the rescale ratio from level $i$ to $i-1$, level 0 uses ``final_scale`` and every higher level uses $\Delta_i=\sqrt{\Delta_{i-1}\rho_i}$, so the rescaled product of two values at the default scale of level $i$ has scale $\Delta_{i-1}$.
    """

    scales = [float(final_scale)]
    for index in range(1, len(bases)):
        dropped, restored = _transition(bases[index], bases[index - 1])
        ratio = Fraction(
            math.prod(primes[i] for i in dropped),
            math.prod(primes[i] for i in restored),
        )
        scales.append(math.sqrt(scales[-1] * float(ratio)))
    return tuple(scales)


@dataclass(frozen=True)
class Ring:
    r"""CKKS ring and noise parameters.

    CKKS acts on $R=\mathbb{Z}[X]/(X^N+1)$ with $N=2^{\mathtt{logN}}$; the $N/2$ slots follow the powers of the Galois generator 5 modulo $2N$. Encryption and key generation sample errors from a discrete Gaussian of standard deviation ``sigma`` and secrets from the uniform ternary distribution. ``security_bits`` selects the row of the built-in security table that bounds the product of the prime pool; ``enforce_security_budget=False`` lets an Engine accept a pool above that bound.
    """

    logN: int
    sigma: float = 3.19
    security_bits: int = 128
    enforce_security_budget: bool = True

    def __post_init__(self) -> None:
        if type(self.logN) is not int or self.logN < 1:
            raise ValueError("logN must be a positive integer")
        sigma = float(self.sigma)
        if not math.isfinite(sigma) or sigma <= 0.0:
            raise ValueError("sigma must be positive and finite")
        object.__setattr__(self, "sigma", sigma)
        if type(self.security_bits) is not int or self.security_bits <= 0:
            raise ValueError("security_bits must be a positive integer")

    @property
    def N(self) -> int:
        """Polynomial ring dimension."""

        return 1 << self.logN

    @property
    def num_slots(self) -> int:
        """Number of complex CKKS slots, $N/2$."""

        return self.N // 2


class ModulusChain:
    r"""Bases of a prime pool ordered by remaining level, with a default scale per basis.

    ``bases[i]`` is the basis at level ``i``, an increasing tuple of prime ids. Level 0 is terminal; ``bases[-1]`` is the full-chain basis. A rescale from basis $B_i$ to $B_{i-1}$ drops $D_i=B_i\setminus B_{i-1}$, restores $R_i=B_{i-1}\setminus B_i$, and divides every coefficient and the actual scale by $\rho_i=D_i/R_i$; every transition drops at least one prime, and a prime may leave a basis and return later. The chain is the default rescale route of Eager values and the source of default key layouts; a value may also hold a basis outside the chain. ``scales[i]`` is the scale of values created on ``bases[i]`` without a scale. ``auxiliary[i]``, when given, lists the auxiliary primes of the default key layout of ``bases[i]``; otherwise :meth:`CkksParameters.key_layout` plans them.
    """

    def __init__(
        self,
        bases: Sequence[Sequence[int]],
        scales: Sequence[float],
        auxiliary: Sequence[Sequence[int]] | None = None,
    ) -> None:
        checked = []
        for basis in bases:
            basis = tuple(basis)
            if (
                not basis
                or any(type(i) is not int for i in basis)
                or basis[0] < 0
                or any(a >= b for a, b in zip(basis, basis[1:]))
            ):
                raise ValueError(
                    "chain bases must be nonempty increasing prime ids"
                )
            checked.append(basis)
        if not checked:
            raise ValueError("a modulus chain needs at least one basis")
        for source, target in zip(checked[1:], checked):
            if not _transition(source, target)[0]:
                raise ValueError("every rescale must drop at least one prime")
        if len(scales) != len(checked):
            raise ValueError("scales must contain one scale per basis")
        scale_values = tuple(float(scale) for scale in scales)
        if any(not math.isfinite(s) or s <= 0.0 for s in scale_values):
            raise ValueError("scales must be positive and finite")
        if auxiliary is not None and len(auxiliary) != len(checked):
            raise ValueError("auxiliary must list primes for every basis")
        self.bases: tuple[Basis, ...] = tuple(checked)
        self.scales = scale_values
        self.auxiliary = (
            None
            if auxiliary is None
            else tuple(tuple(primes) for primes in auxiliary)
        )
        self._levels = {basis: i for i, basis in enumerate(self.bases)}

    @classmethod
    def suffixes(
        cls, group_sizes: Sequence[int], scale: float
    ) -> "ModulusChain":
        """Chain over prime ids ``0..sum(group_sizes)-1`` whose level ``i`` retains the final ``i + 1`` groups; every basis uses ``scale``."""

        total = sum(group_sizes)
        starts = [0]
        for size in group_sizes[:-1]:
            starts.append(starts[-1] + size)
        return cls(
            tuple(tuple(range(start, total)) for start in reversed(starts)),
            (float(scale),) * len(group_sizes),
        )

    def __len__(self) -> int:
        return len(self.bases)

    def __getitem__(self, level: int) -> Basis:
        return self.bases[level]

    def __iter__(self) -> Iterator[Basis]:
        return iter(self.bases)

    def __contains__(self, basis: object) -> bool:
        return basis in self._levels

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, ModulusChain)
            and self.bases == other.bases
            and self.scales == other.scales
            and self.auxiliary == other.auxiliary
        )

    def __hash__(self) -> int:
        return hash((self.bases, self.scales, self.auxiliary))

    def level(self, basis: Sequence[int]) -> int:
        """Remaining level of ``basis`` on the chain; :class:`ValueError` when it is not a chain basis."""

        level = self._levels.get(tuple(basis))
        if level is None:
            raise ValueError(f"basis {tuple(basis)} is not on the chain")
        return level

    def scale(self, basis: Sequence[int]) -> float:
        """Default scale of a chain basis."""

        return self.scales[self.level(basis)]

    def next(self, basis: Sequence[int]) -> Basis:
        """The chain basis after ``basis``; :class:`ChainEndError` at the chain end or off the chain."""

        level = self._levels.get(tuple(basis))
        if level is None or level == 0:
            raise ChainEndError(prime_ids=tuple(basis))
        return self.bases[level - 1]

    @cached_property
    def prime_ids(self) -> Basis:
        """Increasing ids of every prime of a chain basis."""

        return tuple(sorted(set().union(*self.bases)))

    @cached_property
    def is_suffix_chain(self) -> bool:
        """Whether every basis is a suffix of the chain primes, so no rescale restores primes."""

        ids = self.prime_ids
        return all(
            basis == ids[len(ids) - len(basis) :] for basis in self.bases
        )

    def dumps(self) -> dict[str, object]:
        record: dict[str, object] = {
            "bases": [list(basis) for basis in self.bases],
            "scales": list(self.scales),
        }
        if self.auxiliary is not None:
            record["auxiliary"] = [list(primes) for primes in self.auxiliary]
        return record

    def __repr__(self) -> str:
        auxiliary = (
            "" if self.auxiliary is None else f", auxiliary={self.auxiliary!r}"
        )
        return f"ModulusChain(bases={self.bases!r}, scales={self.scales!r}{auxiliary})"


@dataclass(frozen=True)
class KeyLayout:
    r"""Rows of a hybrid key-switching key for the source basis $B$.

    ``source_ids`` lists $B$, ``auxiliary_ids`` the auxiliary primes of $P$, and ``digit_prime_ids`` consecutive runs of $B$ whose products are below $P$.
    """

    source_ids: Basis
    auxiliary_ids: Basis
    digit_prime_ids: tuple[Basis, ...]


def _preset_parameters(preset: Preset) -> dict[str, object]:
    """Resolve a preset to its ring, prime pool and chain with libfhelium."""

    log_n, primes, basis_rows, basis_sizes, scales = ckks_ops.preset_parameters(
        preset.value
    )
    bases = []
    start = 0
    for size in basis_sizes:
        bases.append(tuple(basis_rows[start : start + size]))
        start += size
    return {
        "ring": Ring(logN=log_n),
        "primes": tuple(primes),
        "chain": ModulusChain(bases, scales),
    }


class CkksParameters:
    r"""Immutable CKKS parameters: a :class:`Ring`, an ordered prime pool and a :class:`ModulusChain` on it.

    Prime id ``i`` names ``primes[i]``; every prime is an NTT prime of the ring, and a value or key holds rows of any subset of the pool. Tensor row ``j`` of a value with ``prime_ids`` $B$ is modulo ``primes[B[j]]``. The security budget applies to the product of the whole pool, which bounds the modulus of every key. A key generated without an explicit layout uses :meth:`key_layout`; a key for source basis $B$ may instead use any pool primes outside $B$. The Engine selects the residue dtype and Montgomery radix from the prime values, and each device-local RNS context materializes the corresponding arithmetic tables.
    """

    def __init__(
        self, *, ring: Ring, primes: Sequence[int], chain: ModulusChain
    ) -> None:
        pool = tuple(primes)
        if not pool or any(type(q) is not int for q in pool):
            raise TypeError("primes must be a nonempty sequence of integers")
        if chain.prime_ids[-1] >= len(pool) or (
            chain.auxiliary is not None
            and any(i >= len(pool) for ids in chain.auxiliary for i in ids)
        ):
            raise ValueError("the chain names a prime id outside the pool")
        ckks_ops.validate_moduli(ring.logN, list(pool))
        self.ring = ring
        self.primes = pool
        self.chain = chain
        self._initialized = True

    @classmethod
    def suffix_chain(
        cls,
        *,
        ring: Ring,
        groups: Sequence[Sequence[int]],
        auxiliary: Sequence[int],
        scale: float,
    ) -> "CkksParameters":
        r"""Build a chain whose level $i$ holds the primes of the final $i+1$ groups.

        The pool lists the groups in order, followed by ``auxiliary``. Each rescale drops one group and restores no prime, so it divides by the group product; every basis uses ``scale`` as its default scale.
        """

        groups = tuple(tuple(group) for group in groups)
        return cls(
            ring=ring,
            primes=(*(q for group in groups for q in group), *auxiliary),
            chain=ModulusChain.suffixes(tuple(map(len, groups)), scale),
        )

    def __setattr__(self, name: str, value: object) -> None:
        if self.__dict__.get("_initialized", False):
            raise AttributeError(
                "CkksParameters is immutable; construct a new parameter set"
            )
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        if self.__dict__.get("_initialized", False):
            raise AttributeError(
                "CkksParameters is immutable; construct a new parameter set"
            )
        object.__delattr__(self, name)

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, CkksParameters)
            and self.ring == other.ring
            and self.primes == other.primes
            and self.chain == other.chain
        )

    def __hash__(self) -> int:
        return hash((self.ring, self.primes, self.chain))

    @classmethod
    def parse(
        cls,
        src: Mapping[str, Any] | Preset,
        **overrides: Any,
    ) -> "CkksParameters":
        """Resolve a preset or deserialize a CKKS parameter set.

        ``overrides`` replace the ``ring``, ``primes`` or ``chain`` of the source; a mapping as the ``ring`` override replaces only the named ring fields.
        """

        parameters: dict[str, Any]
        if isinstance(src, Preset):
            parameters = _preset_parameters(src)
        else:
            record = dict(src)
            version = record.pop("fhelium_version", None)
            if version is not None and version != __version__:
                raise ValueError(
                    "Serialized CKKS configuration requires FHElium "
                    f"{version}; installed version is {__version__}"
                )
            chain = record["chain"]
            parameters = {
                "ring": Ring(**record["ring"]),
                "primes": tuple(record["primes"]),
                "chain": ModulusChain(
                    chain["bases"], chain["scales"], chain.get("auxiliary")
                ),
            }
        unexpected = overrides.keys() - {"ring", "primes", "chain"}
        if unexpected:
            raise TypeError(f"unexpected keyword argument {min(unexpected)!r}")
        ring = overrides.pop("ring", None)
        if isinstance(ring, Mapping):
            ring = Ring(**{**vars(parameters["ring"]), **ring})
        if ring is not None:
            parameters["ring"] = ring
        parameters.update(overrides)
        return cls(**parameters)

    def dumps(self) -> dict[str, object]:
        """Serialize the parameter values and package version into a dictionary."""

        return {
            "fhelium_version": __version__,
            "ring": dict(vars(self.ring)),
            "primes": list(self.primes),
            "chain": self.chain.dumps(),
        }

    def parameter_digest(self, rns_dtype: torch.dtype | None = None) -> str:
        r"""Return a digest of the parameters needed to interpret stored residues.

        The digest is ``"sha256:"`` followed by the SHA-256 of a JSON record of the ring degree $N$, every pool prime $q_i$ in prime-id order, the primitive $2N$-th root of unity $\psi_i$ that the NTT evaluates at for each prime, and the residue dtype and Montgomery radix $R=2^r$ that an Engine with ``rns_dtype`` selects (the default selection for ``None``). Two configurations with the same digest give every prime id, polynomial domain, residue representation and rotation step the same meaning; the chain, default scales and the secret distribution do not enter the digest. :func:`fhelium.serialization.dumps` records it and :func:`fhelium.serialization.loads` compares it.
        """

        import hashlib
        import json

        from fhelium.backend.rns.format import RnsExecutionFormat
        from fhelium.native.wrapper import ntt_ops

        residue = RnsExecutionFormat.select(self.primes, rns_dtype)
        record = {
            "ring_degree": self.ring.N,
            "moduli": list(self.primes),
            "ntt_roots": [
                ntt_ops.negacyclic_root(modulus, self.ring.logN)
                for modulus in self.primes
            ],
            "residue_dtype": str(residue.dtype).removeprefix("torch."),
            "montgomery_radix_bits": residue.radix_bits,
        }
        text = json.dumps(record, sort_keys=True, separators=(",", ":"))
        return "sha256:" + hashlib.sha256(text.encode()).hexdigest()

    @cached_property
    def spare_prime_ids(self) -> Basis:
        """Ids of the pool primes outside every chain basis, in pool order."""

        used = set(self.chain.prime_ids)
        return tuple(i for i in range(len(self.primes)) if i not in used)

    def moduli_of(self, basis: Sequence[int]) -> tuple[int, ...]:
        """The primes of ``basis`` in its order."""

        return tuple(self.primes[i] for i in basis)

    def key_layout(self, basis: Sequence[int]) -> KeyLayout:
        r"""Return the default key layout for consumers with source basis $B$.

        For a chain basis with listed ``auxiliary`` primes, those primes form $P$. Otherwise $P$ holds the largest pool primes outside $B\cup B'$, where $B'$ is the next chain basis ($\varnothing$ at the chain end and off the chain); excluding $B'$ keeps $P$ invertible modulo the primes a fused rescale restores. With $q=|B|$, auxiliary prime count $p$ and digit count $k$, one key switch lifts and multiplies $k(q+p)$ rows and divides $q+p$ rows by $P$; the planned layout minimizes the row work $(k+1)(q+p)$, then the key rows $k(q+p)$, then $p$. The digits are the greedy number of consecutive runs of $B$ below $P$, split to minimize the largest digit product. The security budget bounds the pool product and therefore $Q_BP$.
        """

        basis = tuple(basis)
        cache = self.__dict__.setdefault("_key_layouts", {})
        if basis in cache:
            return cache[basis]
        level = self.chain.level(basis) if basis in self.chain else None
        moduli = list(self.primes)
        if level is not None and self.chain.auxiliary is not None:
            auxiliary = self.chain.auxiliary[level]
            sizes = ckks_ops.plan_key_digits(
                moduli, list(basis), list(auxiliary)
            )
        else:
            following = (
                self.chain.bases[level - 1]
                if level is not None and level > 0
                else ()
            )
            auxiliary, sizes = ckks_ops.plan_key_layout(
                moduli, list(basis), list(following)
            )
        digits, start = [], 0
        for size in sizes:
            digits.append(basis[start : start + size])
            start += size
        layout = KeyLayout(basis, tuple(auxiliary), tuple(digits))
        cache[basis] = layout
        return layout

    def basis_transition(
        self, source: Sequence[int], target: Sequence[int]
    ) -> tuple[Basis, Basis]:
        """Return the dropped and restored prime ids from ``source`` to ``target``."""

        return _transition(tuple(source), tuple(target))

    def transition_ratio(
        self, source: Sequence[int], target: Sequence[int]
    ) -> Fraction:
        r"""Return $D/R$ for the transition from ``source`` to ``target``."""

        dropped, restored = _transition(tuple(source), tuple(target))
        return Fraction(
            math.prod(self.primes[i] for i in dropped),
            math.prod(self.primes[i] for i in restored),
        )

    def rescale_divisor(
        self, source: Sequence[int], target: Sequence[int] | None = None
    ) -> Fraction:
        r"""Return the rescale ratio $D/R$ from ``source`` to ``target``, by default the next chain basis."""

        if target is None:
            target = self.chain.next(source)
        return self.transition_ratio(source, target)

    @cached_property
    def inverse_ntt_scale(self) -> tuple[int, ...]:
        r"""Return $N^{-1}\bmod q$ for every pool prime."""

        return tuple(pow(self.ring.N, -1, modulus) for modulus in self.primes)

    @cached_property
    def total_modulus_bits(self) -> int:
        """Bit width of the product of the prime pool."""

        return ckks_ops.modulus_bits(list(self.primes))

    @cached_property
    def maximum_modulus_bits(self) -> int:
        """Built-in prime-pool budget for the selected security category."""

        maximum = _lookup_maximum_modulus_bits(
            ring_dimension=self.ring.N,
            target_bits=self.ring.security_bits,
            secret_distribution="ternary",
            error_stddev=self.ring.sigma,
        )
        if maximum is None:
            raise SecurityParametersUnsupportedError(
                ring_dimension=self.ring.N,
                target_bits=self.ring.security_bits,
                secret_distribution="ternary",
                error_stddev=self.ring.sigma,
                reason=(
                    "No built-in budget matches this configuration; see the "
                    "security guide for external assessment requirements."
                ),
            )
        return maximum

    @cached_property
    def security_assessment(self) -> SecurityAssessment:
        """Return the built-in assessment of the prime-pool product."""

        return assess_parameter_security(self)

    def validate_security_budget(self) -> SecurityAssessment:
        """Require the prime-pool product to meet the configured budget."""

        assessment = self.security_assessment
        if assessment.status == "unsupported":
            raise SecurityParametersUnsupportedError(
                ring_dimension=self.ring.N,
                target_bits=self.ring.security_bits,
                secret_distribution="ternary",
                error_stddev=self.ring.sigma,
                reason=assessment.reason
                or "No built-in budget matches this configuration.",
            )
        if assessment.status == "exceeds":
            maximum = assessment.maximum_modulus_bits
            if maximum is None:
                raise RuntimeError(
                    "A below-budget assessment must report its table budget"
                )
            raise SecurityBudgetExceededError(
                ring_dimension=self.ring.N,
                maximum_modulus_bits=maximum,
                requested_modulus_bits=assessment.modulus_bits,
            )
        return assessment

    def __repr__(self) -> str:
        return (
            f"CkksParameters(ring={self.ring!r}, primes={self.primes!r}, "
            f"chain={self.chain!r})"
        )

    def __str__(self) -> str:
        assessment = self.security_assessment
        maximum: int | str = (
            assessment.maximum_modulus_bits
            if assessment.maximum_modulus_bits is not None
            else "unsupported"
        )
        scales = self.chain.scales
        return (
            f"CkksParameters(logN={self.ring.logN}, N={self.ring.N}, "
            f"num_slots={self.ring.num_slots}, levels={len(self.chain) - 1}, "
            f"primes={len(self.primes)}, "
            f"chain_primes={len(self.chain.prime_ids)}, "
            f"scale_bits=({math.log2(scales[0]):.2f}, "
            f"{math.log2(scales[-1]):.2f}), "
            f"total_modulus_bits={self.total_modulus_bits}, "
            f"maximum_modulus_bits={maximum}, sigma={self.ring.sigma}, "
            f"security_bits={self.ring.security_bits}, "
            f"enforce_security_budget={self.ring.enforce_security_budget})"
        )


def _group_widths(item: float | Sequence[float], max_prime_bits: float):
    if isinstance(item, (int, float)):
        count = math.ceil(item / max_prime_bits)
        return (item / count,) * count
    return tuple(item)


def assemble_chain(
    *,
    ring: Ring,
    rescales: Sequence[float | Sequence[float]],
    terminal: float | Sequence[float],
    auxiliary: tuple[int, float],
    bootstrap: Sequence[Sequence[float]] = (),
    scale: float,
    max_prime_bits: float = 61,
    prime_logN: int | None = None,
) -> CkksParameters:
    r"""Assemble a suffix chain from the bit widths of its rescales.

    The chain drops, in order, the ``bootstrap`` groups and then the ``rescales`` groups, and ends with the ``terminal`` basis, which bounds the headroom left after the last rescale. Each group is either a ratio in bits, split into the fewest primes of at most ``max_prime_bits`` bits of equal width, or a sequence of prime widths. Primes of one integer width are drawn in chain order from :func:`ntt_primes` with ``direction="balanced"``, and primes of a fractional width with ``direction="nearest"``; ``auxiliary=(count, bits)`` appends ``count`` primes from ``direction="down"`` outside the chain. Primes are searched for ring dimension $2^{\mathtt{prime\_logN}}$ (default ``ring.logN``); primes for a larger ring also satisfy $q\equiv1\pmod{2N}$ of every smaller ring. Every basis uses ``scale`` as its default scale.
    """

    groups = [
        _group_widths(item, max_prime_bits)
        for item in (*bootstrap, *rescales, terminal)
    ]
    ring_dimension = 1 << (ring.logN if prime_logN is None else prime_logN)
    widths = [width for group in groups for width in group]
    supply: dict[float, list[int]] = {}
    used: list[int] = []
    for width in dict.fromkeys(widths):
        integral = float(width).is_integer()
        found = ntt_primes(
            width,
            ring_dimension,
            widths.count(width),
            direction="balanced" if integral else "nearest",
            exclude=used,
        )
        supply[width] = list(found)
        used.extend(found)
    chain_primes = [supply[width].pop(0) for width in widths]
    count, bits = auxiliary
    extra = ntt_primes(
        bits, ring_dimension, count, direction="down", exclude=chain_primes
    )
    start = 0
    grouped = []
    for group in groups:
        grouped.append(chain_primes[start : start + len(group)])
        start += len(group)
    return CkksParameters.suffix_chain(
        ring=ring, groups=grouped, auxiliary=extra, scale=scale
    )


__all__ = [
    "Basis",
    "CkksParameters",
    "KeyLayout",
    "ModulusChain",
    "Preset",
    "Ring",
    "assemble_chain",
    "balanced_scales",
    "ntt_primes",
]
