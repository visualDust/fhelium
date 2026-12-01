"""Aggregation of key shares and combination of output-protocol shares."""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
import math

import torch

from fhelium.eager import Engine
from fhelium.values import (
    Ciphertext,
    ConjugationKey,
    KeySwitchKey,
    Plaintext,
    PublicKey,
    RelinearizationKey,
    RotationKey,
    SeedSpec,
)

from . import _ring as ring
from ._messages import (
    DecryptionShare,
    Descriptor,
    GaloisKeyShare,
    PublicKeyShare,
    PublicKeySwitchShare,
    RefreshShare,
    RelinearizationRound1,
    RelinearizationShare,
    check_shares,
    common_active,
)


def _seeded_key(
    engine: Engine,
    declared: KeySwitchKey,
    k0: torch.Tensor,
    seed: torch.Tensor,
) -> KeySwitchKey:
    """Build a key of ``declared``'s role and layout from $\\sum_i k_{d,0}$ and the CRS seed."""

    digits = k0.size(0)
    rows = torch.cat(
        (
            seed.expand(digits, 5),
            torch.arange(
                digits, dtype=torch.int64, device=seed.device
            ).unsqueeze(1),
        ),
        dim=1,
    )
    fields = {
        "data": k0.unsqueeze(1),
        "prime_ids": declared.prime_ids,
        "digit_prime_ids": declared.digit_prime_ids,
        "seed": rows,
        "seed_spec": SeedSpec(
            moduli=tuple(engine.config.moduli[i] for i in declared.prime_ids)
        ),
    }
    if isinstance(declared, RotationKey):
        key = RotationKey(**fields, rotation_step=declared.rotation_step)
    else:
        key = type(declared)(**fields)
    return key.expand() if engine.expand_keys else key


def aggregate_public_key(
    engine: Engine, descriptor: Descriptor, shares: Sequence[PublicKeyShare]
) -> PublicKey:
    r"""Return the joint public key $(\sum_i p_{0,i},\,a)$, which satisfies $k_0+k_1s=\sum_i e_i$."""

    check_shares(descriptor, shares, PublicKeyShare, descriptor.parties)
    device = shares[0].k0.device
    prime_ids = engine.config.q_prime_ids(0)
    k0 = ring.sum_lazy(engine, [share.k0 for share in shares], prime_ids)
    seed = descriptor.seed("public_key", device=device)
    a = engine.expand_seed(seed, prime_ids=prime_ids, device=device)[0]
    return PublicKey(data=torch.stack((k0, a)), prime_ids=prime_ids)


def aggregate_rkg_round1(
    engine: Engine,
    descriptor: Descriptor,
    shares: Sequence[RelinearizationShare],
) -> RelinearizationRound1:
    r"""Sum the first-round shares into $(h_0,h_1)$ for the second round."""

    check_shares(descriptor, shares, RelinearizationShare, descriptor.parties)
    if any(share.round != 1 for share in shares):
        raise ValueError("expected round-one relinearization shares")
    prime_ids = _relinearization_layout(engine, descriptor).prime_ids
    return RelinearizationRound1(
        descriptor=descriptor.digest,
        h0=ring.sum_lazy(engine, [share.h0 for share in shares], prime_ids),
        h1=ring.sum_lazy(engine, [share.h1 for share in shares], prime_ids),
    )


def _relinearization_layout(
    engine: Engine, descriptor: Descriptor
) -> KeySwitchKey:
    return engine.declare_key(RelinearizationKey, **descriptor.key_layout)


def aggregate_relinearization_key(
    engine: Engine,
    descriptor: Descriptor,
    round1: RelinearizationRound1,
    shares: Sequence[RelinearizationShare],
) -> RelinearizationKey:
    r"""Return the relinearization key $(\sum_i h'_{0,i}+\sum_i h'_{1,i},\,h_1)$.

    Each digit satisfies $k_0+k_1s=P s^2+s e_0+u e_1+e_2+e_3$ on its rows for $u=\sum_i u_i$ and the summed round errors.
    """

    check_shares(descriptor, shares, RelinearizationShare, descriptor.parties)
    if any(share.round != 2 for share in shares):
        raise ValueError("expected round-two relinearization shares")
    declared = _relinearization_layout(engine, descriptor)
    k0 = ring.sum_lazy(
        engine,
        [share.h0 for share in shares] + [share.h1 for share in shares],
        declared.prime_ids,
    )
    return RelinearizationKey(
        data=torch.stack((k0, round1.h1), dim=1),
        prime_ids=declared.prime_ids,
        digit_prime_ids=declared.digit_prime_ids,
    )


def aggregate_rotation_key(
    engine: Engine, descriptor: Descriptor, shares: Sequence[GaloisKeyShare]
) -> RotationKey:
    r"""Return the rotation key $(\sum_i h_i,\,a)$, satisfying $k_0+k_1s=P\sigma_g(s)+\sum_ie_i$ per digit."""

    check_shares(descriptor, shares, GaloisKeyShare, descriptor.parties)
    steps = {share.rotation_step for share in shares}
    if len(steps) != 1 or None in steps:
        raise ValueError("rotation-key shares must share one rotation step")
    step = steps.pop()
    declared = engine.declare_key(
        RotationKey, rotation_step=step, **descriptor.key_layout
    )
    k0 = ring.sum_lazy(
        engine, [share.k0 for share in shares], declared.prime_ids
    )
    seed = descriptor.seed(f"rotation:{step}", device=k0.device)
    return _seeded_key(engine, declared, k0, seed)  # type: ignore[return-value]


def aggregate_conjugation_key(
    engine: Engine, descriptor: Descriptor, shares: Sequence[GaloisKeyShare]
) -> ConjugationKey:
    r"""Return the conjugation key $(\sum_i h_i,\,a)$ for $X\mapsto X^{-1}$."""

    check_shares(descriptor, shares, GaloisKeyShare, descriptor.parties)
    if any(share.rotation_step is not None for share in shares):
        raise ValueError("expected conjugation-key shares")
    declared = engine.declare_key(ConjugationKey, **descriptor.key_layout)
    k0 = ring.sum_lazy(
        engine, [share.k0 for share in shares], declared.prime_ids
    )
    seed = descriptor.seed("conjugation", device=k0.device)
    return _seeded_key(engine, declared, k0, seed)  # type: ignore[return-value]


def _output_shares(
    descriptor: Descriptor, shares, expected_type, ciphertext: Ciphertext
):
    active = common_active(shares)
    check_shares(descriptor, shares, expected_type, active)
    if any(share.depth != ciphertext.depth for share in shares):
        raise ValueError("shares were produced at another ciphertext depth")
    return active


def combine_decryption(
    engine: Engine,
    descriptor: Descriptor,
    ciphertext: Ciphertext,
    shares: Sequence[DecryptionShare],
) -> Plaintext:
    r"""Return the decrypted plaintext of $c_0+\sum_{i\in T}h_i=\Delta m+e+\sum_i e^{\mathrm{flood}}_i$.

    The result is the approximate-coefficient plaintext that :meth:`fhelium.eager.Engine.decrypt` returns; :meth:`~fhelium.eager.Engine.decode` maps it to slots.
    """

    _output_shares(descriptor, shares, DecryptionShare, ciphertext)
    source = ring.coefficient_ciphertext(engine, ciphertext)
    phase = ring.sum_standard(
        engine, [source.c0, *(share.data for share in shares)], source.prime_ids
    )
    return Plaintext(
        message=None,
        depth=source.depth,
        scale=source.scale,
        data=engine.reconstruct_q_coefficients(phase, source),
        representation="approximate_coefficients",
        polynomial_domain="coefficient",
    )


def combine_public_key_switch(
    engine: Engine,
    descriptor: Descriptor,
    ciphertext: Ciphertext,
    shares: Sequence[PublicKeySwitchShare],
) -> Ciphertext:
    r"""Return $(c_0+\sum_i h_{0,i},\,\sum_i h_{1,i})$, an encryption of the same message under the target key."""

    _output_shares(descriptor, shares, PublicKeySwitchShare, ciphertext)
    source = ring.coefficient_ciphertext(engine, ciphertext)
    c0 = ring.sum_standard(
        engine, [source.c0, *(share.h0 for share in shares)], source.prime_ids
    )
    c1 = ring.sum_standard(
        engine, [share.h1 for share in shares], source.prime_ids
    )
    return engine.attach(
        Ciphertext(
            data=torch.stack((c0, c1)),
            depth=source.depth,
            scale=source.scale,
            prime_ids=source.prime_ids,
        )
    )


def combine_refresh(
    engine: Engine,
    descriptor: Descriptor,
    ciphertext: Ciphertext,
    shares: Sequence[RefreshShare],
) -> Ciphertext:
    r"""Return the refreshed ciphertext $(\lfloor r x\rceil+\sum_i h_{1,i},\,a)$ at the target depth.

    $x=c_0+\sum_i h_{0,i}$, read as the centered integer in $(-q_\ell/2,q_\ell/2]$, equals $\Delta_\mathrm{in}m+e+\sum_ie^{\mathrm{flood}}_i-\sum_iM_i$ when the masks fit the input modulus, and $r=\Delta_\mathrm{out}/\Delta_\mathrm{in}$. :meth:`fhelium.eager.Engine.scaled_basis_conversion` computes $\lfloor rx\rceil$ in the target rows on the ciphertext's device for $|x|<2^{b+\lceil\log_2(|T|+1)\rceil}$, with $b$ the largest ``mask_bits`` of the shares. The output phase is $r(\Delta_\mathrm{in}m+e+\sum_ie^{\mathrm{flood}}_i)$ plus rounding and key-generation noise, at scale $\Delta_\mathrm{out}$.
    """

    _output_shares(descriptor, shares, RefreshShare, ciphertext)
    targets = {
        (share.nonce, share.target_depth, share.target_scale)
        for share in shares
    }
    if len(targets) != 1:
        raise ValueError("refresh shares disagree on nonce or target")
    nonce, target_depth, target_scale = targets.pop()
    mask_bits = max(share.mask_bits for share in shares)
    config = engine.config
    source = ring.coefficient_ciphertext(engine, ciphertext)
    input_ids = source.prime_ids
    target_ids = config.q_prime_ids(target_depth)
    device = source.device
    masked = ring.sum_standard(
        engine, [source.c0, *(share.h0 for share in shares)], input_ids
    )
    ratio = Fraction(target_scale) / Fraction(source.scale)
    scaled = engine.scaled_basis_conversion(
        masked,
        ratio,
        source_prime_ids=input_ids,
        target_prime_ids=target_ids,
        magnitude_bits=mask_bits + math.ceil(math.log2(len(shares) + 1)),
    )
    c0 = ring.sum_standard(
        engine, [scaled, *(share.h1 for share in shares)], target_ids
    )
    batch = tuple(source.batch_shape)
    a = engine.expand_seed(
        descriptor.seed(f"refresh:{nonce}", device=device),
        prime_ids=target_ids,
        count=math.prod(batch),
        device=device,
    ).reshape(*batch, len(target_ids), config.N)
    c1 = ring.ntt_to_coefficient(
        engine, a, a, depth=target_depth, prime_ids=target_ids
    )[0]
    return engine.attach(
        Ciphertext(
            data=torch.stack((c0, c1)),
            depth=target_depth,
            scale=target_scale,
            prime_ids=target_ids,
        )
    )
