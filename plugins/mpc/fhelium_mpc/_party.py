"""Per-party protocol state and share generation."""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
import math

import torch

from fhelium.eager import Engine, FloodingProfile
from fhelium.values import Ciphertext, PublicKey, RotationKey, SecretKey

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
    ThresholdShare,
    check_shares,
)

# Gaussian tail factor of the flooding-noise bound used when sizing refresh masks.
_TAIL_BITS = 4


def lagrange_coefficient(
    points: Sequence[int], point: int, modulus: int
) -> int:
    r"""Return $\lambda_j(T)=\prod_{k\in T,k\ne j}\alpha_k/(\alpha_k-\alpha_j) \bmod q$."""

    numerator, denominator = 1, 1
    for other in points:
        if other != point:
            numerator = numerator * other % modulus
            denominator = denominator * (other - point) % modulus
    return numerator * pow(denominator, -1, modulus) % modulus


class Party:
    r"""One participant of a multiparty CKKS protocol instance.

    The party holds its additive secret share $s_i$ (the joint secret is $s=\sum_i s_i$), after threshold dealing its Shamir share $\sum_k f_k(\alpha_i)$, and the one-time state of the relinearization-key rounds and refreshes. Each method returns a message for the application to deliver; the secret material never leaves the object except in :class:`ThresholdShare` messages addressed to another party. ``secret_key`` supplies $s_i$ as a first-chain-basis QP NTT/Montgomery :class:`~fhelium.SecretKey`; by default the Engine samples a ternary share on ``device``.

    Output protocols take an online set ``active`` of at least $t$ parties. With every party online, party $i$ uses $s'_i=s_i$; otherwise it uses $s'_i=\lambda_i(T)\sum_k f_k(\alpha_i)$, and $\sum_{i\in T}s'_i=s$ modulo every prime.
    """

    def __init__(
        self,
        engine: Engine,
        descriptor: Descriptor,
        party_id: str,
        *,
        secret_key: SecretKey | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        descriptor.check_engine(engine)
        if party_id not in descriptor.parties:
            raise ValueError(f"{party_id!r} is not a party of the descriptor")
        self.engine = engine
        self.descriptor = descriptor
        self.party_id = party_id
        self._secret = (
            engine.create_secret_key(modulus_basis="QP", device=device)
            if secret_key is None
            else secret_key
        )
        self.device = self._secret.device
        self._threshold_share: SecretKey | None = None
        self._active_shares: dict[tuple[str, ...], SecretKey] = {}
        self._ephemeral: SecretKey | None = None
        self._relinearization_started = False
        self._dealt = False
        self._refresh_nonces: set[int] = set()

    def _message(self) -> dict[str, str]:
        return {"descriptor": self.descriptor.digest, "sender": self.party_id}

    def _seed(self, label: str) -> torch.Tensor:
        return self.descriptor.seed(label, device=self.device)

    # Key generation.

    def ckg_share(self) -> PublicKeyShare:
        r"""Return the collective public-key share $p_{0,i}=-a s_i+e_i$."""

        key = self.engine.create_public_key(
            self._secret, uniform_seed=self._seed("public_key")
        )
        return PublicKeyShare(**self._message(), k0=key.k0)

    def _key_switch_k0(
        self,
        source: SecretKey,
        destination: SecretKey,
        *,
        uniform_seed: torch.Tensor | None = None,
        uniform: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""Return $k_{d,0}=-a_d s_\mathrm{dst}+P s_\mathrm{src}+e_d$ for every digit ``d``."""

        key = self.engine.create_key_switch_key(
            source,
            destination,
            uniform_seed=uniform_seed,
            uniform_component_by_key_digit=uniform,
            **self.descriptor.key_layout,
        )
        return key.data[:, 0]

    def rkg_round1(self) -> RelinearizationShare:
        r"""Sample the ephemeral secret $u_i$ and return round one of relinearization-key generation.

        $h_{0,i}$ is the key-switch material from $s_i$ to $u_i$ under the CRS uniform $a$, and $h_{1,i}=s_i a+e_{1,i}$ is the material from $0$ to $-s_i$ under the same $a$. A party runs the two rounds once.
        """

        if self._relinearization_started:
            raise RuntimeError(
                "relinearization-key round one was already produced"
            )
        self._relinearization_started = True
        self._ephemeral = self.engine.create_secret_key(
            modulus_basis="QP", device=self.device
        )
        seed = self._seed("relinearization")
        h0 = self._key_switch_k0(
            self._secret, self._ephemeral, uniform_seed=seed
        )
        h1 = self._key_switch_k0(
            ring.zero_secret(self._secret),
            ring.negate_secret(self.engine, self._secret),
            uniform_seed=seed,
        )
        return RelinearizationShare(**self._message(), round=1, h0=h0, h1=h1)

    def rkg_round2(self, round1: RelinearizationRound1) -> RelinearizationShare:
        r"""Return round two $h'_{0,i}=s_i h_0+e_{2,i}$, $h'_{1,i}=(u_i-s_i)h_1+e_{3,i}$ and erase $u_i$."""

        if round1.descriptor != self.descriptor.digest:
            raise ValueError(
                "round-one aggregate belongs to another protocol instance"
            )
        ephemeral = self._ephemeral
        if ephemeral is None:
            raise RuntimeError(
                "relinearization-key round two requires one unused round one"
            )
        self._ephemeral = None
        prime_ids = self._key_prime_ids()
        zero = ring.zero_secret(self._secret)
        h0 = self._key_switch_k0(
            zero,
            ring.negate_secret(self.engine, self._secret),
            uniform=ring.parameter_rows(self.engine, round1.h0, prime_ids),
        )
        h1 = self._key_switch_k0(
            zero,
            ring.subtract_secrets(self.engine, self._secret, ephemeral),
            uniform=ring.parameter_rows(self.engine, round1.h1, prime_ids),
        )
        return RelinearizationShare(**self._message(), round=2, h0=h0, h1=h1)

    def _key_prime_ids(self) -> tuple[int, ...]:
        from fhelium.values import RelinearizationKey

        return self.engine.declare_key(
            RelinearizationKey, **self.descriptor.key_layout
        ).prime_ids

    def rotation_key_share(self, rotation_step: int) -> GaloisKeyShare:
        r"""Return the rotation-key share $-a s_i+P\sigma_g(s_i)+e_i$ for a signed slot step."""

        step = RotationKey.normalize_step(
            rotation_step, ring_dimension=self.engine.ring_dimension
        )
        key = self.engine.create_rotation_key(
            step,
            self._secret,
            uniform_seed=self._seed(f"rotation:{step}"),
            **self.descriptor.key_layout,
        )
        return GaloisKeyShare(
            **self._message(), rotation_step=step, k0=key.data[:, 0]
        )

    def conjugation_key_share(self) -> GaloisKeyShare:
        r"""Return the conjugation-key share $-a s_i+P\sigma_{2N-1}(s_i)+e_i$."""

        key = self.engine.create_conjugation_key(
            self._secret,
            uniform_seed=self._seed("conjugation"),
            **self.descriptor.key_layout,
        )
        return GaloisKeyShare(
            **self._message(), rotation_step=None, k0=key.data[:, 0]
        )

    # Threshold dealing.

    def threshold_shares(self) -> tuple[ThresholdShare, ...]:
        r"""Deal $s_i$ with a degree $t-1$ polynomial $f_i$, $f_i(0)=s_i$, returning $f_i(\alpha_j)$ for every party $j$.

        The coefficients of $f_i$ are uniform residues sampled independently for every prime. A party deals once.
        """

        if self._dealt:
            raise RuntimeError(
                "this party has already dealt its threshold shares"
            )
        self._dealt = True
        degree = self.descriptor.threshold - 1
        coefficients = (
            self.engine.sample_polynomial(
                "uniform",
                basis="QP",
                domain="ntt",
                device=self.device,
                batch_shape=(degree,),
            ).unbind(0)
            if degree
            else ()
        )
        rns = self.engine.rns_context(self.device)
        shares = []
        for recipient in self.descriptor.parties:
            alpha = self.descriptor.evaluation_point(recipient)
            value = self._secret.data
            for power, coefficient in enumerate(coefficients, start=1):
                term = rns.montgomery_mul_row_scalars_standard(
                    coefficient.contiguous(),
                    ring.montgomery_scalars(
                        self.engine, self._secret, alpha**power
                    ),
                    include_p=True,
                )
                value = rns.add_lazy(value, term, include_p=True)
            shares.append(
                ThresholdShare(
                    **self._message(), recipient=recipient, data=value
                )
            )
        return tuple(shares)

    def receive_threshold_shares(
        self, shares: Sequence[ThresholdShare]
    ) -> None:
        r"""Combine one share from every dealer into the Shamir share $\sum_k f_k(\alpha_i)$."""

        check_shares(
            self.descriptor, shares, ThresholdShare, self.descriptor.parties
        )
        if any(share.recipient != self.party_id for share in shares):
            raise ValueError("threshold shares are addressed to another party")
        data = ring.sum_lazy(
            self.engine,
            [share.data.to(self.device) for share in shares],
            self._secret.prime_ids,
        )
        self._threshold_share = SecretKey(
            data=data, prime_ids=self._secret.prime_ids
        )
        self._active_shares.clear()

    def _share_for(self, active: tuple[str, ...]) -> SecretKey:
        if self.party_id not in active:
            raise ValueError(
                f"{self.party_id!r} is not in the online set {active}"
            )
        if active == self.descriptor.parties:
            return self._secret
        cached = self._active_shares.get(active)
        if cached is not None:
            return cached
        if self._threshold_share is None:
            raise RuntimeError(
                "an online set smaller than all parties requires threshold shares"
            )
        points = [self.descriptor.evaluation_point(name) for name in active]
        point = self.descriptor.evaluation_point(self.party_id)
        moduli = self.engine.parameters.primes
        radix = self.engine.rns_context(self.device).montgomery_parameters.R
        scalars = torch.tensor(
            [
                lagrange_coefficient(points, point, moduli[i])
                * radix
                % moduli[i]
                for i in self._secret.prime_ids
            ],
            dtype=self._secret.data.dtype,
            device=self.device,
        )
        data = self.engine.rns_context(
            self.device
        ).montgomery_mul_row_scalars_standard(
            self._threshold_share.data, scalars, include_p=True
        )
        share = SecretKey(data=data, prime_ids=self._secret.prime_ids)
        self._active_shares[active] = share
        return share

    # Output protocols.

    def _flooding_noise(
        self, ciphertext: Ciphertext, flooding: FloodingProfile | None
    ) -> torch.Tensor | None:
        if flooding is None:
            return None
        return self.engine.sample_polynomial(
            "gaussian",
            sigma=flooding.sigma,
            basis=ciphertext.prime_ids,
            domain="coefficient",
            device=self.device,
            batch_shape=tuple(ciphertext.batch_shape),
        )

    def _decryption_term(
        self,
        ciphertext: Ciphertext,
        active: tuple[str, ...],
        flooding: FloodingProfile | None,
    ) -> torch.Tensor:
        ciphertext.assert_state(modulus_basis="Q", components=2)
        product = ring.secret_product(
            self.engine, ciphertext, self._share_for(active)
        )
        noise = self._flooding_noise(ciphertext, flooding)
        if noise is None:
            return product
        return self.engine.rns_context(self.device).add_standard(
            product, noise, prime_ids=ciphertext.prime_ids
        )

    def decryption_share(
        self,
        ciphertext: Ciphertext,
        *,
        active: Sequence[str] | None = None,
        flooding: FloodingProfile | None,
    ) -> DecryptionShare:
        r"""Return $h_i=c_1 s'_i+e^{\mathrm{flood}}_i$ with Gaussian $e^{\mathrm{flood}}_i$ of standard deviation ``flooding.sigma``.

        ``flooding=None`` omits the flooding noise; the combined phase then reveals the ciphertext noise, which depends on the secret.
        """

        selected = self.descriptor.active_set(active)
        data = self._decryption_term(ciphertext, selected, flooding)
        return DecryptionShare(
            **self._message(),
            active=selected,
            prime_ids=ciphertext.prime_ids,
            data=data,
        )

    def public_key_switch_share(
        self,
        ciphertext: Ciphertext,
        public_key: PublicKey,
        *,
        active: Sequence[str] | None = None,
        flooding: FloodingProfile | None,
    ) -> PublicKeySwitchShare:
        r"""Return the PCKS share re-encrypting $c_1 s'_i$ under the target key $(p'_0,p'_1)$.

        $(u_ip'_0+e_{0,i},\,u_ip'_1+e_{1,i})$ is a fresh public-key encryption of zero on the ciphertext basis.
        """

        selected = self.descriptor.active_set(active)
        term = self._decryption_term(ciphertext, selected, flooding)
        slots = torch.zeros(
            (*ciphertext.batch_shape, self.engine.num_slots),
            dtype=torch.complex128,
            device=self.device,
        )
        zero = self.engine.encrypt(
            self.engine.encode(
                slots, basis=ciphertext.prime_ids, scale=ciphertext.scale
            ),
            public_key,
            output_domain="coefficient",
        )
        h0 = self.engine.rns_context(self.device).add_standard(
            term, zero.c0, prime_ids=ciphertext.prime_ids
        )
        return PublicKeySwitchShare(
            **self._message(),
            active=selected,
            prime_ids=ciphertext.prime_ids,
            h0=h0,
            h1=zero.c1.contiguous(),
        )

    def refresh_share(
        self,
        ciphertext: Ciphertext,
        *,
        nonce: int,
        message_bits: float,
        flooding: FloodingProfile | None,
        active: Sequence[str] | None = None,
        target_basis: Sequence[int] | None = None,
        target_scale: float | None = None,
        statistical_security: int = 40,
    ) -> RefreshShare:
        r"""Return the collective refresh share moving a ciphertext to the Q basis ``target_basis`` (default: the first chain basis).

        The party samples a mask $M_i$ uniform on $[-2^b,2^b)$ from its Engine's ChaCha20 stream with $b=\max(\mathtt{message\_bits},\log_2\sigma+4)+\lambda$, where ``message_bits`` bounds $\log_2$ of the phase coefficients $|\Delta_\mathrm{in}m+e|$, $\sigma$ is the flooding standard deviation and $\lambda$ is ``statistical_security``. The masked decryption share $h_{0,i}=c_1 s'_i-M_i+e^{\mathrm{flood}}_i$ is modulo the input primes $q_\ell$, and the re-encryption share $h_{1,i}=-a s'_i+\lfloor rM_i\rceil+e_i$ with $r=\Delta_\mathrm{out}/\Delta_\mathrm{in}$ is modulo the target primes, where $a$ is the CRS uniform of refresh ``nonce`` and $e_i$ is fresh key-generation noise. ``target_scale`` defaults to the chain scale of ``target_basis``. $\lfloor rM_i\rceil$ and the combination's $\lfloor rx\rceil$ are computed by :meth:`fhelium.eager.Engine.scaled_basis_conversion`, which needs catalog primes outside the target rows with product above $2^{b+\lceil\log_2(|T|+1)\rceil}$. Combination requires $q_\ell>2^{b+1}|T|$ for the online set $T$; a party uses each ``nonce`` once.
        """

        selected = self.descriptor.active_set(active)
        if nonce in self._refresh_nonces:
            raise RuntimeError(
                f"refresh nonce {nonce} was already used by this party"
            )
        parameters = self.engine.parameters
        flood_bits = (
            0.0 if flooding is None else math.log2(flooding.sigma) + _TAIL_BITS
        )
        mask_bits = (
            math.ceil(max(message_bits, flood_bits)) + statistical_security
        )
        input_bits = math.log2(
            math.prod(parameters.primes[i] for i in ciphertext.prime_ids)
        )
        if input_bits <= mask_bits + 1 + math.log2(len(selected)):
            raise ValueError(
                f"refresh masks need {mask_bits + 1 + math.ceil(math.log2(len(selected)))} "
                f"bits of input modulus, but the ciphertext basis has {input_bits:.1f}"
            )
        self._refresh_nonces.add(nonce)
        target_ids = (
            parameters.chain[-1]
            if target_basis is None
            else tuple(target_basis)
        )
        scale = (
            parameters.chain.scale(target_ids)
            if target_scale is None
            else target_scale
        )
        ratio = Fraction(scale) / Fraction(ciphertext.scale)
        share = self._share_for(selected)
        batch = tuple(ciphertext.batch_shape)
        input_ids = ciphertext.prime_ids
        mask = self.engine.sample_polynomial(
            "uniform_integer",
            basis=input_ids,
            domain="coefficient",
            device=self.device,
            batch_shape=batch,
            bits=mask_bits,
        )
        rns = self.engine.rns_context(self.device)
        h0 = rns.sub_standard(
            self._decryption_term(ciphertext, selected, flooding),
            mask,
            prime_ids=input_ids,
        )

        a = self.engine.expand_seed(
            self._seed(f"refresh:{nonce}"),
            prime_ids=target_ids,
            count=math.prod(batch),
            device=self.device,
        ).reshape(*batch, len(target_ids), parameters.ring.N)
        rows = ring.secret_rows(share, target_ids).expand(a.shape).contiguous()
        product = rns.montgomery_mul(a, rows, prime_ids=target_ids)
        product = ring.ntt_to_coefficient(
            self.engine,
            product,
            product,
            prime_ids=target_ids,
        )[0]
        error = self.engine.sample_polynomial(
            "gaussian",
            sigma=parameters.ring.sigma,
            basis=target_ids,
            domain="coefficient",
            device=self.device,
            batch_shape=batch,
        )
        scaled_mask = self.engine.scaled_basis_conversion(
            mask,
            ratio,
            source_prime_ids=input_ids,
            target_prime_ids=target_ids,
            magnitude_bits=mask_bits + 1,
        )
        h1 = rns.sub_standard(
            rns.add_standard(error, scaled_mask, prime_ids=target_ids),
            product,
            prime_ids=target_ids,
        )
        return RefreshShare(
            **self._message(),
            active=selected,
            nonce=nonce,
            prime_ids=ciphertext.prime_ids,
            target_basis=target_ids,
            target_scale=float(scale),
            mask_bits=mask_bits,
            h0=h0,
            h1=h1,
        )
