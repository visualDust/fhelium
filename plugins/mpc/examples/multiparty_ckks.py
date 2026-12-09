#!/usr/bin/env python3

"""Simulate three CKKS parties in one process: collective keys, threshold decryption, public-key switching and refresh.

Each party has its own Engine and secret share; a server Engine holds only the aggregated public and evaluation keys. Every message passes through ``fhelium_mpc.encode`` and ``decode`` as it would cross a network. The server evaluates ``roll(x * y, 1)`` with Eager operations and with ``fhelium.compile``; any two of the three parties decrypt the result, switch it to a querier's public key, or refresh it to the first chain basis.
"""

from __future__ import annotations

import argparse
import math
import secrets
from typing import cast

import torch

from fhelium import Ring, assemble_chain
import fhelium_mpc as mpc
from fhelium import compile as fc
from fhelium.eager import Engine, flooding_profile
from fhelium.values import Ciphertext


def transmit[M: mpc.Message | mpc.RelinearizationRound1](
    message: M, device: torch.device
) -> M:
    """Encode a message to bytes and decode it at the receiver."""

    return cast(M, mpc.decode(mpc.encode(message), device=device))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--statistical-security", type=int, default=20)
    args = parser.parse_args()
    device = torch.device(args.device)

    parameters = assemble_chain(
        ring=Ring(logN=14),
        rescales=(50,) * 4,
        terminal=50,
        auxiliary=(2, 60),
        scale=2.0**50,
    )
    server = Engine(parameters, allow_automatic_key_generation=False)
    names = ("A", "B", "C")
    descriptor = mpc.Descriptor(
        server, parties=names, threshold=2, crs_seed=secrets.token_bytes(32)
    )
    parties = {
        name: mpc.Party(Engine(parameters), descriptor, name, device=device)
        for name in names
    }

    def send[M: mpc.Message | mpc.RelinearizationRound1](message: M) -> M:
        return transmit(message, device)

    # Key generation with every party online.
    public_key = mpc.aggregate_public_key(
        server, descriptor, [send(p.ckg_share()) for p in parties.values()]
    )
    round1 = mpc.aggregate_rkg_round1(
        server, descriptor, [send(p.rkg_round1()) for p in parties.values()]
    )
    relinearization_key = mpc.aggregate_relinearization_key(
        server,
        descriptor,
        round1,
        [send(p.rkg_round2(send(round1))) for p in parties.values()],
    )
    rotation_key = mpc.aggregate_rotation_key(
        server,
        descriptor,
        [send(p.rotation_key_share(1)) for p in parties.values()],
    )
    server.set_public_key(public_key)
    server.keys.add(relinearization_key)
    server.keys.add(rotation_key)

    # Threshold dealing: every party sends one Shamir share to each party.
    inbox: dict[str, list[mpc.ThresholdShare]] = {name: [] for name in names}
    for party in parties.values():
        for share in party.threshold_shares():
            inbox[share.recipient].append(send(share))
    for name, party in parties.items():
        party.receive_threshold_shares(inbox[name])

    # Server computation on ciphertexts encrypted under the joint public key.
    generator = torch.Generator().manual_seed(7)
    x = (
        torch.rand(
            parameters.ring.num_slots, generator=generator, dtype=torch.float64
        )
        - 0.5
    ).to(device)
    y = (
        torch.rand(
            parameters.ring.num_slots, generator=generator, dtype=torch.float64
        )
        - 0.5
    ).to(device)
    ct_x = server.encrypt_message(x, device=device)
    ct_y = server.encrypt_message(y, device=device)
    expected = torch.roll(x * y, 1)

    def model(a: Ciphertext, b: Ciphertext) -> Ciphertext:
        product = server.relinearize(
            server.multiply(
                server.coefficient_domain_to_ntt_domain(a),
                server.coefficient_domain_to_ntt_domain(b),
            ),
            relinearization_key,
            rescale=True,
        )
        return server.rotate_with_key(product, rotation_key)

    results = {
        "eager": model(ct_x, ct_y),
        "compiled": fc.compile(model)(ct_x, ct_y),
    }

    profile = flooding_profile(
        noise_bits=12, statistical_security=args.statistical_security
    )
    print(
        f"flooding sigma 2^{math.log2(profile.sigma):.1f}, expected slot RMS error "
        f"2^{profile.slot_error_bits(results['eager'].scale, parameters.ring.N):.1f} per party"
    )

    def decrypt(ct, active):
        shares = [
            send(
                parties[name].decryption_share(
                    ct, active=active, flooding=profile
                )
            )
            for name in active
        ]
        plaintext = mpc.combine_decryption(server, descriptor, ct, shares)
        return server.decode(plaintext, is_real=True)

    for route, ct in results.items():
        for active in (("A", "B"), ("A", "C"), ("B", "C"), names):
            error = float((decrypt(ct, active) - expected).abs().max())
            print(
                f"{route:8s} decrypted by {'+'.join(active):5s}: max abs error {error:.3e}"
            )

    # Public-key switching to a querier who holds an ordinary secret key.
    querier = Engine(parameters)
    querier_secret = querier.create_secret_key(device=device)
    querier_public = querier.create_public_key(querier_secret)
    active = ("B", "C")
    switched = mpc.combine_public_key_switch(
        server,
        descriptor,
        results["eager"],
        [
            send(
                parties[name].public_key_switch_share(
                    results["eager"],
                    querier_public,
                    active=active,
                    flooding=profile,
                )
            )
            for name in active
        ],
    )
    decoded = querier.decrypt_message(switched, querier_secret, is_real=True)
    print(
        f"PCKS to querier by B+C: max abs error {float((decoded - expected).abs().max()):.3e}"
    )

    # Collective refresh from chain position 1 to the first chain basis.
    source = results["eager"]
    active = ("A", "C")
    refreshed = mpc.combine_refresh(
        server,
        descriptor,
        source,
        [
            send(
                parties[name].refresh_share(
                    source,
                    nonce=0,
                    # |x y| < 1 bounds the phase coefficients by the scale.
                    message_bits=math.log2(source.scale),
                    flooding=profile,
                    active=active,
                    statistical_security=args.statistical_security,
                )
            )
            for name in active
        ],
    )
    print(
        f"refresh by A+C: {len(source.prime_ids)} -> {len(refreshed.prime_ids)} primes, "
        f"max abs error {float((decrypt(refreshed, names) - expected).abs().max()):.3e}"
    )
    product = server.relinearize(
        server.multiply(
            server.coefficient_domain_to_ntt_domain(refreshed),
            server.coefficient_domain_to_ntt_domain(refreshed),
        ),
        relinearization_key,
        rescale=True,
    )
    error = float((decrypt(product, names) - expected**2).abs().max())
    print(
        f"square after refresh: {len(product.prime_ids)} primes, max abs error {error:.3e}"
    )


if __name__ == "__main__":
    main()
