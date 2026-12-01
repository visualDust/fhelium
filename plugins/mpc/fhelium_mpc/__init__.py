r"""Multiparty and threshold CKKS protocols for FHElium (Experimental).

$N$ parties hold additive secret shares $s_i$ of a joint secret $s=\sum_i s_i$ that no party knows. The protocols of Mouchet et al. (2021) generate the joint public key (CKG), the relinearization key in two rounds (RKG), and rotation and conjugation keys from party shares; the results are ordinary FHElium keys, so encrypted computation runs unchanged with Eager or :func:`fhelium.compile`. Collective decryption, public-key switching (PCKS) to a target public key, and collective refresh to a higher depth replace the single-key decryption, re-encryption and bootstrapping steps. Shamir dealing with threshold $t$ lets any $t$ online parties run the output protocols.

:class:`Descriptor` fixes the public parameters of a protocol instance, :class:`Party` holds one party's secret state and produces its messages, and the ``aggregate_*`` and ``combine_*`` functions turn the messages of all (or the online) parties into keys, plaintexts and ciphertexts. :func:`encode` and :func:`decode` convert messages to bytes for transport.

Security model: semi-honest parties, at most $t-1$ of which collude. The package does not authenticate parties or messages, verify shares against malicious behaviour, or provide transport; threshold shares need a confidential channel. Decryption, PCKS and refresh shares add Gaussian flooding noise with the standard deviation of a :class:`fhelium.eager.FloodingProfile`; the protection it gives follows from the noise bound and statistical security parameter recorded in that profile.
"""

from ._combine import (
    aggregate_conjugation_key,
    aggregate_public_key,
    aggregate_relinearization_key,
    aggregate_rkg_round1,
    aggregate_rotation_key,
    combine_decryption,
    combine_public_key_switch,
    combine_refresh,
)
from ._messages import (
    DecryptionShare,
    Descriptor,
    GaloisKeyShare,
    Message,
    PublicKeyShare,
    PublicKeySwitchShare,
    RefreshShare,
    RelinearizationRound1,
    RelinearizationShare,
    ThresholdShare,
    decode,
    encode,
)
from ._party import Party, lagrange_coefficient

__all__ = [
    "DecryptionShare",
    "Descriptor",
    "GaloisKeyShare",
    "Message",
    "Party",
    "PublicKeyShare",
    "PublicKeySwitchShare",
    "RefreshShare",
    "RelinearizationRound1",
    "RelinearizationShare",
    "ThresholdShare",
    "aggregate_conjugation_key",
    "aggregate_public_key",
    "aggregate_relinearization_key",
    "aggregate_rkg_round1",
    "aggregate_rotation_key",
    "combine_decryption",
    "combine_public_key_switch",
    "combine_refresh",
    "decode",
    "encode",
    "lagrange_coefficient",
]
