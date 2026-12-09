"""Protocol descriptors and the messages exchanged by the parties."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
import hashlib
import json
from typing import Any, ClassVar

import numpy as np
import torch

from fhelium import CkksParameters
from fhelium.eager import Engine
from fhelium.serialization import dump_tensors, load_tensors

PROTOCOL_VERSION = "fhelium-mpc/1"


class Descriptor:
    r"""Public parameters of one multiparty CKKS protocol instance.

    A descriptor fixes the CKKS parameter digest (:meth:`fhelium.CkksParameters.parameter_digest`), the ordered party names, the decryption threshold $t$, the common reference string (CRS) seed and the evaluation-key layout. Party $j$ in ``parties`` (counting from zero) has the Shamir evaluation point $\alpha_j=j+1$. Every message records :attr:`digest`, and the aggregation functions accept only messages of the same instance. ``digit_prime_ids`` and ``p_prime_ids`` select the hybrid key layout of :meth:`fhelium.eager.Engine.create_key_switch_key`; ``None`` selects the Engine default.

    The uniform polynomial $a$ of every key and refresh is the ChaCha12 expansion of a seed derived from the CRS seed, the descriptor digest and a label naming the key, so all parties compute the same $a$ without exchanging it.
    """

    def __init__(
        self,
        parameters: Engine | CkksParameters | str,
        *,
        parties: Sequence[str],
        threshold: int | None = None,
        crs_seed: bytes,
        digit_prime_ids: Sequence[Sequence[int]] | None = None,
        p_prime_ids: Sequence[int] | None = None,
    ) -> None:
        if isinstance(parameters, str):
            self.parameter_digest = parameters
        elif isinstance(parameters, Engine):
            self.parameter_digest = parameters.parameter_digest
        else:
            self.parameter_digest = parameters.parameter_digest()
        self.parties = tuple(str(name) for name in parties)
        if len(set(self.parties)) != len(self.parties) or not self.parties:
            raise ValueError("parties must be distinct names")
        self.threshold = (
            len(self.parties) if threshold is None else int(threshold)
        )
        if not 1 <= self.threshold <= len(self.parties):
            raise ValueError(f"threshold must be in [1, {len(self.parties)}]")
        self.crs_seed = bytes(crs_seed)
        self.digit_prime_ids = (
            None
            if digit_prime_ids is None
            else tuple(tuple(int(i) for i in rows) for rows in digit_prime_ids)
        )
        self.p_prime_ids = (
            None if p_prime_ids is None else tuple(int(i) for i in p_prime_ids)
        )
        self.digest = (
            "sha256:"
            + hashlib.sha256(
                json.dumps(self.to_dict(), sort_keys=True).encode()
            ).hexdigest()
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON form from which :meth:`from_dict` rebuilds the descriptor."""

        return {
            "protocol": PROTOCOL_VERSION,
            "parameter_digest": self.parameter_digest,
            "parties": list(self.parties),
            "threshold": self.threshold,
            "crs_seed": self.crs_seed.hex(),
            "digit_prime_ids": None
            if self.digit_prime_ids is None
            else [list(rows) for rows in self.digit_prime_ids],
            "p_prime_ids": None
            if self.p_prime_ids is None
            else list(self.p_prime_ids),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Descriptor:
        if data["protocol"] != PROTOCOL_VERSION:
            raise ValueError(f"Unsupported protocol {data['protocol']!r}")
        return cls(
            data["parameter_digest"],
            parties=data["parties"],
            threshold=data["threshold"],
            crs_seed=bytes.fromhex(data["crs_seed"]),
            digit_prime_ids=data["digit_prime_ids"],
            p_prime_ids=data["p_prime_ids"],
        )

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Descriptor) and other.digest == self.digest

    def __hash__(self) -> int:
        return hash(self.digest)

    def __repr__(self) -> str:
        return (
            f"Descriptor(parties={self.parties}, threshold={self.threshold}, "
            f"digest={self.digest[:19]}...)"
        )

    @property
    def key_layout(self) -> dict[str, Any]:
        """Keyword arguments selecting the key layout in Engine key generation."""

        return {
            "digit_prime_ids": self.digit_prime_ids,
            "p_prime_ids": self.p_prime_ids,
        }

    def check_engine(self, engine: Engine) -> None:
        if engine.parameter_digest != self.parameter_digest:
            raise ValueError(
                "Engine CKKS parameters differ from the protocol descriptor: "
                f"{engine.parameter_digest} != {self.parameter_digest}"
            )

    def seed(self, label: str, *, device: torch.device | str) -> torch.Tensor:
        """Return the int64 ``[5]`` ChaCha12 seed of the uniform component named ``label``."""

        digest = hashlib.blake2b(
            self.crs_seed + self.digest.encode() + b"\0" + label.encode(),
            digest_size=40,
        ).digest()
        words = np.frombuffer(digest, dtype="<i8").copy()
        return torch.from_numpy(words).to(device)

    def evaluation_point(self, party: str) -> int:
        return self.parties.index(party) + 1

    def active_set(self, active: Sequence[str] | None) -> tuple[str, ...]:
        """Return the online parties in descriptor order; ``None`` selects every party."""

        if active is None:
            return self.parties
        selected = set(active)
        if not selected <= set(self.parties):
            raise ValueError(
                f"Unknown parties {sorted(selected - set(self.parties))}"
            )
        if len(selected) < self.threshold:
            raise ValueError(
                f"{len(selected)} online parties are fewer than the threshold {self.threshold}"
            )
        return tuple(name for name in self.parties if name in selected)


# Messages.

_MESSAGE_TYPES: dict[str, type[Message]] = {}


@dataclass
class Message:
    """Base of the protocol messages: the descriptor digest and the sending party.

    Tensor fields hold share data; other fields are JSON metadata. :func:`encode` and :func:`decode` convert a message to and from bytes in the FHElium value container format.
    """

    kind: ClassVar[str] = ""
    descriptor: str
    sender: str

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        _MESSAGE_TYPES[cls.kind] = cls


@dataclass
class PublicKeyShare(Message):
    r"""CKG share $p_{0,i}=-a s_i+e_i$ on first-chain-basis Q, NTT/Montgomery ``[row, N]``."""

    kind: ClassVar[str] = "public_key_share"
    k0: torch.Tensor


@dataclass
class RelinearizationShare(Message):
    r"""One party's share of relinearization-key round ``round`` (1 or 2).

    Round one holds $h_{0,i}=-u_i a+P s_i+e_{0,i}$ and $h_{1,i}=s_i a+e_{1,i}$; round two holds $h'_{0,i}=s_i h_0+e_{2,i}$ and $h'_{1,i}=(u_i-s_i)h_1+e_{3,i}$, each ``[digit, key row, N]`` NTT/Montgomery with $P s_i$ on the rows of digit $d$ only.
    """

    kind: ClassVar[str] = "relinearization_share"
    round: int
    h0: torch.Tensor
    h1: torch.Tensor


@dataclass
class RelinearizationRound1:
    r"""Aggregated first round $(h_0,h_1)=(\sum_i h_{0,i},\sum_i h_{1,i})$, sent to every party."""

    kind: ClassVar[str] = "relinearization_round1"
    descriptor: str
    h0: torch.Tensor
    h1: torch.Tensor


@dataclass
class GaloisKeyShare(Message):
    r"""Rotation or conjugation key share $h_i=-a s_i+P\sigma_g(s_i)+e_i$, ``[digit, key row, N]``.

    ``rotation_step`` is the normalized slot step of a rotation key and ``None`` for the conjugation key.
    """

    kind: ClassVar[str] = "galois_key_share"
    rotation_step: int | None
    k0: torch.Tensor


@dataclass
class ThresholdShare(Message):
    r"""Shamir share $f_i(\alpha_j)$ of dealer $i$'s secret for ``recipient`` $j$, first-chain-basis QP NTT/Montgomery.

    The data is secret: the application delivers it only to the recipient over a confidential channel.
    """

    kind: ClassVar[str] = "threshold_share"
    recipient: str
    data: torch.Tensor


@dataclass
class DecryptionShare(Message):
    r"""Collective decryption share $h_i=c_1 s'_i+e^{\mathrm{flood}}_i$ for the online set ``active``.

    ``data`` is coefficient-domain standard residues ``[*batch, row, N]`` in the ciphertext rows ``prime_ids``.
    """

    kind: ClassVar[str] = "decryption_share"
    active: tuple[str, ...]
    prime_ids: tuple[int, ...]
    data: torch.Tensor


@dataclass
class PublicKeySwitchShare(Message):
    r"""PCKS share $h_{0,i}=s'_i c_1+u_i p'_0+e^{\mathrm{flood}}_{0,i}$, $h_{1,i}=u_i p'_1+e_{1,i}$ in the ciphertext rows."""

    kind: ClassVar[str] = "public_key_switch_share"
    active: tuple[str, ...]
    prime_ids: tuple[int, ...]
    h0: torch.Tensor
    h1: torch.Tensor


@dataclass
class RefreshShare(Message):
    r"""Collective refresh share for refresh number ``nonce``.

    $h_{0,i}=c_1 s'_i-M_i+e^{\mathrm{flood}}_i$ lies in the input rows ``prime_ids``; $h_{1,i}=-a s'_i+\lfloor r M_i\rceil+e_i$ lies in the rows ``target_basis``, where $r=\Delta_\mathrm{out}/\Delta_\mathrm{in}$ and ``target_scale`` is $\Delta_\mathrm{out}$. Both are coefficient-domain standard residues. ``mask_bits`` is the bound $b$ of the mask $M_i\in[-2^b,2^b)$.
    """

    kind: ClassVar[str] = "refresh_share"
    active: tuple[str, ...]
    nonce: int
    prime_ids: tuple[int, ...]
    target_basis: tuple[int, ...]
    target_scale: float
    mask_bits: int
    h0: torch.Tensor
    h1: torch.Tensor


_MESSAGE_TYPES[RelinearizationRound1.kind] = RelinearizationRound1  # type: ignore[assignment]


def encode(message: Message | RelinearizationRound1) -> bytes:
    """Encode a protocol message as bytes with :func:`fhelium.serialization.dump_tensors`."""

    tensors: dict[str, torch.Tensor] = {}
    metadata: dict[str, Any] = {"kind": message.kind}
    for item in fields(message):
        value = getattr(message, item.name)
        if isinstance(value, torch.Tensor):
            tensors[item.name] = value.contiguous()
        else:
            metadata[item.name] = (
                list(value) if isinstance(value, tuple) else value
            )
    return dump_tensors(tensors, metadata)


def decode(
    data: bytes, *, device: torch.device | str = "cpu"
) -> Message | RelinearizationRound1:
    """Decode bytes produced by :func:`encode`, placing tensors on ``device``."""

    tensors, metadata = load_tensors(data, device=device)
    metadata = dict(metadata)
    cls = _MESSAGE_TYPES[metadata.pop("kind")]
    for name in ("active", "prime_ids", "target_basis"):
        if name in metadata:
            metadata[name] = tuple(metadata[name])
    fields_: dict[str, Any] = {**metadata, **tensors}
    return cls(**fields_)


def check_shares(
    descriptor: Descriptor,
    shares: Sequence[Message],
    expected_type: type[Message],
    senders: Sequence[str],
) -> None:
    """Require one share of ``expected_type`` from each of ``senders`` for ``descriptor``."""

    for share in shares:
        if not isinstance(share, expected_type):
            raise TypeError(
                f"expected {expected_type.__name__}, got {type(share).__name__}"
            )
        if share.descriptor != descriptor.digest:
            raise ValueError(
                f"share from {share.sender!r} belongs to another protocol instance"
            )
    received = sorted(share.sender for share in shares)
    if received != sorted(senders):
        raise ValueError(
            f"shares come from {received}, expected one from each of {sorted(senders)}"
        )


def common_active(shares: Sequence[Any]) -> tuple[str, ...]:
    active = {share.active for share in shares}
    if len(active) != 1:
        raise ValueError("shares were produced for different online sets")
    return active.pop()


__all__ = [
    "Descriptor",
    "DecryptionShare",
    "GaloisKeyShare",
    "Message",
    "PublicKeyShare",
    "PublicKeySwitchShare",
    "RefreshShare",
    "RelinearizationRound1",
    "RelinearizationShare",
    "ThresholdShare",
    "check_shares",
    "common_active",
    "decode",
    "encode",
]
