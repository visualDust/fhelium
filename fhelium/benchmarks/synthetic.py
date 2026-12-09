"""Deterministic synthetic inputs and device-placed engines for benchmark workloads."""

from __future__ import annotations

import torch

from fhelium.config import CkksParameters, Preset
from fhelium.eager import Engine


def ckks_engine(
    parameters: CkksParameters | Preset,
    *,
    device: torch.device | str,
    ntt_backend: str | None = None,
) -> Engine:
    """Create an Eager Engine whose secret key resides on ``device``; keys its operations generate reside on the operation device."""

    engine = Engine(parameters, ntt_backend=ntt_backend)
    engine.set_secret_key(engine.create_secret_key(device=device))
    return engine


def ckks_message(engine: Engine, *, phase: float = 0.0) -> torch.Tensor:
    """Create a real CPU message with magnitudes at most 0.02 in every CKKS slot."""

    slots = torch.linspace(
        -0.02,
        0.02,
        engine.num_slots,
        dtype=torch.float64,
    )
    return torch.sin(slots * 31.0 + phase) * 0.02
