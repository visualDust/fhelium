"""Ciphertext collectives in Eager and compiled execution across gloo ranks."""

from __future__ import annotations

import json
import multiprocessing as mp
from pathlib import Path
from typing import cast

import pytest
import torch

from fhelium import Preset
from fhelium.backend.rns.context import RnsContext
from fhelium.config import CkksConfig
from fhelium.distributed import all_reduce_ciphertext, reduce_ciphertext
from fhelium.eager import Engine
from fhelium.values import Ciphertext


def _strided_reduction_worker(
    rank: int,
    world_size: int,
    rendezvous: str,
    output_directory: str,
) -> None:
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world_size,
    )
    try:
        config = CkksConfig.parse(Preset.slots8192_scale40_depth7)
        engine = Engine(config)
        source = torch.full(
            (2, config.num_q_primes, config.N),
            rank + 1,
            dtype=RnsContext(config, device="cpu").dtype,
        )
        backing = torch.full(
            (2, config.num_q_primes + 1, config.N), -1, dtype=source.dtype
        )
        view = backing[..., 1:, :]
        view.copy_(source)
        value = Ciphertext(
            data=view,
            depth=0,
            scale=1.0,
            prime_ids=tuple(range(config.num_q_primes)),
            polynomial_domain="coefficient",
            modulus_basis="Q",
            residue_representation="standard",
        )
        all_reduce_ciphertext(value, engine=engine)
        Path(output_directory, f"ckks-rank-{rank}.json").write_text(
            json.dumps(
                {
                    "rank": rank,
                    "in_place": value.data is view,
                    "all_three": bool(torch.all(view == 3)),
                    "backing_kept": bool(torch.all(backing[..., 0, :] == -1)),
                }
            ),
            encoding="utf-8",
        )
    finally:
        torch.distributed.destroy_process_group()


def test_ciphertext_all_reduce_updates_strided_eager_value(
    tmp_path: Path,
) -> None:
    rendezvous = tmp_path / "ckks-rendezvous"
    outputs = tmp_path / "ckks-outputs"
    outputs.mkdir()
    context = mp.get_context("spawn")
    processes = [
        context.Process(
            target=_strided_reduction_worker,
            args=(rank, 2, str(rendezvous), str(outputs)),
        )
        for rank in range(2)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=60)
        assert process.exitcode == 0

    assert [
        json.loads(
            (outputs / f"ckks-rank-{rank}.json").read_text(encoding="utf-8")
        )
        for rank in range(2)
    ] == [
        {
            "rank": rank,
            "in_place": True,
            "all_three": True,
            "backing_kept": True,
        }
        for rank in range(2)
    ]


def _compiled_reduction_worker(
    rank: int,
    world_size: int,
    rendezvous: str,
    output_directory: str,
) -> None:
    from fhelium import compile as fc
    from fhelium import distributed as fd

    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world_size,
    )
    config = CkksConfig.catalog_suffix_chain(
        logN=8,
        scale_bits=40,
        depth=2,
        p_count=1,
        catalog_logN=14,
        enforce_security_budget=False,
    )
    engine = Engine(config, rng_seed=761)
    secret = engine.create_secret_key(device="cpu")
    public = engine.create_public_key(secret, device="cpu")
    clear = torch.full(
        (config.num_slots,), 0.01 * (rank + 1), dtype=torch.float64
    )
    value = engine.encrypt_message(clear, public, device="cpu")
    group = cast(
        torch.distributed.ProcessGroup, torch.distributed.new_group([0, 1])
    )

    def source(current):
        doubled = engine.add(current, current)
        all_reduce_ciphertext(doubled, engine=engine)
        return doubled

    def grouped(current):
        doubled = engine.add(current, current)
        all_reduce_ciphertext(doubled, engine=engine, group=group)
        return doubled

    expected = source(value.clone())
    compiled = fc.compile(source, cache=False, graph=False)
    same = all(
        torch.equal(compiled(value).data, expected.data) for _ in range(2)
    )
    # A second callable loads the stored specialization of the subgroup
    # reduction and binds the recorded group.
    cache = Path(output_directory, f"cache-{rank}")
    stored = fc.compile(grouped, cache=cache, graph=False)
    loaded = fc.compile(grouped, cache=cache, graph=False)
    same = same and torch.equal(stored(value).data, expected.data)
    same = same and torch.equal(loaded(value).data, expected.data)
    path = cast(list[dict[str, object]], loaded.stats()["specializations"])[0][
        "path"
    ]
    # Shutdown releases the groups of live compiled callables, which bind the
    # new default group at their next execution.
    fd.shutdown()
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}-again",
        rank=rank,
        world_size=world_size,
    )
    try:
        same = same and torch.equal(compiled(value).data, expected.data)
        Path(output_directory, f"compiled-rank-{rank}.json").write_text(
            json.dumps({"rank": rank, "equal": same, "path": path}),
            encoding="utf-8",
        )
    finally:
        fd.shutdown()


def test_compiled_ciphertext_reduction_matches_eager(tmp_path: Path) -> None:
    rendezvous = tmp_path / "compiled-rendezvous"
    outputs = tmp_path / "compiled-outputs"
    outputs.mkdir()
    context = mp.get_context("spawn")
    processes = [
        context.Process(
            target=_compiled_reduction_worker,
            args=(rank, 2, str(rendezvous), str(outputs)),
        )
        for rank in range(2)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=120)
        assert process.exitcode == 0

    assert [
        json.loads(
            (outputs / f"compiled-rank-{rank}.json").read_text(encoding="utf-8")
        )
        for rank in range(2)
    ] == [
        {"rank": 0, "equal": True, "path": "trace"},
        {"rank": 1, "equal": True, "path": "trace"},
    ]


def _modular_reduction_worker(
    rank: int,
    world_size: int,
    rendezvous: str,
    output_directory: str,
) -> None:
    from fhelium import compile as fc

    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world_size,
    )
    try:
        # 30-bit primes with int32 residues: four ranks exceed the lazy-range
        # sum bound and five ranks exceed the reduced-range bound.
        engine = Engine(
            CkksConfig.parse(Preset.slots8192_scale30_depth9), rng_seed=5
        )
        secret = engine.create_secret_key(device="cpu")
        public = engine.create_public_key(secret, device="cpu")
        clear = torch.linspace(
            -0.5, 0.5, engine.config.num_slots, dtype=torch.float64
        )
        value = engine.encrypt_message(clear * (rank + 1), public, device="cpu")

        def summed(current):
            all_reduce_ciphertext(current, engine=engine)
            return current

        def reduced(current):
            reduce_ciphertext(current, dst=1, engine=engine)
            return current

        expected = summed(value.clone())
        expected_dst = reduced(value.clone())
        all_equal = torch.equal(
            fc.compile(summed, cache=False, graph=False)(value).data,
            expected.data,
        )
        compiled_dst = fc.compile(reduced, cache=False, graph=False)(value)
        dst_equal = rank != 1 or torch.equal(
            compiled_dst.data, expected_dst.data
        )
        Path(output_directory, f"rank-{rank}.json").write_text(
            json.dumps({"all": all_equal, "dst": dst_equal}), encoding="utf-8"
        )
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize("world_size", [4, 5])
def test_compiled_modular_reduction_matches_eager_beyond_sum_bounds(
    tmp_path: Path, world_size: int
) -> None:
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    context = mp.get_context("spawn")
    processes = [
        context.Process(
            target=_modular_reduction_worker,
            args=(rank, world_size, str(tmp_path / "rendezvous"), str(outputs)),
        )
        for rank in range(world_size)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=180)
        assert process.exitcode == 0
    assert [
        json.loads((outputs / f"rank-{rank}.json").read_text(encoding="utf-8"))
        for rank in range(world_size)
    ] == [{"all": True, "dst": True}] * world_size
