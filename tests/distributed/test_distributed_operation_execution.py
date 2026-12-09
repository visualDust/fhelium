"""Ciphertext collectives in Eager and compiled execution across gloo ranks."""

from __future__ import annotations

import json
import multiprocessing as mp
from pathlib import Path
from typing import cast

import pytest
import torch

from fhelium import Ring, assemble_chain
from fhelium import Preset
from fhelium.backend.rns.context import RnsContext
from fhelium.config import CkksParameters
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
        parameters = CkksParameters.parse(Preset.slots8192_scale40_levels7)
        engine = Engine(parameters)
        source = torch.full(
            (2, len(parameters.chain[-1]), parameters.ring.N),
            rank + 1,
            dtype=RnsContext(parameters, device="cpu").dtype,
        )
        backing = torch.full(
            (2, len(parameters.chain[-1]) + 1, parameters.ring.N),
            -1,
            dtype=source.dtype,
        )
        view = backing[..., 1:, :]
        view.copy_(source)
        value = Ciphertext(
            data=view,
            scale=1.0,
            prime_ids=tuple(range(len(parameters.chain[-1]))),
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
    parameters = assemble_chain(
        ring=Ring(logN=8, enforce_security_budget=False),
        rescales=(40,) * 2,
        terminal=40,
        auxiliary=(1, 60),
        scale=2.0**40,
        prime_logN=14,
    )
    engine = Engine(parameters, rng_seed=761)
    secret = engine.create_secret_key(device="cpu")
    public = engine.create_public_key(secret, device="cpu")
    clear = torch.full(
        (parameters.ring.num_slots,), 0.01 * (rank + 1), dtype=torch.float64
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
    compiled = fc.compile(source, cache=False, graph=False, on_miss="compile")
    same = all(
        torch.equal(compiled(value).data, expected.data) for _ in range(2)
    )
    # A second callable loads the stored specialization of the subgroup
    # reduction and binds the recorded group.
    cache = Path(output_directory, f"cache-{rank}")
    stored = fc.compile(grouped, cache=cache, graph=False, on_miss="compile")
    loaded = fc.compile(grouped, cache=cache, graph=False, on_miss="compile")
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
            CkksParameters.parse(Preset.slots8192_scale30_levels9), rng_seed=5
        )
        secret = engine.create_secret_key(device="cpu")
        public = engine.create_public_key(secret, device="cpu")
        clear = torch.linspace(
            -0.5, 0.5, engine.parameters.ring.num_slots, dtype=torch.float64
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
            fc.compile(summed, cache=False, graph=False, on_miss="compile")(
                value
            ).data,
            expected.data,
        )
        compiled_dst = fc.compile(
            reduced, cache=False, graph=False, on_miss="compile"
        )(value)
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


def _compiled_transport_worker(
    rank: int, rendezvous: str, output_directory: str
) -> None:
    from fhelium import compile as fc
    from fhelium import distributed as fd

    torch.distributed.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2
    )
    try:
        parameters = assemble_chain(
            ring=Ring(logN=8, enforce_security_budget=False),
            rescales=(40,) * 2,
            terminal=40,
            auxiliary=(1, 60),
            scale=2.0**40,
            prime_logN=14,
        )
        engine = Engine(parameters)
        value = Ciphertext(
            data=torch.full(
                (2, len(parameters.chain[-1]), parameters.ring.N),
                rank + 1,
                dtype=engine.dtype,
            ),
            scale=1.0,
            prime_ids=tuple(range(len(parameters.chain[-1]))),
            polynomial_domain="coefficient",
            modulus_basis="Q",
            residue_representation="standard",
        )
        group = cast(
            torch.distributed.ProcessGroup, torch.distributed.new_group([0, 1])
        )

        def transport(current):
            broadcast = fd.broadcast_ciphertext(
                current if rank == 1 else None, src=1, group=group
            )
            gathered = fd.gather_ciphertexts(current, dst=1, group=group)
            return (
                broadcast,
                *fd.all_gather_ciphertexts(current, group=group),
                *(gathered or []),
            )

        compiled = fc.compile(
            transport,
            engine=engine,
            cache=False,
            graph=False,
            on_miss="compile",
        )
        matches = []
        for _ in range(2):
            expected = transport(value)
            actual = compiled(value)
            matches.append(
                all(
                    torch.equal(a.data, b.data)
                    and (
                        len(engine.parameters.chain)
                        - 1
                        - engine.parameters.chain.level(a.prime_ids)
                    )
                    == (
                        len(engine.parameters.chain)
                        - 1
                        - engine.parameters.chain.level(b.prime_ids)
                    )
                    and a.scale == b.scale
                    and a.prime_ids == b.prime_ids
                    for a, b in zip(actual, expected, strict=True)
                )
            )
            value.data.add_(3)
        Path(output_directory, f"transport-{rank}.json").write_text(
            json.dumps(matches)
        )
    finally:
        fd.shutdown()


def test_compiled_typed_transports_match_eager(tmp_path: Path) -> None:
    context = mp.get_context("spawn")
    processes = [
        context.Process(
            target=_compiled_transport_worker,
            args=(rank, str(tmp_path / "transport-rendezvous"), str(tmp_path)),
        )
        for rank in range(2)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=120)
        assert process.exitcode == 0
    for rank in range(2):
        assert json.loads(
            (tmp_path / f"transport-{rank}.json").read_text()
        ) == [True, True]


def _compiled_hierarchical_worker(
    rank: int, rendezvous: str, output_directory: str
) -> None:
    from fhelium import compile as fc
    from fhelium import distributed as fd

    torch.distributed.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=4
    )
    try:
        groups = {
            members: torch.distributed.new_group(list(members))
            for members in ((0, 1), (2, 3), (0, 2))
        }
        parameters = assemble_chain(
            ring=Ring(logN=8, enforce_security_budget=False),
            rescales=(40,) * 2,
            terminal=40,
            auxiliary=(1, 60),
            scale=2.0**40,
            prime_logN=14,
        )
        engine = Engine(parameters)
        value = Ciphertext(
            data=torch.full(
                (2, len(parameters.chain[-1]), parameters.ring.N),
                rank + 1,
                dtype=engine.dtype,
            ),
            scale=1.0,
            prime_ids=tuple(range(len(parameters.chain[-1]))),
            polynomial_domain="coefficient",
            modulus_basis="Q",
            residue_representation="standard",
        )

        def hierarchical(current):
            leader = rank // 2 * 2
            fd.reduce_ciphertext(
                current,
                dst=leader,
                engine=engine,
                group=groups[leader, leader + 1],
            )
            if rank == leader:
                fd.reduce_ciphertext(
                    current, dst=0, engine=engine, group=groups[0, 2]
                )
            return current

        compiled = fc.compile(
            hierarchical,
            engine=engine,
            cache=False,
            graph=False,
            on_miss="compile",
        )
        results = []
        for expected in (10, 22):
            output = compiled(value)
            if rank == 0:
                results.append(bool(torch.all(output.data == expected)))
            value.data.add_(3)
        if rank == 0:
            Path(output_directory, 'hierarchical.json').write_text(
                json.dumps(results)
            )
    finally:
        fd.shutdown()


def test_compiled_reductions_bind_each_subgroup(tmp_path: Path) -> None:
    context = mp.get_context("spawn")
    processes = [
        context.Process(
            target=_compiled_hierarchical_worker,
            args=(
                rank,
                str(tmp_path / 'hierarchical-rendezvous'),
                str(tmp_path),
            ),
        )
        for rank in range(4)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=120)
        assert process.exitcode == 0
    assert json.loads((tmp_path / 'hierarchical.json').read_text()) == [
        True,
        True,
    ]
