"""Compiled callables match Eager across keys, layouts, modes, caches, artifacts and output lifetimes."""

from __future__ import annotations

import importlib
import logging
import subprocess
import sys
import textwrap
import weakref
from pathlib import Path
from collections.abc import Callable
from typing import Any

import pytest
import torch

from fhelium import Preset
from fhelium._mlir import ir
from fhelium import compile as fc
from fhelium.eager import Engine
from fhelium.values import RotationKey

DEVICE = "cuda:0"
_TESTS = Path(__file__).resolve().parents[1]


def _engine(device, seed=7):
    engine = Engine(Preset.slots8192_scale40_depth7, rng_seed=seed)
    secret = engine.create_secret_key(device=device)
    public = engine.create_public_key(secret, device=device)
    return engine, secret, public


@pytest.fixture(scope="module")
def setup():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    engine, secret, public = _engine(DEVICE)
    rotation = engine.create_rotation_key(1, secret, device=DEVICE)
    x = engine.encrypt_message(
        _message(engine, 1, DEVICE), public, device=DEVICE
    )
    return engine, secret, public, rotation, x


def _message(engine, seed, device=DEVICE):
    generator = torch.Generator().manual_seed(seed)
    message = torch.randn(
        engine.num_slots, generator=generator, dtype=torch.float64
    )
    return (0.1 * message).to(device)


def _plaintext(engine, values, depth, device=DEVICE):
    return engine.coefficient_domain_to_ntt_domain(
        engine.standard_residues_to_montgomery_residues(
            engine.integer_coefficients_to_rns(
                engine.encode(values, depth=depth, device=device)
            )
        )
    )


def _weighted(engine, rotation, x, plain):
    product = engine.multiply_plaintext(
        engine.coefficient_domain_to_ntt_domain(x), plain
    )
    rotated = engine.rotate_with_key(
        engine.ntt_domain_to_coefficient_domain(product), rotation
    )
    return engine.rescale_to_next_depth(
        engine.coefficient_domain_to_ntt_domain(rotated)
    )


def _tensor(value) -> torch.Tensor:
    assert value is not None
    return value


def _same(actual, expected):
    assert torch.equal(actual.data, expected.data)
    assert (actual.depth, actual.scale) == (expected.depth, expected.scale)


def _captures(compiled):
    (record,) = compiled.stats()["graphs"]
    return (record["capture_stats"] or {}).get("captures", 0)


@pytest.mark.parametrize("graph", [True, "auto"])
def test_alternating_key_arguments_are_read_in_place(setup, graph):
    engine, _, _, _, _ = setup
    secrets = [engine.create_secret_key(device=DEVICE) for _ in range(2)]
    keys = [engine.create_rotation_key(1, sk, device=DEVICE) for sk in secrets]
    inputs = [
        engine.encrypt_message(
            _message(engine, 2),
            engine.create_public_key(sk, device=DEVICE),
            device=DEVICE,
        )
        for sk in secrets
    ]

    def rotate_twice(value, key):
        rotated = engine.rotate_with_key(value, key)
        return engine.add(rotated, engine.rotate_with_key(rotated, key))

    expected = [rotate_twice(inputs[i], keys[i]) for i in range(2)]
    compiled = fc.compile(rotate_twice, cache=False, graph=graph)
    for step in range(6):
        _same(compiled(inputs[step % 2], keys[step % 2]), expected[step % 2])
    assert len(compiled.specializations) == 1
    assert _captures(compiled) <= 2


@pytest.mark.parametrize("device", ["cpu", DEVICE])
def test_loaded_artifact_accepts_new_weights_and_keys(device, tmp_path):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    engine, secret, public = _engine(device)
    placeholder = engine.create_rotation_key(1, secret, device=device)
    x = engine.encrypt_message(
        _message(engine, 1, device), public, device=device
    )
    plain = _plaintext(engine, _message(engine, 3, device), x.depth, device)

    def layer(value):
        return _weighted(engine, placeholder, value, plain)

    path = tmp_path / "layer.fhelium"
    fc.export(fc.compile(layer, cache=False), path, signatures=[(x,)])
    loaded = fc.load(path, keys=[placeholder], device=device, graph="auto")
    (weight,) = [m for m in loaded.materials.values() if m.kind == "weights"]

    # The client holds another secret; the server swaps in its key and a new weight.
    other = engine.create_secret_key(device=device)
    key = engine.create_rotation_key(1, other, device=device)
    value = engine.encrypt_message(
        _message(engine, 4, device),
        engine.create_public_key(other, device=device),
        device=device,
    )
    replaced = _plaintext(engine, _message(engine, 5, device), x.depth, device)
    loaded.material(weight.symbol).copy_(_tensor(replaced.data))
    assert loaded.bind_key(key)
    expected = _weighted(engine, key, value, replaced)
    for _ in range(3):
        _same(loaded(value), expected)


def _cache_source(root: Path) -> Path:
    module = root / "cached_functions.py"
    module.write_text(
        textwrap.dedent(
            f"""
            import sys
            sys.path.insert(0, {str(_TESTS)!r})
            import conftest  # noqa: F401
            import torch
            from fhelium import Preset
            from fhelium.eager import Engine

            engine = Engine(Preset.slots8192_scale40_depth7, rng_seed=11)
            secret = engine.create_secret_key(device="cuda:0")
            public = engine.create_public_key(secret, device="cuda:0")
            x = engine.encrypt_message(
                torch.linspace(-0.1, 0.1, engine.num_slots, dtype=torch.float64),
                public,
                device="cuda:0",
            )
            steps = 2
            unrelated = 1


            def total(*values):
                result = values[0]
                for _ in range(steps):
                    result = engine.add(result, engine.add(*values))
                return result


            def expected(steps=steps):
                result = x
                for _ in range(steps):
                    result = engine.add(result, engine.add(x, x))
                return result
            """
        )
    )
    return module


def test_source_cache_identity(setup, tmp_path):
    _cache_source(tmp_path)
    sys.path.insert(0, str(tmp_path))
    try:
        m: Any = importlib.import_module("cached_functions")
    finally:
        sys.path.remove(str(tmp_path))
    cache = tmp_path / "cache"

    def run(expected_steps):
        total: Callable[..., Any] = m.total
        compiled = fc.compile(total, cache=cache)
        _same(compiled(m.x, m.x), m.expected(expected_steps))
        (specialization,) = compiled.specializations
        return specialization.path, compiled.stats()["cache"]

    # Starred unpacking stays within the source subset.
    assert run(2) == ("compiled", {})
    assert run(2) == ("source", {})
    m.unrelated = 5
    assert run(2)[0] == "source"
    m.steps = 3
    assert run(3)[0] == "compiled"
    m.steps = 2

    # A source outside the subset is found by its captured module.
    def nested(value):
        def double(item):
            return m.engine.add(item, item)

        return double(value)

    for path in ("compiled", "trace"):
        compiled = fc.compile(nested, engine=m.engine, cache=cache)
        _same(compiled(m.x), m.engine.add(m.x, m.x))
        assert compiled.specializations[0].path == path

    # Another process finds the entries by source.
    script = tmp_path / "second.py"
    script.write_text(
        textwrap.dedent(
            f"""
            import sys
            sys.path.insert(0, {str(tmp_path)!r})
            import torch
            import cached_functions as m
            from fhelium import compile as fc

            compiled = fc.compile(m.total, cache={str(cache)!r})
            result = compiled(m.x, m.x)
            assert torch.equal(result.data, m.expected().data)
            print(compiled.specializations[0].path)
            """
        )
    )
    second = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert second.stdout.split()[-1] == "source"

    # Corrupted entries are misses.
    for entry in cache.rglob("*.fhelium"):
        entry.write_bytes(b"corrupt")
    assert run(2)[0] == "compiled"


def test_value_state_changes_select_specializations(setup):
    engine, _, _, rotation, x = setup
    plain = _plaintext(engine, _message(engine, 6), x.depth)
    deeper = _weighted(engine, rotation, x, plain)

    def double(value):
        return engine.add(value, value)

    compiled = fc.compile(double, cache=False)
    for value in (x, deeper, x, deeper):
        _same(compiled(value), double(value))
    assert len(compiled.specializations) == 2


@pytest.mark.parametrize("graph", [True, "auto"])
def test_kept_results_survive_later_calls(setup, graph):
    engine, _, public, rotation, x = setup
    other = engine.encrypt_message(_message(engine, 7), public, device=DEVICE)

    def rotate(value):
        return engine.rotate_with_key(value, rotation)

    compiled = fc.compile(rotate, cache=False, graph=graph)
    kept = [compiled(value) for value in (x, other, x, other, x, other)]
    for index, result in enumerate(kept):
        _same(result, rotate((x, other)[index % 2]))


def test_repeated_returned_arithmetic_has_independent_storage(setup):
    engine, _, _, _, x = setup

    def twice(value):
        return engine.add(value, value), engine.add(value, value)

    first, second = fc.compile(twice, cache=False)(x)
    expected = engine.add(x, x)
    _same(first, expected)
    assert (
        first.data.untyped_storage().data_ptr()
        != second.data.untyped_storage().data_ptr()
    )
    first.data.add_(1)
    _same(second, expected)


def test_modes_and_scalars_select_specializations(setup):
    engine, _, _, _, x = setup

    def repeat(value, count):
        results = []
        for _ in range(count):
            value = engine.add(value, value)
            results.append(value)
        return tuple(results)

    compiled = fc.compile(repeat, cache=False)
    for count in (1, 2, 1):
        actual = compiled(x, count)
        expected = repeat(x, count)
        assert len(actual) == count
        for item, reference in zip(actual, expected, strict=True):
            _same(item, reference)
    with torch.no_grad():
        (item,) = compiled(x, 1)
    _same(item, repeat(x, 1)[0])
    assert len(compiled.specializations) == 3


def test_clear_recaptures_changed_constants(setup):
    engine, _, _, _, x = setup
    count = [1]

    def repeat(value):
        for _ in range(count[0]):
            value = engine.add(value, value)
        return value

    compiled = fc.compile(repeat, cache=False)
    _same(compiled(x), repeat(x))
    count[0] = 2
    compiled.clear()
    _same(compiled(x), repeat(x))


def test_rebinding_releases_replaced_materials_without_collection(
    setup, monkeypatch
):
    import gc

    from fhelium.compile.mlir._prepare import Preparation

    engine, _, _, _, x = setup
    stream = engine._rng_for(DEVICE).seed
    start = stream.clone()
    prepared: list[weakref.ref] = []
    run = Preparation.run

    def observed(self, *args, **kwargs):
        fresh = run(self, *args, **kwargs)
        prepared.extend(weakref.ref(value) for value in fresh.values())
        return fresh

    monkeypatch.setattr(Preparation, "run", observed)

    def scale(value, weight):
        plain = engine.prepare_compressed_plaintext(
            weight, depth=value.depth, device=value.device
        )
        return engine.multiply_plaintext(
            engine.coefficient_domain_to_ntt_domain(value), plain
        )

    compiled = fc.compile(scale, cache=False)
    weight = _message(engine, 8)[:16]
    weights: list[weakref.ref] = []
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        for factor in (1.0, 0.5, 0.25, 0.125):
            replaced = weight * factor
            stream.copy_(start)
            actual = compiled(x, replaced)
            stream.copy_(start)
            _same(actual, scale(x, replaced))
            weights.append(weakref.ref(replaced))
            del replaced, actual
        (specialization,) = compiled.specializations
        bound = {id(value) for value in specialization.materials.values()}
        assert [ref() is None for ref in weights] == [True, True, True, False]
        assert prepared
        assert all(ref() is None or id(ref()) in bound for ref in prepared)
    finally:
        if was_enabled:
            gc.enable()


def test_gradient_inputs_and_chained_graph_callables(setup):
    engine, _, _, rotation, x = setup
    stream = engine._rng_for(DEVICE).seed
    start = stream.clone()
    weight = _message(engine, 9)[:16].clone().requires_grad_(True)

    def scale(value, weight):
        plain = engine.prepare_compressed_plaintext(
            weight, depth=value.depth, device=value.device
        )
        product = engine.multiply_plaintext(
            engine.coefficient_domain_to_ntt_domain(value), plain
        )
        return engine.ntt_domain_to_coefficient_domain(product)

    def rotate(value):
        return engine.rotate_with_key(value, rotation)

    first = fc.compile(scale, cache=False, graph=True)
    second = fc.compile(rotate, cache=False, graph=True)
    for _ in range(3):
        stream.copy_(start)
        actual = second(first(x, weight))
        stream.copy_(start)
        _same(actual, rotate(scale(x, weight)))


def test_compile_disable_runs_the_source(setup, monkeypatch):
    engine, _, _, _, x = setup

    def double(value):
        return engine.add(value, value)

    compiled = fc.compile(double, cache=False)
    monkeypatch.setenv("FHELIUM_COMPILE_DISABLE", "1")
    _same(compiled(x), double(x))
    assert compiled.specializations == ()


def test_compile_log_reports_cache_layer_and_categories(
    setup, tmp_path, monkeypatch
):
    engine, _, _, _, x = setup
    messages: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda record: messages.append(record.getMessage())
    logger = logging.getLogger("fhelium.compile")
    logger.addHandler(handler)
    monkeypatch.setenv("FHELIUM_LOG", "compile")

    def triple(value):
        return engine.add(engine.add(value, value), value)

    try:
        for _ in range(2):
            fc.compile(triple, engine=engine, cache=tmp_path)(x)
    finally:
        logger.removeHandler(handler)
    layers = [m.split("(cache ")[1].split(")")[0] for m in messages]
    assert layers[0].startswith("miss") and layers[1] in ("source", "trace")
    for name in ("compile", "data", "environment", "compute", "guard"):
        assert f" {name} " in messages[0]


def test_compile_threads_sizes_the_compilation_pool(monkeypatch):
    pytest.importorskip("triton")
    from fhelium.backend.triton import _warm

    monkeypatch.setenv("FHELIUM_COMPILE_THREADS", "3")
    _warm._executor.cache_clear()
    try:
        assert _warm._executor()._max_workers == 3
    finally:
        _warm._executor.cache_clear()


def test_operators_compile_to_eager_ciphertexts_and_report_keys():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from fhelium.values import EvaluationKeyRequirements

    engine = Engine(
        Preset.slots8192_scale40_depth7,
        rng_seed=11,
        allow_automatic_key_generation=False,
    )
    secret = engine.create_secret_key(device=DEVICE)
    engine.set_secret_key(secret)
    a = engine.encrypt_message(_message(engine, 2))
    b = engine.encrypt_message(_message(engine, 3))

    def model(x, y):
        product = x * y
        return product.roll(3) - x * 2 + (-y), (product * x).sum()

    compiled = fc.compile(model, cache=False)
    requirements = compiled.required_keys(a, b)
    slots = engine.num_slots
    steps = {3} | {
        RotationKey.normalize_step(1 << i, ring_dimension=engine.ring_dimension)
        for i in range(slots.bit_length() - 1)
    }
    assert requirements == EvaluationKeyRequirements(
        rotation_steps=frozenset(steps), requires_relinearization=True
    )
    engine.keys.update(engine.create_keys(requirements, device=DEVICE))
    for eager, result in zip(model(a, b), compiled(a, b), strict=True):
        assert (result.depth, result.scale) == (eager.depth, eager.scale)
        assert torch.equal(result.data, eager.data)

    # Key switches of placed operations lower to RNS operations.
    names = set()

    def visit(op):
        names.add(op.operation.name)
        return ir.WalkResult.ADVANCE

    (specialization,) = compiled.specializations
    specialization.compiled.captured.module.operation.walk(visit)
    assert not names & {"fhelium_ckks.rotate", "fhelium_ckks.relinearize"}
