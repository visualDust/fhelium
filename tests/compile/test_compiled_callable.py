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
from dataclasses import dataclass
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


def test_loaded_artifact_binds_keys_of_the_exported_layout(setup, tmp_path):
    engine, secret, public, *_ = setup
    exported = engine.create_rotation_key(1, secret, device=DEVICE)
    x = engine.encrypt_message(
        _message(engine, 1, DEVICE), public, depth=1, device=DEVICE
    )

    def rotate(value):
        return engine.rotate_with_key(value, exported)

    path = tmp_path / "rotate.fhelium"
    fc.export(fc.compile(rotate, cache=False), path, signatures=[(x,)])
    covering = engine.create_rotation_key(
        1, secret, source_depth=1, device=DEVICE
    )
    with pytest.raises(ValueError, match="prime_ids: exported"):
        fc.load(path, keys=[covering], device=DEVICE)
    loaded = fc.load(path, keys=[exported], device=DEVICE)
    shallow = engine.create_rotation_key(
        1, secret, source_depth=2, device=DEVICE
    )
    with pytest.raises(ValueError, match="prime_ids: exported"):
        loaded.bind_key(shallow)
    _same(loaded(x), rotate(x))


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


def test_specializations_release_argument_materials_without_collection(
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
        assert all(ref() is None for ref in weights)
        assert prepared
        assert all(ref() is None for ref in prepared)
    finally:
        if was_enabled:
            gc.enable()


def test_released_argument_materials_free_memory_and_rebind(setup):
    engine, _, _, rotation, x = setup
    compiled = fc.compile(
        lambda value, plain: _weighted(engine, rotation, value, plain),
        cache=False,
    )
    plain = _plaintext(engine, _message(engine, 3), x.depth)
    compiled(x, plain)
    torch.cuda.synchronize()
    held = torch.cuda.memory_allocated()
    size = plain.data.untyped_storage().nbytes()
    del plain
    assert torch.cuda.memory_allocated() <= held - size

    plain = _plaintext(engine, _message(engine, 4), x.depth)
    _same(compiled(x, plain), _weighted(engine, rotation, x, plain))
    (specialization,) = compiled.specializations
    assert specialization.rebinds == 1


@dataclass(frozen=True)
class _Gain:
    factor: int
    label: str


@dataclass(frozen=True)
class _Layer:
    index: int
    weight: Any
    gain: _Gain

    def __post_init__(self):
        _Layer.constructed += 1


_Layer.constructed = 0


def test_dataclass_arguments_key_only_read_fields(setup):
    engine, _, _, _, x = setup

    def layer_step(value, layer):
        weighted = engine.multiply_plaintext(
            engine.coefficient_domain_to_ntt_domain(value), layer.weight
        )
        return engine.multiply_integer_scalar(weighted, layer.gain.factor)

    def listed_step(value, layer):
        # A comprehension lies outside the cache's checked subset; the field
        # reads are still attribute chains.
        (weighted,) = [
            engine.multiply_plaintext(
                engine.coefficient_domain_to_ntt_domain(v), layer.weight
            )
            for v in (value,)
        ]
        return engine.multiply_integer_scalar(weighted, layer.gain.factor)

    def whole_step(value, layer):
        # Placing the argument in a container reads every field.
        (item,) = [layer]
        return layer_step(value, item)

    compiled = fc.compile(layer_step, cache=False)
    listed = fc.compile(listed_step, cache=False)
    fallback = fc.compile(whole_step, cache=False)
    layers = [
        _Layer(
            index,
            _plaintext(engine, _message(engine, 10 + index), x.depth),
            _Gain(factor, f"layer{index}"),
        )
        for index, factor in ((0, 2), (1, 2), (2, 3))
    ]
    constructed = _Layer.constructed
    for layer in layers:
        _same(compiled(x, layer), layer_step(x, layer))
        _same(listed(x, layer), layer_step(x, layer))
        fallback(x, layer)
    assert _Layer.constructed == constructed
    # Layers 0 and 1 differ in the unread index and label and in the
    # weight contents; layer 2 changes the read factor.
    first, second = compiled.specializations
    assert first.rebinds == 1
    assert len(listed.specializations) == 2
    assert len(fallback.specializations) == 3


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


def test_first_compiled_call_generates_missing_keys():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    engine = Engine(Preset.slots8192_scale40_depth7, rng_seed=12)
    a = engine.encrypt_message(_message(engine, 2))
    b = engine.encrypt_message(_message(engine, 3))

    def model(x, y):
        return (x * y).roll(3)

    result = fc.compile(model, cache=False)(a, b)

    assert len(engine.keys) == 2
    assert torch.equal(result.data, model(a, b).data)


def test_operators_compile_to_eager_ciphertexts_and_report_keys():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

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
    assert requirements.rotation_steps == steps
    assert requirements.relinearization and not requirements.conjugation
    # Each key is generated for the smallest depth at which the program uses
    # it, whose Q basis on this chain contains those of the later uses.
    keys = engine.create_keys(requirements, device=DEVICE)
    for key in keys:
        depths = (
            requirements.rotations[key.rotation_step]
            if isinstance(key, RotationKey)
            else requirements.relinearization
        )
        rows = tuple(i for digit in key.digit_prime_ids for i in digit)
        assert rows == engine.config.q_bases[min(depths)]
    assert requirements.rotations[3] == {0}
    assert all(
        depths == {1}
        for step, depths in requirements.rotations.items()
        if step != 3
    )
    engine.keys.update(keys)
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


def _coefficients(engine, rotation, value, plain):
    return engine.ntt_domain_to_coefficient_domain(
        _weighted(engine, rotation, value, plain)
    )


def _layers(engine, rotation, inline):
    @fc.compile(cache=False, inline=inline)
    def layer(value, plain):
        return _coefficients(engine, rotation, value, plain)

    @fc.compile(cache=False)
    def two_layers(value, first, second):
        return layer(layer(value, first), second)

    @fc.compile(cache=False)
    def one_layer(value, plain):
        return engine.add(layer(value, plain), layer(value, plain))

    return layer, two_layers, one_layer


def test_compiled_functions_share_a_called_specialization(setup, tmp_path):
    engine, _, _, rotation, x = setup
    weights = [
        _plaintext(engine, _message(engine, seed), x.depth + level)
        for seed, level in ((11, 0), (12, 1), (13, 0))
    ]
    once = _coefficients(engine, rotation, x, weights[0])
    expected_two = _coefficients(engine, rotation, once, weights[1])
    single = _coefficients(engine, rotation, x, weights[2])
    expected_one = engine.add(single, single)
    for inline, called in ((False, 2), (True, 0)):
        layer, two_layers, one_layer = _layers(engine, rotation, inline)
        for _ in range(2):
            _same(two_layers(x, weights[0], weights[1]), expected_two)
            _same(one_layer(x, weights[2]), expected_one)
        # One specialization per input depth, shared by both callers.
        assert len(layer.specializations) == called

    _, _, one_layer = _layers(engine, rotation, False)
    path = tmp_path / "outer.fhelium"
    fc.export(one_layer, path, signatures=[(x, weights[2])])
    loaded = fc.load(path, keys=[rotation], device=DEVICE)
    _same(loaded(x, weights[2]), expected_one)


def _batched_rows(engine, value, seed, groups=2, terms=3):
    generator = torch.Generator().manual_seed(seed)
    scale = (
        engine.config.scale_at(value.depth + 1)
        * float(engine.config.rescale_divisor(value.depth))
        / value.scale
    )
    return [
        engine.prepare_compressed_plaintext(
            0.01
            * torch.randn(
                terms, 256, generator=generator, dtype=torch.float64
            ).to(DEVICE),
            depth=value.depth,
            scale=scale,
            polynomial_domain="ntt",
            device=DEVICE,
        )
        for _ in range(groups)
    ]


def _terms(engine, public, seed, count=3):
    return [
        engine.coefficient_domain_to_ntt_domain(
            engine.encrypt_message(
                _message(engine, seed + t), public, device=DEVICE
            )
        )
        for t in range(count)
    ]


def test_batched_plaintext_rows_match_eager(setup):
    engine, _, public, _, _ = setup
    terms = _terms(engine, public, 20)
    rows = _batched_rows(engine, terms[0], 21)

    def products(values):
        return engine.sum_plaintext_product_groups(values, rows).unbind_batch()

    compiled = fc.compile(products, cache=False)
    for actual, expected in zip(compiled(terms), products(terms), strict=True):
        _same(actual, expected)


def test_unbound_batched_arguments_follow_each_call(setup):
    engine, _, public, _, _ = setup
    terms = _terms(engine, public, 30)
    sets = [_batched_rows(engine, terms[0], seed) for seed in (31, 32)]

    def products(values, rows):
        return engine.sum_plaintext_product_groups(
            values, [list(row.unbind_batch()) for row in rows]
        )

    compiled = fc.compile(products, cache=False)
    for index in (0, 1, 0):
        _same(compiled(terms, sets[index]), products(terms, sets[index]))
    assert len(compiled.specializations) == 1


def test_keys_that_do_not_cover_the_use_depth_are_rejected():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    engine = Engine(
        Preset.slots8192_scale40_depth7,
        rng_seed=12,
        allow_automatic_key_generation=False,
    )
    secret = engine.create_secret_key(device=DEVICE)
    engine.set_secret_key(secret)
    a = engine.encrypt_message(_message(engine, 2))
    key = engine.create_rotation_key(1, secret, source_depth=2, device=DEVICE)
    message = "rotation key for step 1 is used at depth 0"
    with pytest.raises(ValueError, match=message):
        engine.rotate_with_key(a, key)

    def rotate(x, k):
        return engine.rotate_with_key(x, k)

    with pytest.raises(ValueError, match=message):
        fc.compile(rotate, cache=False)(a, key)
