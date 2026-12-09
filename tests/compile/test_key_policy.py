"""Selected key declarations can be provisioned and linked without compiler key generation."""

from typing import cast

import pytest
import torch

from fhelium import CkksParameters, Preset, Ring, compile as fc
from fhelium.eager import Engine
from fhelium.values import RotationKey


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_selected_key_layout_is_provisioned_by_the_application():
    engine = Engine(
        Preset.slots32768_scale40_levels29_boot13,
        allow_automatic_key_generation=True,
    )
    secret = engine.create_secret_key(device="cuda:0")
    public = engine.create_public_key(secret)
    consumed_levels = len(engine.parameters.chain) - 1
    message = torch.linspace(
        -0.2, 0.2, engine.num_slots, dtype=torch.float64, device="cuda:0"
    )
    x = engine.encrypt_message(
        message, public, basis=engine.parameters.chain[-1 - (consumed_levels)]
    )
    default = engine.declare_key(
        RotationKey,
        rotation_step=1,
        source_basis=engine.parameters.chain[-1 - (consumed_levels)],
        p_prime_ids=engine.parameters.spare_prime_ids,
    )

    compiled = fc.compile(
        lambda value: value.roll(1) + value.roll(2),
        engine=engine,
        cache=False,
        on_miss="compile",
    )
    requirements = compiled.required_keys(x)
    assert not tuple(engine.keys)
    assert requirements.rotations == {
        1: frozenset({engine.parameters.chain[-1 - (consumed_levels)]}),
        2: frozenset({engine.parameters.chain[-1 - (consumed_levels)]}),
    }
    assert requirements.layouts
    layout = requirements.layouts[0]
    assert len(layout.prime_ids) < len(default.prime_ids)
    keys = engine.create_keys(requirements, secret, device="cuda:0")
    assert len(tuple(keys)) == 2
    key = cast(RotationKey, next(iter(keys)))
    assert (key.prime_ids, key.digit_prime_ids) == (
        layout.prime_ids,
        layout.digit_prime_ids,
    )
    engine.keys.update(keys)
    assert compiled.required_keys(x) == requirements
    output = compiled(x)
    decoded = engine.decrypt_message(x, secret)
    expected = torch.roll(decoded, 1) + torch.roll(decoded, 2)
    assert (
        engine.decrypt_message(output, secret) - expected
    ).abs().max().item() < 1e-5

    from fhelium.compile.mlir._key_policy import check_key_layouts

    specialization = compiled.specializations[0]
    assert specialization.compiled is not None
    materials = dict(specialization.materials)
    symbol = next(
        symbol
        for symbol, material in materials.items()
        if isinstance(material, RotationKey) and material.rotation_step == 1
    )
    materials[symbol] = default
    with pytest.raises(ValueError, match="declared prime rows"):
        check_key_layouts(specialization.compiled.captured, materials)

    # Bitwise implementation selection uses the supplied key layout.
    unchanged = fc.compile(
        lambda value: engine.rotate_with_key(value, key),
        engine=engine,
        requirement=fc.Requirement(numerics="bitwise"),
        cache=False,
        on_miss="compile",
    )
    result = unchanged(x)
    eager = engine.rotate_with_key(x, key)
    assert torch.equal(result.data, eager.data)
    unchanged_program = unchanged.specializations[0].compiled
    assert unchanged_program is not None
    assert "fhelium.strategy.key_decisions" not in str(
        unchanged_program.captured.module
    )

    # The inventory prefers its default layout; removing that key invalidates selection.
    wider = engine.create_rotation_key(
        1,
        secret,
        source_basis=engine.parameters.chain[-1 - (consumed_levels)],
        p_prime_ids=engine.parameters.spare_prime_ids,
    )
    engine.keys.add(wider)
    assert torch.equal(
        engine.rotate_by_step(x, 1).data, engine.rotate_with_key(x, key).data
    )
    engine.keys.retain((wider,))
    assert torch.equal(
        engine.rotate_by_step(x, 1).data, engine.rotate_with_key(x, wider).data
    )


def _cpu_engine():
    preset = CkksParameters.parse(Preset.slots8192_scale40_levels7)
    parameters = CkksParameters(
        ring=Ring(logN=8, enforce_security_budget=False),
        primes=preset.primes,
        chain=preset.chain,
    )
    return Engine(parameters)


def test_explicit_switch_keys_preserve_both_destination_secrets(
    platform_fixture,
):
    engine = _cpu_engine()
    source, first_destination, second_destination = (
        engine.create_secret_key() for _ in range(3)
    )
    consumed_levels = len(engine.parameters.chain) - 1
    x = engine.encrypt_message(
        torch.linspace(-0.2, 0.2, engine.num_slots),
        engine.create_public_key(source),
        basis=engine.parameters.chain[-1 - (consumed_levels)],
    )
    p = tuple(
        range(len(engine.parameters.chain[-1]), len(engine.parameters.primes))
    )
    first = engine.create_key_switch_key(
        source,
        first_destination,
        source_basis=engine.parameters.chain[-1 - (consumed_levels)],
        p_prime_ids=p,
    )
    second = engine.create_key_switch_key(
        source,
        second_destination,
        source_basis=engine.parameters.chain[-1 - (consumed_levels)],
        p_prime_ids=p,
    )
    engine.keys.update((first, second))
    compiled = fc.compile(
        lambda value, supplied: (
            engine.switch_key(value, first),
            engine.switch_key(value, supplied),
        ),
        engine=engine,
        target=platform_fixture("rtx-a6000").view("gpu0"),
        lowering=fc.Pipeline(()),
        cache=False,
        on_miss="compile",
    )
    assert compiled.required_keys(x, second).layouts == ()
    outputs = compiled(x, second)
    expected = engine.decrypt_message(x, source)
    assert not torch.equal(outputs[0].data, outputs[1].data)
    for output, destination in zip(
        outputs, (first_destination, second_destination), strict=True
    ):
        assert (
            engine.decrypt_message(output, destination) - expected
        ).abs().max().item() < 1e-5


def test_aggregate_required_keys_declares_without_generating(
    platform_fixture, monkeypatch
):
    from fhelium.algorithms import linear

    engine = _cpu_engine()
    x = engine.encrypt_message(
        torch.zeros(engine.num_slots), basis=engine.parameters.chain[-1]
    )
    transform = linear.LinearTransform(
        {i: torch.ones(engine.num_slots) * 0.1 for i in range(8)},
        slots=engine.num_slots,
    )
    plan = linear.BsgsPlan(baby_step=2)

    def unexpected_generation(*args, **kwargs):
        pytest.fail("required_keys generated evaluation-key data")

    monkeypatch.setattr(engine, "create_keys", unexpected_generation)
    monkeypatch.setattr(engine, "create_rotation_key", unexpected_generation)
    compiled = fc.compile(
        lambda value: linear.apply(engine, value, transform, plan=plan),
        engine=engine,
        target=platform_fixture("rtx-a6000").view("gpu0"),
        lowering=fc.Pipeline(()),
        cache=False,
        on_miss="compile",
    )
    needs = compiled.required_keys(x)
    assert needs.rotations and needs.layouts
    assert not tuple(engine.keys)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_default_bounded_call_provisions_the_selected_layout():
    engine = Engine(Preset.slots32768_scale40_levels29_boot13, rng_seed=19)
    message = torch.linspace(-0.2, 0.2, engine.num_slots, device="cuda:0")
    x = engine.encrypt_message(message, basis=engine.parameters.chain[-30])
    compiled = fc.compile(
        lambda value: value.roll(1),
        engine=engine,
        cache=False,
        on_miss="compile",
    )
    result = compiled(x)
    (selected,) = tuple(engine.keys)
    key = cast(RotationKey, selected)
    (layout,) = compiled.required_keys(x).layouts
    assert (key.prime_ids, key.digit_prime_ids) == (
        layout.prime_ids,
        layout.digit_prime_ids,
    )
    assert torch.equal(result.data, engine.rotate_with_key(x, key).data)


def test_preprovisioned_keys_compile_with_automatic_generation_disabled(
    platform_fixture,
):
    engine = _cpu_engine()
    engine.allow_automatic_key_generation = False
    secret = engine.create_secret_key()
    engine.set_secret_key(secret)
    key = engine.create_rotation_key(1, secret)
    engine.keys.add(key)
    message = torch.linspace(-0.2, 0.2, engine.num_slots)
    x = engine.encrypt_message(
        message,
        engine.create_public_key(secret),
        basis=engine.parameters.chain[0],
    )

    compiled = fc.compile(
        lambda value: value.roll(1),
        engine=engine,
        target=platform_fixture("rtx-a6000").view("gpu0"),
        lowering=fc.Pipeline(()),
        cache=False,
        on_miss="compile",
    )
    result = compiled(x)
    assert compiled.required_keys(x).layouts == ()
    assert any(
        value is key for value in compiled.specializations[0].materials.values()
    )
    expected = torch.roll(engine.decrypt_message(x, secret), 1)
    assert (
        engine.decrypt_message(result, secret) - expected
    ).abs().max().item() < 1e-5

    engine.allow_automatic_key_generation = True
    generated = compiled(x)
    assert len(compiled.specializations) == 2
    assert compiled.required_keys(x).layouts
    assert (
        engine.decrypt_message(generated, secret) - expected
    ).abs().max().item() < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_rotation_cost_keeps_operation_work_on_disk(
    platform_fixture, tmp_path, monkeypatch
):
    from fhelium.compile.mlir._provider import rotation_cost

    monkeypatch.setattr("fhelium.compile.cost.cost_directory", lambda: tmp_path)
    engine = _cpu_engine()
    key = engine.declare_key(
        RotationKey, rotation_step=1, source_basis=engine.parameters.chain[0]
    )
    arguments = dict(
        basis=engine.parameters.chain[0],
        key=key,
        batch_shape=(),
        output_domain="coefficient",
    )
    target = platform_fixture("rtx-a6000").view("gpu0")
    device = torch.device("cuda:0")
    one = rotation_cost(engine, device, target, count=1, **arguments)
    three = rotation_cost(engine, device, target, count=3, **arguments)
    assert one is not None and three is not None
    assert 0 < one[0] < three[0]
    assert len(list(tmp_path.glob("work/*/*.work"))) == 2
    assert rotation_cost(engine, device, target, count=3, **arguments) == three
