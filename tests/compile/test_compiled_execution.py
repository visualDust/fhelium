"""Compiled execution follows data placement, residue widths, rounding rules and streams of Eager execution."""

from __future__ import annotations

import json

import pytest
import torch

from fhelium import Ring, assemble_chain
from fhelium import CkksParameters, Preset
from fhelium import compile as fc
from fhelium._mlir import ir
from fhelium.compile.mlir._ir import create_context
from fhelium.eager import Engine
from fhelium.values import RelinearizationKey, RotationKey

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _setup(device, *, rns_dtype=None, steps=(1,)):
    engine = Engine(
        Preset.slots8192_scale40_levels7, rng_seed=17, rns_dtype=rns_dtype
    )
    secret = engine.create_secret_key(device=device)
    public = engine.create_public_key(secret, device=device)
    keys = {
        step: engine.create_rotation_key(step, secret, device=device)
        for step in steps
    }
    keys["relinearization"] = engine.create_relinearization_key(
        secret, device=device
    )
    message = torch.linspace(-0.4, 0.4, engine.num_slots, dtype=torch.float64)
    x = engine.encrypt_message(message, public, device=device)
    return engine, keys, x


def _square_rotate(engine, keys, rounding="nearest"):
    def body(x):
        ntt = engine.coefficient_domain_to_ntt_domain(x)
        squared = engine.relinearize(
            engine.multiply(ntt, ntt),
            keys["relinearization"],
            rescale=True,
            moddown_rounding=rounding,
        )
        return engine.add(
            squared,
            engine.rotate_with_key(squared, keys[1], moddown_rounding=rounding),
        )

    return body


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda:0", marks=CUDA),
        pytest.param(
            "cuda:1",
            marks=pytest.mark.skipif(
                torch.cuda.device_count() < 2,
                reason="requires two CUDA devices",
            ),
        ),
    ],
)
def test_compiled_function_runs_where_its_arguments_are(device):
    engine, keys, x = _setup(device)
    body = _square_rotate(engine, keys)
    compiled = fc.compile(
        body,
        engine=engine,
        cache=False,
        requirement=fc.Requirement(numerics="bitwise"),
        on_miss="compile",
    )
    result = compiled(x)
    assert result.data.device == x.data.device
    assert torch.equal(result.data, body(x).data)


@CUDA
def test_transfers_inside_a_compiled_function_match_eager():
    engine, keys, x = _setup("cuda:0")
    gpu_body = _square_rotate(engine, keys)

    def body(value):
        host = gpu_body(value).cpu()
        pinned = engine.add(host, host).pin_memory()
        return pinned, pinned.to("cuda:0")

    compiled = fc.compile(
        body,
        engine=engine,
        cache=False,
        requirement=fc.Requirement(numerics="bitwise"),
        on_miss="compile",
    )
    expected = body(x)
    for _ in range(2):
        host, device = compiled(x)
        assert host.data.device.type == "cpu" and host.data.is_pinned()
        assert device.data.device == x.data.device
        assert torch.equal(host.data, expected[0].data)
        assert torch.equal(device.data.cpu(), expected[1].data.cpu())


@pytest.mark.parametrize("rns_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=CUDA)])
def test_compiled_residue_widths_match_eager(device, rns_dtype):
    engine, keys, x = _setup(device, rns_dtype=rns_dtype)
    assert x.data.dtype == rns_dtype
    body = _square_rotate(engine, keys)
    compiled = fc.compile(
        body,
        engine=engine,
        cache=False,
        requirement=fc.Requirement(numerics="bitwise"),
        on_miss="compile",
    )
    assert torch.equal(compiled(x).data, body(x).data)


@pytest.mark.parametrize("rounding", ["nearest", "floor"])
def test_compiled_key_switches_keep_the_requested_moddown_rounding(rounding):
    engine, keys, x = _setup("cpu")
    body = _square_rotate(engine, keys, rounding)
    compiled = fc.compile(
        body,
        engine=engine,
        cache=False,
        requirement=fc.Requirement(numerics="bitwise"),
        on_miss="compile",
    )
    assert torch.equal(compiled(x).data, body(x).data)


def test_captured_module_text_parses_back():
    engine, keys, x = _setup("cpu")
    captured = fc.capture(_square_rotate(engine, keys), engine, (x,))
    text = str(captured.module)
    with create_context():
        assert str(ir.Module.parse(text)) == text


@CUDA
def test_compiled_call_on_a_side_stream_matches_eager():
    engine, keys, x = _setup("cuda:0")
    body = _square_rotate(engine, keys)
    expected = body(x)
    compiled = fc.compile(
        body,
        engine=engine,
        cache=False,
        graph="auto",
        requirement=fc.Requirement(numerics="bitwise"),
        on_miss="compile",
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        results = [compiled(x) for _ in range(4)]
    torch.cuda.current_stream().wait_stream(stream)
    assert all(torch.equal(result.data, expected.data) for result in results)


def _keyed(engine):
    def body(x, keys):
        ntt = engine.coefficient_domain_to_ntt_domain(x)
        squared = engine.relinearize(
            engine.multiply(ntt, ntt), keys["relinearization"], rescale=True
        )
        return engine.add(squared, engine.rotate_with_key(squared, keys[1]))

    return body


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=CUDA)])
def test_declared_keys_compile_without_key_data(device, tmp_path):
    engine, keys, x = _setup(device)
    declared = {
        1: engine.declare_key(RotationKey, rotation_step=1),
        "relinearization": engine.declare_key(RelinearizationKey),
    }
    assert all(key.data.device.type == "meta" for key in declared.values())
    body = _keyed(engine)
    expected = body(x, keys)
    compiled = fc.compile(
        body,
        engine=engine,
        cache=False,
        requirement=fc.Requirement(numerics="bitwise"),
        on_miss="compile",
    )
    path = tmp_path / "keyed.fhelium"
    fc.export(compiled, path, signatures={"call0": (x, declared)})
    loaded = fc.load(path, keys=[keys[1], keys["relinearization"]])
    assert torch.equal(loaded(x, keys).data, expected.data)
    compiled.prepare(x, declared)
    assert torch.equal(compiled(x, keys).data, expected.data)
    assert len(compiled.specializations) == 1
    with pytest.raises(ValueError, match="declared keys"):
        compiled(x, declared)


def _masked(engine):
    def body(x, mask):
        plain = engine.prepare_plaintext_for_multiplication(
            engine.encode(mask, basis=x.prime_ids, device=mask.device)
        )
        product = engine.multiply_plaintext(
            engine.coefficient_domain_to_ntt_domain(x), plain
        )
        return engine.rescale(engine.ntt_domain_to_coefficient_domain(product))

    return body


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=CUDA)])
def test_exported_tensor_arguments_are_encoded_per_call(device, tmp_path):
    from fhelium.backend.runner import LoadedArtifact

    engine, _, x = _setup(device)

    def mask(seed):
        generator = torch.Generator().manual_seed(seed)
        values = torch.rand(engine.num_slots, generator=generator) > 0.5
        return values.to(torch.float64).to(device)

    path = tmp_path / "masked.fhelium"
    fc.export(
        fc.compile(
            _masked(engine), engine=engine, cache=False, on_miss="compile"
        ),
        path,
        signatures={"call0": (x, mask(0))},
    )
    # Encoding draws from the stream that Engine(rng_seed=99) starts on the device.
    loaded = fc.load(path, seed=99)
    reference = _masked(Engine(Preset.slots8192_scale40_levels7, rng_seed=99))
    first = mask(1)
    result = loaded(x, first)
    assert torch.equal(result.data, reference(x, first).data)
    assert torch.equal(loaded(x, first).data, result.data)
    first.neg_()
    second = mask(2)
    for value in (first, second):
        assert torch.equal(loaded(x, value).data, reference(x, value).data)

    # The native Artifact interface that C++ callers use.
    artifact = LoadedArtifact(str(path), x.data.device).artifact
    artifact.seed_rounding(99)
    artifact.prepare()
    (signature,) = json.loads(artifact.manifest())["signatures"]
    reference = _masked(Engine(Preset.slots8192_scale40_levels7, rng_seed=99))
    artifact.refresh(signature["prepare"], [second])
    runner = artifact.runner(signature["entry"], None, "off", False)
    (data,) = runner.run([x.data], [], [])
    assert torch.equal(data, reference(x, second).data)


@pytest.mark.parametrize("restoring", [False, True])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=CUDA)])
def test_rescaling_rotation_sums_match_eager(device, restoring):
    parameters = assemble_chain(
        ring=Ring(logN=8, enforce_security_budget=False),
        rescales=(40,) * 7,
        terminal=40,
        auxiliary=(1, 60),
        scale=2.0**40,
        prime_logN=14,
    )
    start = int(restoring)
    if restoring:
        # Rescaling from consumed_levels 1 drops primes 0 and 1 and restores prime 6.
        fields = parameters.dumps()
        fields["q_bases"] = [
            list(range(8)),
            list(range(6)),
            list(range(2, 7)),
            *(list(range(d, 8)) for d in range(3, 8)),
        ]
        parameters = CkksParameters.parse(fields)
    engine = Engine(
        parameters, rng_seed=137, allow_automatic_key_generation=False
    )
    secret = engine.create_secret_key(device=device)
    public = engine.create_public_key(secret, device=device)
    keys = [
        engine.create_rotation_key(step, secret, device=device)
        for step in (1, -3)
    ]
    message = torch.linspace(
        -0.02,
        0.03,
        parameters.ring.num_slots,
        dtype=torch.float64,
        device=device,
    )
    identity = engine.prepare_plaintext_for_multiplication(
        engine.encode(
            torch.ones_like(message),
            basis=engine.parameters.chain[-1 - (start)],
            scale=float(
                parameters.rescale_divisor(parameters.chain[-1 - (start)])
            ),
            device=device,
        )
    )
    high = engine.ntt_domain_to_coefficient_domain(
        engine.multiply_plaintext(
            engine.coefficient_domain_to_ntt_domain(
                engine.encrypt_message(
                    message,
                    public,
                    basis=engine.parameters.chain[-1 - (start)],
                    device=device,
                )
            ),
            identity,
        )
    )

    def aggregate(x):
        return engine.sum_rotations(
            ((x, keys[0]), (x, keys[1]), (x, None)), rescale=True
        )

    def whole(signature):
        return fc.Pipeline(
            tuple(
                "func.func(fhelium-lower-ckks-to-rns{key-switches=false})"
                if "lower-ckks-to-rns" in p
                else p
                for p in fc.default_lowering(signature).passes
            )
        )

    eager = aggregate(high)
    expected = message + torch.roll(message, 1) + torch.roll(message, -3)
    assert (
        len(engine.parameters.chain)
        - 1
        - engine.parameters.chain.level(eager.prime_ids)
    ) == start + 1
    assert eager.prime_ids == tuple(parameters.chain[-1 - (start + 1)])
    torch.testing.assert_close(
        engine.decrypt_message(eager, secret).real, expected, rtol=0, atol=1e-5
    )
    for lowering in (None, whole):
        compiled = fc.compile(
            aggregate,
            engine=engine,
            lowering=lowering,
            cache=False,
            requirement=fc.Requirement(numerics="bitwise"),
            on_miss="compile",
        )
        result = compiled(high)
        assert (
            (
                len(engine.parameters.chain)
                - 1
                - engine.parameters.chain.level(result.prime_ids)
            ),
            result.scale,
            result.prime_ids,
        ) == (
            (
                len(engine.parameters.chain)
                - 1
                - engine.parameters.chain.level(eager.prime_ids)
            ),
            eager.scale,
            eager.prime_ids,
        )
        assert torch.equal(result.data, eager.data)
