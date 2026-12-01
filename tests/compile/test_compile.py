"""Compiled callables reproduce Eager execution, rebind materials and round-trip through artifacts."""

from __future__ import annotations

import pytest
import torch

from fhelium import Preset
from fhelium import compile as fc
from fhelium.eager import Engine

DEVICE = "cuda:0"


@pytest.fixture(scope="module")
def setup():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    engine = Engine(Preset.slots8192_scale40_depth7, rng_seed=7)
    secret = engine.create_secret_key(device=DEVICE)
    public = engine.create_public_key(secret, device=DEVICE)
    rotation = engine.create_rotation_key(1, secret, device=DEVICE)
    x = engine.encrypt_message(_message(engine, 1), public, device=DEVICE)
    return engine, rotation, x


def _message(engine, seed):
    generator = torch.Generator().manual_seed(seed)
    message = torch.randn(
        engine.num_slots, generator=generator, dtype=torch.float64
    )
    return (0.1 * message).to(DEVICE)


def _plaintext(engine, values, depth):
    return engine.coefficient_domain_to_ntt_domain(
        engine.standard_residues_to_montgomery_residues(
            engine.integer_coefficients_to_rns(
                engine.encode(values, depth=depth, device=DEVICE)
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


class Layer:
    def __init__(self, engine, rotation, weight):
        self.engine, self.rotation, self.weight = engine, rotation, weight

    @fc.compile(cache=False)
    def activate(self, x):
        return self.engine.add(x, x)

    @fc.compile(cache=False)
    def forward(self, x, gain):
        plain = _plaintext(self.engine, self.weight * gain, x.depth)
        return self.activate(_weighted(self.engine, self.rotation, x, plain))


def _eager(layer, x, gain):
    engine = layer.engine
    y = _weighted(
        engine,
        layer.rotation,
        x,
        _plaintext(engine, layer.weight * gain, x.depth),
    )
    return engine.add(y, y)


def test_compiled_method_matches_eager_and_rebinds_in_place(setup):
    engine, rotation, x = setup
    layer = Layer(engine, rotation, _message(engine, 2))
    stream = engine._rng_for(DEVICE).seed
    start = stream.clone()

    def check(gain):
        stream.copy_(start)
        actual = layer.forward(x, gain)
        stream.copy_(start)
        expected = _eager(layer, x, gain)
        assert torch.equal(actual.data, expected.data)
        assert (actual.depth, actual.scale) == (expected.depth, expected.scale)

    for gain in (0.5, 0.5, 0.25, 0.5):
        check(gain)
    first, second = layer.forward.specializations
    assert first.path == "compiled"
    prepared = {
        symbol: value.data.data_ptr()
        for symbol, value in first.materials.items()
        if symbol.startswith("prepared_")
    }
    assert prepared
    layer.weight = _message(engine, 3)
    for _ in range(3):
        check(0.5)
    assert len(layer.forward.specializations) == 2
    assert (first.rebinds, first.refreshes) == (1, 1)
    # Prepared results are written into the storage the schedule reads.
    assert prepared == {
        symbol: first.materials[symbol].data.data_ptr() for symbol in prepared
    }
    layer.weight.mul_(2.0)
    check(0.5)
    assert first.refreshes == 2
    # The called method is compiled once for its single input state.
    assert len(layer.activate.specializations) == 1


def test_on_miss_error_requires_prepare(setup):
    engine, rotation, x = setup

    def double(value):
        return engine.add(value, value)

    compiled = fc.compile(double, on_miss="error", cache=False, graph=False)
    with pytest.raises(fc.SpecializationMiss):
        compiled(x)
    compiled.prepare(x)
    assert torch.equal(compiled(x).data, double(x).data)


def test_lowering_without_fusion_matches_default(setup):
    engine, rotation, x = setup
    plain = _plaintext(engine, _message(engine, 6), x.depth)

    def source(value):
        return _weighted(engine, rotation, value, plain)

    def unfused(signature):
        default = fc.default_lowering(signature).passes
        return fc.Pipeline(
            tuple(p for p in default if p != "func.func(fhelium-fuse-rns)")
        )

    results, modules = [], []
    for lowering in (None, unfused):
        compiled = fc.compile(source, lowering=lowering, cache=False)
        results.append(compiled(x).data)
        (specialization,) = compiled.specializations
        assert specialization.compiled is not None
        modules.append(str(specialization.compiled.captured.module))
    assert torch.equal(*results)
    assert "fhelium_rns.fused" in modules[0]
    assert "fhelium_rns.fused" not in modules[1]


def test_profiled_generated_kernels_resolve_to_source_members(setup, tmp_path):
    engine, rotation, x = setup
    plain = _plaintext(engine, _message(engine, 6), x.depth)

    def source(value):
        return _weighted(engine, rotation, value, plain)

    tables = []
    for _ in range(2):
        compiled = fc.compile(source, cache=tmp_path, graph=False)
        compiled(x)
        (specialization,) = compiled.specializations
        activities = [torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=activities) as profile:
            compiled(x)
            torch.cuda.synchronize(DEVICE)
        names = {
            event.name
            for event in profile.events()
            if event.device_type == torch.autograd.DeviceType.CUDA
            and event.name.startswith(("fhelium_fused_", "fhelium_endpoint_"))
        }
        assert names
        provenance = specialization.kernel_provenance
        for name in names:
            uses = provenance["kernels"][name]
            assert uses
            for use in uses:
                entry = provenance["entries"][use["entry"]]
                assert entry["op"] == "fhelium_rns.fused"
                assert entry["members"]
                assert all(
                    member["op"].startswith(("fhelium_rns.", "fhelium_ntt."))
                    for member in entry["members"]
                )
        tables.append(provenance)
    assert specialization.path in ("source", "trace")
    assert tables[0] == tables[1]


def test_exported_function_binds_keys_and_argument_materials(setup, tmp_path):
    engine, rotation, x = setup

    def source(value, plain):
        return _weighted(engine, rotation, value, plain)

    plains = [
        _plaintext(engine, _message(engine, seed), x.depth) for seed in (4, 5)
    ]
    compiled = fc.compile(source, cache=False)
    expected = [compiled(x, plain) for plain in plains]
    path = tmp_path / "weighted.fhelium"
    fc.export(compiled, path, signatures=[(x, plains[0])])
    with pytest.raises(ValueError, match="No supplied key"):
        fc.load(path)
    for graph in (False, "auto"):
        loaded = fc.load(path, keys=[rotation], graph=graph)
        (key,) = [m for m in loaded.materials.values() if m.kind == "keys"]
        assert (
            key.binding == "caller" and key.role == "RotationKey" and key.bound
        )
        assert loaded.bind_key(rotation) == (key.symbol,)
        for _ in range(2):
            for plain, result in zip(plains, expected, strict=True):
                actual = loaded(x, plain)
                assert torch.equal(actual.data, result.data)
                assert (actual.depth, actual.scale) == (
                    result.depth,
                    result.scale,
                )


def _kernel_counts(call):
    """The result of ``call()`` and the number of CUDA kernels it ran on each device."""
    activities = [torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as profile:
        result = call()
        for index in range(torch.cuda.device_count()):
            torch.cuda.synchronize(index)
    counts: dict[int, int] = {}
    for event in profile.events():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            counts[event.device_index] = counts.get(event.device_index, 0) + 1
    return result, counts


def test_loaded_artifact_keeps_and_maps_devices(tmp_path):
    import os
    import subprocess
    import sys

    if torch.cuda.device_count() < 2:
        pytest.skip("requires two CUDA devices")
    engine = Engine(Preset.slots8192_scale40_depth7, rng_seed=7)

    def encrypt(device):
        secret = engine.create_secret_key(device=device)
        public = engine.create_public_key(secret, device=device)
        message = _message(engine, 2).to(device)
        return engine.encrypt_message(message, public, device=device)

    def scaled(engine, value, weight, staging):
        doubled = weight.to(staging) * 2
        plain = engine.prepare_compressed_plaintext(
            doubled.to(value.device), depth=value.depth, device=value.device
        )
        return engine.multiply_plaintext(
            engine.coefficient_domain_to_ntt_domain(value), plain
        )

    def function(value, weight):
        return scaled(engine, value, weight, "cuda:1")

    x0, x1 = encrypt("cuda:0"), encrypt("cuda:1")
    weight = torch.linspace(0.5, 1.5, 16, dtype=torch.float64)
    path = tmp_path / "staged.fhelium"
    fc.export(
        fc.compile(function, cache=False), path, signatures=[(x0, weight)]
    )

    for value, mapping, staging in (
        (x0, None, "cuda:1"),
        (x1, {"cuda:0": "cuda:1", "cuda:1": "cuda:0"}, "cuda:0"),
    ):
        loaded = fc.load(path, device=mapping, graph=False, seed=7)
        execution = value.data.device
        other = torch.device(staging)
        assert dict(loaded.devices) == {
            torch.device("cuda:0"): execution,
            torch.device("cuda:1"): other,
        }
        update = torch.linspace(0.1, 0.9, 16, dtype=torch.float64)
        result, counts = _kernel_counts(lambda: loaded(value, update))
        reference = Engine(Preset.slots8192_scale40_depth7, rng_seed=7)
        expected = scaled(reference, value, update, staging)
        assert result.data.device == execution
        assert torch.equal(result.data, expected.data)
        # The CKKS operations run on the execution device, the staged
        # multiplication on the other device.
        assert counts[execution.index] > counts[other.index] > 0

    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    process = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from fhelium import compile as fc; fc.load(sys.argv[1])",
            str(path),
        ],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": visible},
        capture_output=True,
        text=True,
    )
    assert process.returncode != 0
    assert 'device={"cuda:1": "cuda:0"}' in process.stderr


_DEVICE_FUNCTIONS = '''
import sys

import torch

from fhelium import Preset
from fhelium import compile as fc
from fhelium.eager import Engine

engine = Engine(Preset.slots8192_scale40_depth7, rng_seed=7)


def weighted(value, weight, rotation):
    """Source-key eligible: every material is an argument."""
    plain = engine.prepare_compressed_plaintext(
        weight.to(device=value.device) * 2, depth=value.depth, device=value.device
    )
    product = engine.multiply_plaintext(
        engine.coefficient_domain_to_ntt_domain(value), plain
    )
    return engine.rotate_with_key(
        engine.ntt_domain_to_coefficient_domain(product), rotation
    )


def indexed(value, weight, rotation):
    """A factory Tensor on the execution device keeps the trace key only."""
    order = torch.arange(15, -1, -1, device=value.device)
    return weighted(value, weight.to(value.device)[order], rotation)


def staged(value, weight, rotation):
    """A named device stays absolute: cuda:0 is the execution device only on cuda:0."""
    return weighted(value, weight.to("cuda:0"), rotation)


device = sys.argv[1]
# A process serving one GPU makes it the current device, as torchrun ranks do.
torch.cuda.set_device(device)
keys = Engine(Preset.slots8192_scale40_depth7, rng_seed=1)
secret = keys.create_secret_key(device=device)
public = keys.create_public_key(secret, device=device)
rotation = keys.create_rotation_key(1, secret, device=device)
message = torch.linspace(-0.1, 0.1, keys.num_slots, dtype=torch.float64)
x = keys.encrypt_message(message.to(device), public, device=device)
weight = torch.linspace(0.5, 1.5, 16, dtype=torch.float64)
for function in (weighted, indexed, staged):
    engine = Engine(Preset.slots8192_scale40_depth7, rng_seed=7)
    compiled = fc.compile(
        function, engine=engine, cache=sys.argv[2], graph=False
    )
    activities = [torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as profile:
        result = compiled(x, weight, rotation)
        torch.cuda.synchronize(device)
    kernels = {
        event.device_index
        for event in profile.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
    }
    engine = Engine(Preset.slots8192_scale40_depth7, rng_seed=7)
    expected = function(x, weight, rotation)
    (specialization,) = compiled.specializations
    print(
        function.__name__,
        specialization.path,
        torch.equal(result.data, expected.data),
        result.data.device,
        sorted(kernels),
    )
'''


def test_disk_cache_entry_serves_another_device(tmp_path):
    import subprocess
    import sys

    if torch.cuda.device_count() < 2:
        pytest.skip("requires two CUDA devices")
    script = tmp_path / "device_functions.py"
    script.write_text(_DEVICE_FUNCTIONS)

    def run(device):
        process = subprocess.run(
            [sys.executable, str(script), device, str(tmp_path / "cache")],
            capture_output=True,
            text=True,
            check=True,
        )
        return [
            line.split(" ", 1)[1]
            for line in process.stdout.splitlines()
            if line.startswith(("weighted ", "indexed ", "staged "))
        ]

    # On cuda:0, staged captures the module of weighted.
    assert [line.split()[0] for line in run("cuda:0")] == [
        "compiled",
        "compiled",
        "trace",
    ]
    first, second, third = run("cuda:1")
    assert first == "source True cuda:1 [1]"
    assert second == "trace True cuda:1 [1]"
    assert third.split()[:3] == ["compiled", "True", "cuda:1"]


def test_compiled_hoisted_rotations_accept_ntt_batched_input():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    engine = Engine(Preset.slots8192_scale40_depth7, rng_seed=12)
    secret = engine.create_secret_key(device=DEVICE)
    public = engine.create_public_key(secret, device=DEVICE)
    keys = tuple(
        engine.create_rotation_key(step, secret, device=DEVICE)
        for step in (-1, 1)
    )
    messages = torch.stack((_message(engine, 12), _message(engine, 13)))
    value = engine.coefficient_domain_to_ntt_domain(
        engine.encrypt_message(messages, public, device=DEVICE)
    )

    def rotate(x, selected):
        return tuple(
            engine.rotate_many_with_keys(x, selected, output_domain="ntt")
        )

    expected = rotate(value, keys)
    compiled = fc.compile(rotate, graph=True, cache=False)
    for _ in range(4):
        actual = compiled(value, keys)
    for step, eager, result in zip((-1, 1), expected, actual, strict=True):
        assert torch.equal(result.data, eager.data)
        torch.testing.assert_close(
            engine.decrypt_message(result, secret, is_real=True),
            torch.roll(messages, step, dims=-1),
            atol=1e-6,
            rtol=0,
        )
