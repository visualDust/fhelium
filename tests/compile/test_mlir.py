import re

import pytest
import torch

from fhelium import Preset
from fhelium._mlir import ir
from fhelium._mlir.dialects import fhelium_logical as logical
from fhelium._mlir.dialects import func
from fhelium import compile as fc
from fhelium.compile import mlir as fm
from fhelium.eager import Engine


def _engine(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    engine = Engine(Preset.slots8192_scale40_levels7, rng_seed=41)
    secret = engine.create_secret_key(device=device)
    public = engine.create_public_key(secret, device=device)
    keys = {
        "relinearization": engine.create_relinearization_key(
            secret, device=device
        ),
        3: engine.create_rotation_key(3, secret, device=device),
        -5: engine.create_rotation_key(-5, secret, device=device),
    }
    return engine, secret, public, keys


def _message(engine, device, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return (
        0.1
        * torch.randn(
            engine.num_slots, generator=generator, dtype=torch.float64
        )
    ).to(device)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_captured_function_matches_eager_residues(device):
    engine, secret, public, keys = _engine(device)
    x = engine.encrypt_message(
        _message(engine, device, 1), public, device=device
    )
    y = engine.encrypt_message(
        _message(engine, device, 2), public, device=device
    )
    weights = _message(engine, device, 3)

    def body(a, b, w):
        product = engine.multiply(
            engine.coefficient_domain_to_ntt_domain(a),
            engine.coefficient_domain_to_ntt_domain(b),
        )
        product = engine.rescale(
            engine.relinearize(product, keys["relinearization"])
        )
        rotated = engine.rotate_with_key(product, keys[3], output_domain="ntt")
        plain = engine.coefficient_domain_to_ntt_domain(
            engine.standard_residues_to_montgomery_residues(
                engine.integer_coefficients_to_rns(
                    engine.encode(w, basis=rotated.prime_ids, device=device)
                )
            )
        )
        masked = engine.rescale(
            engine.ntt_domain_to_coefficient_domain(
                engine.multiply_plaintext(rotated, plain)
            )
        )
        aligned = engine.mod_switch(
            engine.rotate_with_key(a, keys[-5]), masked.prime_ids
        )
        total = engine.add(product, engine.rotate_with_key(product, keys[3]))
        return masked, (aligned, total), product.clone()

    # Encoding rounds stochastically from the Engine stream; both runs start from one stream state.
    stream = engine._rng_for(device).seed
    start = stream.clone()
    expected = body(x, y, weights)
    captured = fm.capture(body, engine, (x, y, weights))
    fm.default_pipeline().run(captured)
    stream.copy_(start)
    actual = fm.execute(captured, engine, (x, y), check_types=True)
    flat = lambda v: [v[0], *v[1], v[2]]  # noqa: E731
    for left, right in zip(flat(actual), flat(expected), strict=True):
        assert (left.prime_ids, left.scale) == (right.prime_ids, right.scale)
        assert torch.equal(left.data, right.data)


def _logical(engine, arguments, materials, body):
    """A module whose entry function applies ``body`` to block arguments typed like ``arguments``."""

    context = fm.create_context()
    with context, ir.Location.unknown():
        types = [
            fm.ciphertext_type(
                context, prime_ids=value.prime_ids, scale=value.scale
            )
            if not isinstance(value, torch.Tensor)
            else ir.RankedTensorType.get(list(value.shape), ir.F64Type.get())
            for value in arguments
        ]
        module = ir.Module.create()
        fm.set_module_parameters(module.operation, engine.parameters)
        with ir.InsertionPoint(module.body):
            function = func.FuncOp("entry", ir.FunctionType.get(types, []))
            block = function.add_entry_block()
            with ir.InsertionPoint(block):
                results = body(*block.arguments)
                func.ReturnOp(results)
            function.attributes["function_type"] = ir.TypeAttr.get(
                ir.FunctionType.get(types, [r.type for r in results])
            )
    return fm.CapturedFunction(
        context,
        module,
        engine.parameters,
        materials,
        tuple(range(len(results))),
    )


@pytest.mark.parametrize("device", ["cuda:0"])
def test_managed_operations_match_eager_operators(device):
    engine, secret, public, keys = _engine(device)
    steps = [3, *(1 << i for i in range(12)), -4096]
    for step in steps:
        keys.setdefault(
            step, engine.create_rotation_key(step, secret, device=device)
        )
    materials = {
        "relinearization_key": keys["relinearization"],
        **{f"rotation_key_{step}": keys[step] for step in steps},
    }
    for key in materials.values():
        engine.keys.add(key)
    x, y = (
        engine.encrypt_message(
            _message(engine, device, seed), public, device=device
        )
        for seed in (4, 5)
    )
    w = _message(engine, device, 6)

    def operators(x, y, w):
        p = x * y
        t = p + p.roll(3)
        z = (t * w + 0.25) - x
        return [(-z) * 3, x.sum(), x * 0.5, x * 0.5, x - w, t, p * x]

    def body(x, y, w):
        p = logical.multiply(x, y)
        t = logical.add(p, logical.roll(p, 8195))
        u = logical.add_scalar(logical.multiply(t, w), 0.25)
        z = logical.subtract(u, x)
        three = ir.IntegerAttr.get(ir.IntegerType.get_signless(64), 3)
        half = ir.FloatAttr.get_f64(0.5)
        return [
            logical.multiply_scalar(logical.negate(z), three),
            logical.sum(x),
            logical.multiply_scalar(x, half),
            logical.multiply_scalar(x, half),
            logical.subtract(x, w),
            t,
            logical.multiply(p, x),
        ]

    captured = _logical(engine, (x, y, w), materials, body)
    fm.default_pipeline().run(captured)
    required = fm.required_keys(captured)
    assert required.relinearization and not required.conjugation
    assert required.rotation_steps == set(steps)

    stream = engine._rng_for(device).seed
    start = stream.clone()
    expected = operators(x, y, w)
    stream.copy_(start)
    actual = fm.execute(captured, engine, (x, y, w), check_types=True)
    for left, right in zip(actual, expected, strict=True):
        assert (left.prime_ids, left.scale) == (right.prime_ids, right.scale)
        assert torch.equal(left.data, right.data)
    message = engine.decrypt_message(actual[0], secret, is_real=True)
    a, b = (_message(engine, device, seed) for seed in (4, 5))
    t = a * b + torch.roll(a * b, 3)
    assert (message + 3 * (t * w + 0.25 - a)).abs().max() < 1e-5


@pytest.mark.parametrize("device", ["cuda:0"])
def test_placement_all_rewrites_written_operations(device):
    engine, secret, public, keys = _engine(device)
    x, y = (
        engine.encrypt_message(
            _message(engine, device, seed), public, device=device
        )
        for seed in (1, 2)
    )

    def body(a, b):
        product = engine.rescale(
            engine.relinearize(
                engine.multiply(
                    engine.coefficient_domain_to_ntt_domain(a),
                    engine.coefficient_domain_to_ntt_domain(b),
                ),
                keys["relinearization"],
            )
        )
        total = engine.add(product, engine.rotate_with_key(product, keys[3]))
        rotated = engine.add(
            engine.rotate_with_key(a, keys[3]),
            engine.rotate_with_key(b, keys[3]),
        )
        return total, rotated

    captured = fm.capture(body, engine, (x, y))
    fm.default_pipeline(placement="all").run(captured)
    total, rotated = fm.execute(captured, engine, (x, y), check_types=True)
    a, b = (_message(engine, device, seed) for seed in (1, 2))
    for value, reference in (
        (total, a * b + torch.roll(a * b, 3)),
        (rotated, torch.roll(a + b, 3)),
    ):
        decrypted = engine.decrypt_message(value, secret, is_real=True)
        assert (decrypted - reference).abs().max() < 1e-6


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_key_switches_of_two_digit_layouts_match_eager(device):
    engine, secret, public, keys = _engine(device)
    q = engine.parameters.chain[-1]
    pairs = engine.create_rotation_key(
        1,
        secret,
        digit_prime_ids=tuple(tuple(q[i : i + 2]) for i in range(0, len(q), 2)),
        device=device,
    )
    x = engine.encrypt_message(
        _message(engine, device, 7), public, device=device
    )

    def body(a, first, second):
        return engine.rotate_with_key(engine.rotate_with_key(a, first), second)

    expected = body(x, pairs, keys[3])
    actual = fc.compile(body, cache=False, on_miss="compile")(x, pairs, keys[3])
    assert (actual.prime_ids, actual.scale) == (
        expected.prime_ids,
        expected.scale,
    )
    assert torch.equal(actual.data, expected.data)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_outlined_preparation_rebinds_public_tensors(device):
    engine, secret, public, keys = _engine(device)
    x = engine.encrypt_message(
        _message(engine, device, 7), public, device=device
    )

    def body(a, w):
        plain = engine.coefficient_domain_to_ntt_domain(
            engine.standard_residues_to_montgomery_residues(
                engine.integer_coefficients_to_rns(
                    engine.encode(
                        torch.roll(w, 1) * 0.5, basis=a.prime_ids, device=device
                    )
                )
            )
        )
        product = engine.multiply_plaintext(
            engine.coefficient_domain_to_ntt_domain(a), plain
        )
        return (engine.rescale(product),)

    stream = engine._rng_for(device).seed
    start = stream.clone()
    weights = _message(engine, device, 8)
    captured = fm.Pipeline(
        (*fm.default_pipeline().passes, "fhelium-outline-preparation")
    ).run(fm.capture(body, engine, (x, weights)))
    assert captured.preparation is not None
    guard = fm.MaterialGuard(captured)
    materials = dict(captured.materials)
    preparation = fm.Preparation.of(captured)
    assert preparation is not None
    for seed in (9, 10):
        replacement = _message(engine, device, seed)
        changed = guard.check((x, replacement))
        assert changed is not None and len(changed) == 1
        stream.copy_(start)
        preparation.rebind(engine, materials, changed)
        (actual,) = fm.execute(
            captured, engine, (x,), materials=materials, check_types=True
        )
        stream.copy_(start)
        (expected,) = body(x, replacement)
        assert torch.equal(actual.data, expected.data)
    assert guard.check((x, replacement[:-1])) is None


def test_capture_keeps_traced_constants_out_of_eager_caches():
    from fhelium.algorithms import Arithmetic

    engine, secret, public, keys = _engine("cpu")
    cache: dict[object, object] = {}
    arithmetic = Arithmetic(engine, constant_cache=cache)
    x = engine.encrypt_message(
        _message(engine, "cpu", 11), public, device="cpu"
    )

    def body(a, constant):
        return (arithmetic.add_scalar(a, constant),)

    stream = engine._rng_for("cpu").seed
    start = stream.clone()
    (first,) = body(x, 0.25)
    # 0.5 misses the cache during capture.
    captured = fm.capture(body, engine, (x, 0.5))
    assert all(type(value) is not fm.TracedValue for value in cache.values())
    stream.copy_(start)
    (again,) = body(x, 0.25)
    (fresh,) = body(x, 0.5)
    stream.copy_(start)
    body(x, 0.25)
    (actual,) = fm.execute(captured, engine, (x,), check_types=True)
    assert torch.equal(again.data, first.data)
    assert torch.equal(actual.data, fresh.data)


def test_compiled_function_reuses_disk_entries_and_rebinds(tmp_path):
    device = "cuda:0"
    engine, secret, public, keys = _engine(device)
    x = engine.encrypt_message(
        _message(engine, device, 11), public, device=device
    )

    def body(a, w):
        plain = engine.coefficient_domain_to_ntt_domain(
            engine.standard_residues_to_montgomery_residues(
                engine.integer_coefficients_to_rns(
                    engine.encode(w * 0.5, basis=a.prime_ids, device=device)
                )
            )
        )
        product = engine.multiply_plaintext(
            engine.coefficient_domain_to_ntt_domain(a), plain
        )
        rotated = engine.rotate_with_key(
            engine.ntt_domain_to_coefficient_domain(product), keys[3]
        )
        return engine.rescale(
            engine.coefficient_domain_to_ntt_domain(rotated)
        ), engine.add(a, a)

    stream = engine._rng_for(device).seed
    start = stream.clone()

    def check(function, weights):
        stream.copy_(start)
        actual = function(x, weights)
        stream.copy_(start)
        expected = body(x, weights)
        for a, e in zip(actual, expected, strict=True):
            assert torch.equal(a.data, e.data)

    paths = []
    for _ in range(2):
        function = fc.compile(body, cache=tmp_path, on_miss="compile")
        weights = _message(engine, device, 12)
        check(function, weights)
        check(function, weights)
        check(function, _message(engine, device, 13))
        (specialization,) = function.specializations
        assert specialization.rebinds == 1
        paths.append(specialization.path)
    assert paths == ["compiled", "source"]


def _recovered(engine, body, arguments):
    """Counts of CKKS operations after the CKKS pipeline and structured-sum recovery."""

    captured = fm.capture(body, engine, arguments)
    fm.default_pipeline().run(captured)
    fm.Pipeline(("func.func(fhelium-recover-structured-sums)",)).run(captured)
    text = str(captured.module)
    return {
        name: len(re.findall(rf"fhelium_ckks\.{name}\b", text))
        for name in (
            "multiply_plaintext",
            "sum_plaintext_products",
            "rotate",
            "rotation_sum",
        )
    }


def test_written_sums_compile_like_structured_sums():
    engine, _, public, keys = _engine("cuda:0")
    terms = [
        engine.coefficient_domain_to_ntt_domain(
            engine.encrypt_message(
                _message(engine, "cuda:0", seed), public, device="cuda:0"
            )
        )
        for seed in range(3)
    ]
    consumed_levels, scale = (
        (
            len(engine.parameters.chain)
            - 1
            - engine.parameters.chain.level(terms[0].prime_ids)
        ),
        terms[0].scale,
    )
    generator = torch.Generator().manual_seed(9)
    rows = [
        list(
            engine.prepare_compressed_plaintext(
                0.01
                * torch.randn(
                    3, 256, generator=generator, dtype=torch.float64
                ).to("cuda:0"),
                basis=engine.parameters.chain[-1 - (consumed_levels)],
                scale=engine.parameters.chain.scales[-1 - (consumed_levels + 1)]
                * float(
                    engine.parameters.rescale_divisor(
                        engine.parameters.chain[-1 - (consumed_levels)]
                    )
                )
                / scale,
                polynomial_domain="ntt",
                device="cuda:0",
            ).unbind_batch()
        )
        for _ in range(3)
    ]

    def written(xs, rows):
        sums = []
        for row in rows:
            total = None
            for x, plain in zip(xs, row, strict=True):
                term = engine.multiply_plaintext(x, plain)
                total = term if total is None else engine.add(total, term)
            sums.append(engine.ntt_domain_to_coefficient_domain(total))
        total = sums[0]
        for value, step in zip(sums[1:], (3, -5), strict=True):
            total = engine.add(total, engine.rotate_with_key(value, keys[step]))
        return engine.rescale(total)

    def structured(xs, rows):
        sums = [
            engine.ntt_domain_to_coefficient_domain(value)
            for value in engine.sum_plaintext_product_groups(
                xs, rows
            ).unbind_batch()
        ]
        total = engine.sum_rotations(
            [(sums[0], None), (sums[1], keys[3]), (sums[2], keys[-5])]
        )
        return engine.rescale(total)

    expected = {
        "multiply_plaintext": 0,
        "sum_plaintext_products": 1,
        "rotate": 0,
        "rotation_sum": 1,
    }
    assert _recovered(engine, written, (terms, rows)) == expected
    assert _recovered(engine, structured, (terms, rows)) == expected
    actual = fc.compile(written, cache=False, on_miss="compile")(terms, rows)
    reference = fc.compile(structured, cache=False, on_miss="compile")(
        terms, rows
    )
    assert torch.equal(actual.data, reference.data)
    assert (actual.prime_ids, actual.scale) == (
        reference.prime_ids,
        reference.scale,
    )


def test_rotations_of_one_source_stay_written():
    engine, _, public, keys = _engine("cuda:0")
    x = engine.encrypt_message(
        _message(engine, "cuda:0", 1), public, device="cuda:0"
    )

    def body(value):
        return engine.add(
            engine.rotate_with_key(value, keys[3]),
            engine.rotate_with_key(value, keys[-5]),
        )

    counts = _recovered(engine, body, (x,))
    assert (counts["rotate"], counts["rotation_sum"]) == (2, 0)


def test_grouped_plaintext_operands_match_plaintext_lists():
    """Sums that read their plaintexts as one stacked value or item table equal the per-item sums bitwise, also after the items are replaced."""

    engine, _, public, _ = _engine("cuda:0")
    xs = [
        engine.coefficient_domain_to_ntt_domain(
            engine.encrypt_message(
                _message(engine, "cuda:0", seed), public, device="cuda:0"
            )
        )
        for seed in range(3)
    ]
    consumed_levels = (
        len(engine.parameters.chain)
        - 1
        - engine.parameters.chain.level(xs[0].prime_ids)
    )
    generator = torch.Generator().manual_seed(9)

    def plaintexts(count):
        return engine.prepare_compressed_plaintext(
            0.01
            * torch.randn(
                count, 256, generator=generator, dtype=torch.float64
            ).to("cuda:0"),
            basis=engine.parameters.chain[-1 - (consumed_levels)],
            polynomial_domain="ntt",
            device="cuda:0",
        )

    def stacked(xs, plain):
        return engine.sum_plaintext_products(xs, plain)

    def table(xs, rows):
        return engine.sum_plaintext_product_groups(xs, rows)

    def separate(signature):
        lowering = fc.default_lowering(signature)
        return fm.Pipeline(
            tuple(
                entry
                for entry in lowering.passes
                if entry != "func.func(fhelium-group-plaintext-operands)"
            )
        )

    grouped = fc.compile(table, cache=False, on_miss="compile")
    reference = fc.compile(
        table, cache=False, lowering=separate, on_miss="compile"
    )
    for _ in range(2):
        rows = [list(plaintexts(3).unbind_batch()) for _ in range(2)]
        assert torch.equal(grouped(xs, rows).data, reference(xs, rows).data)
    (record,) = grouped.stats()["specializations"]
    assert record["rebinds"] == 1
    plain = plaintexts(3)
    assert torch.equal(
        fc.compile(stacked, cache=False, on_miss="compile")(xs, plain).data,
        fc.compile(stacked, cache=False, on_miss="compile")(
            xs, list(plain.unbind_batch())
        ).data,
    )


def test_rebinding_plaintext_tables_in_a_captured_graph():
    """A Graph that captures calls of one specialization with different plaintext items replays each call with its own items."""

    engine, _, public, _ = _engine("cuda:0")
    xs = [
        engine.coefficient_domain_to_ntt_domain(
            engine.encrypt_message(
                _message(engine, "cuda:0", seed), public, device="cuda:0"
            )
        )
        for seed in range(3)
    ]
    generator = torch.Generator().manual_seed(9)

    def rows():
        return [
            list(
                engine.prepare_compressed_plaintext(
                    0.01
                    * torch.randn(
                        3, 256, generator=generator, dtype=torch.float64
                    ).to("cuda:0"),
                    basis=engine.parameters.chain[
                        (
                            -1
                            - (
                                len(engine.parameters.chain)
                                - 1
                                - engine.parameters.chain.level(xs[0].prime_ids)
                            )
                        )
                    ],
                    polynomial_domain="ntt",
                    device="cuda:0",
                ).unbind_batch()
            )
            for _ in range(2)
        ]

    def table(xs, rows):
        return engine.sum_plaintext_product_groups(xs, rows)

    first, second = rows(), rows()
    grouped = fc.compile(table, cache=False, graph=False, on_miss="compile")
    expected = [grouped(xs, first).data.clone(), grouped(xs, second).data]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, capture_error_mode="relaxed"):
        outputs = [grouped(xs, binding) for binding in (first, second, first)]
    graph.replay()
    torch.cuda.synchronize()
    for output, reference in zip(outputs, expected + expected[:1]):
        assert torch.equal(output.data, reference)
