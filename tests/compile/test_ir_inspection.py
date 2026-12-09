import shutil
import xml.etree.ElementTree as ET

import pytest
import torch

from fhelium import Preset, compile as fc
from fhelium._mlir import ir
from fhelium.compile import mlir as fm
from fhelium.compile.mlir._link import register_backend
from fhelium.eager import Engine


def test_emitted_eager_matches_interpreter_and_compiled():
    engine = Engine(Preset.slots8192_scale40_levels7, rng_seed=31)
    secret = engine.create_secret_key(device="cpu")
    public = engine.create_public_key(secret, device="cpu")
    message = torch.linspace(-0.1, 0.1, engine.num_slots, dtype=torch.float64)
    x = engine.encrypt_message(message, public, device="cpu")
    weights = torch.full_like(message, 0.25)

    def body(value, weights):
        plain = engine.prepare_plaintext_for_multiplication(
            engine.encode(weights, basis=value.prime_ids)
        )
        transformed = engine.coefficient_domain_to_ntt_domain(value)
        product = engine.multiply_plaintext(transformed, plain)
        return engine.rescale(product), value.clone()

    captured = fm.capture(body, engine, (x, weights))
    fm.default_pipeline().run(captured)
    stream = engine._rng_for("cpu").seed
    start = stream.clone()
    expected = fm.execute(captured, engine, (x,), check_types=True)
    for outlined in (False, True):
        if outlined:
            fm.Pipeline(("fhelium-outline-preparation",)).run(captured)
        before = captured.to_text()
        namespace = {}
        exec(captured.to_eager_python(), namespace)
        stream.copy_(start)
        actual = namespace["generated_eager"](
            engine, x, materials=captured.materials
        )
        for result, reference in zip(actual, expected, strict=True):
            assert torch.equal(result.data, reference.data)
            assert (
                (
                    len(engine.parameters.chain)
                    - 1
                    - engine.parameters.chain.level(result.prime_ids)
                ),
                result.scale,
            ) == (
                (
                    len(engine.parameters.chain)
                    - 1
                    - engine.parameters.chain.level(reference.prime_ids)
                ),
                reference.scale,
            )
        assert captured.to_text() == before
    stream.copy_(start)
    actual = fc.compile(body, engine=engine, cache=False, on_miss="compile")(
        x, weights
    )
    for result, reference in zip(actual, expected, strict=True):
        assert torch.equal(result.data, reference.data)


@pytest.mark.skipif(shutil.which("dot") is None, reason="requires Graphviz dot")
def test_svg_renders_nested_region_without_mutating_ir(tmp_path):
    with fm.create_context() as context:
        register_backend(context)
        module = ir.Module.parse('''
        module {
          func.func @entry(%x: i32) -> i32 {
            %result = "fhelium_rns.fused"(%x) ({
              ^bb0(%arg: i32):
                %sum = "fhelium_rns.add_standard"(%arg, %arg) : (i32, i32) -> i32
                "fhelium_rns.yield"(%sum) : (i32) -> ()
            }) {implementation = "pointwise", montgomery_sites = 100 : i64} : (i32) -> i32
            return %result : i32
          }
        }
        ''')
        before = str(module)
        path = tmp_path / "graph.svg"
        svg = fm.render_svg(module, path)
        root = ET.fromstring(svg)
        text = " ".join(root.itertext())
        assert "fhelium_rns.add_standard" in text
        assert "operand 1" in text
        assert path.read_text() == svg
        assert str(module) == before
        with pytest.raises(ValueError, match="fhelium_rns.fused"):
            fm.emit_eager_python(module)


@pytest.mark.skipif(shutil.which("dot") is None, reason="requires Graphviz dot")
def test_svg_presentation_and_theme_customize_visible_and_hover_text():
    class Annotated(fm.SvgPresentation):
        def format_attribute_value(self, operation, name, attribute):
            return "preview " + super().format_attribute_value(
                operation, name, attribute
            )

        def operation_sections(self, context):
            return (
                *super().operation_sections(context),
                fm.SvgNodeSection("annotation", "selected material"),
            )

        def operation_tooltip(self, context, sections):
            return "Details\n" + super().operation_tooltip(context, sections)

    with fm.create_context():
        module = ir.Module.parse('''
        module {
          func.func @entry() -> i32 {
            %m = "fhelium_ckks.material"() {symbol = "weight", note = "complete attribute contents"} : () -> i32
            return %m : i32
          }
        }
        ''')
        view = Annotated(
            fields={
                "name",
                "opcode",
                "role",
                "operands",
                "result_types",
                "attributes",
                "num_users",
            },
            attribute_names={"note"},
            attribute_preview_chars=10,
        )
        theme = fm.SvgTheme(
            operation_color_key=lambda context: (
                "selected"
                if context.opcode.endswith(".material")
                else fm.default_svg_color_key(context)
            ),
            operation_colors={"selected": "#123456"},
        )
        svg = ET.fromstring(
            fm.render_svg(module, presentation=view, theme=theme)
        )
        labels = " ".join(
            node.text or ""
            for node in svg.iter("{http://www.w3.org/2000/svg}text")
        )
        tooltips = " ".join(
            node.get("{http://www.w3.org/1999/xlink}title", "")
            for node in svg.iter()
        )
        assert "selected material" in labels
        assert "preview" in labels and "chars omitted" in labels
        assert "complete attribute contents" not in labels
        assert (
            "complete attribute contents" in tooltips and "Details" in tooltips
        )
        assert any(node.get("fill") == "#123456" for node in svg.iter())
