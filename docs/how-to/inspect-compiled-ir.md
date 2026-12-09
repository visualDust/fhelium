<script setup>
import { useData } from 'vitepress'
const { isDark } = useData()
const irFigure = (stage) => `/figures/how-to/inspect-compiled-ir/ckks-${stage}-${isDark.value ? 'dark' : 'light'}.svg`
</script>

# Inspect compiled IR

A compiled function passes through three printable forms: the captured `fhelium_ckks` module, the module after the caller pipeline and preparation outlining, and the lowered `fhelium_rns`/`fhelium_ntt` module that is linked to the Backend. Use this procedure to print each form, read value state from types, count operations per stage, and check the captured function against Eager. [Compiler IR](../concepts/compiler-ir.md) defines the dialects and types.

## Prerequisites

Have a function over Ciphertext arguments, an Engine, and representative inputs, as in [Compile a callable](compile-callable.md).

## 1. Print the captured module

```python
from fhelium import compile as fc

captured = fc.capture(rotated_square, engine, (x,))
print(captured.to_text())
```

The printed module carries the prime pool and the modulus chain as the module attributes `fhelium_ckks.primes` and `fhelium_ckks.chain`. Each ciphertext type lists `prime_ids`, the ids of its Q basis in the prime pool, and `scale`, `domain`, `residues`, and `components`; each key material lists its role, `prime_ids`, and digit partition, where `prime_ids` covers the key's source basis followed by its auxiliary primes.

## 2. Read value state from types

```python
from fhelium.compile import mlir as fm

for op in captured.function.entry_block.operations:
    for result in op.results:
        state = fm.value_state(result.type)
        if state.kind is not None:
            print(op.name, state.prime_ids, state.scale, state.polynomial_domain, state.component_count)
```

`value_state` returns a `ValueState` with the kind, Q basis `prime_ids`, actual scale, polynomial domain, residue representation, plaintext encoding, component count, modulus basis, batch shape, and compressed-plaintext layout of a type; `kind` is `None` for other types. Empty `prime_ids` and scale `0` mark state that the assignment passes have not filled.

## 3. Compare stages

```python
from collections import Counter
from fhelium._mlir import ir

def counts(module):
    result = Counter()
    def visit(op):
        result[op.name] += 1
        return ir.WalkResult.ADVANCE
    module.operation.walk(visit)
    return result

pipeline = fc.default_pipeline()
fc.Pipeline((*pipeline.passes, "fhelium-outline-preparation")).run(captured)
print(counts(captured.module))
if captured.preparation is not None:
    print(captured.preparation)

compiled = fc.compile(rotated_square, engine=engine, pipeline=pipeline, cache=False)
compiled(x)
(specialization,) = compiled.specializations
lowered = specialization.compiled.captured
print(counts(lowered.module))
print(lowered.to_text())
```

Count the whole module to include nested regions, preparation, and callee definitions once each. This counts IR operations, including structural operations such as `func.func` and `func.return`.

`fc.compile` runs `fhelium-outline-preparation` after the caller's pipeline; appending it here shows the module that lowering receives. After outlining, ciphertext-independent operations, such as plaintext encoding from Tensors, are in `captured.preparation`, and `@entry` reads their results as `prepared_<i>` materials. The lowered function contains `fhelium_rns.table` values, `fhelium_rns` and `fhelium_ntt` operations, key switches that stayed whole, and `fhelium_rns.fused` regions whose `implementation` attribute names the generated kernel family. `specialization.compiled` exists for a specialization compiled in the current process; a persistent-cache hit has no captured module and records `path` `"trace"` or `"source"`. Compile with `cache=False` to inspect the lowered module of every call.

`Pipeline.run(captured, timing=True)` prints MLIR pass timing, and `specialization.timings` holds the host seconds of capture, pipeline, preparation, lowering, linking, and scheduling.

## 4. Check the captured function against Eager

```python
result = fm.execute(captured, engine, (x,), check_types=True)
```

`execute` runs each captured operation through the Engine method it was captured from and runs the preparation function first when its results are not bound. With `check_types=True`, it compares the Eager state of every result with its MLIR type and raises `StateMismatch` at the first difference, which locates a pass that assigned a state Eager does not produce.

## 5. Render a dataflow graph

### Render a captured and lowered example

Install the system Graphviz package, for example with `conda install graphviz`, so that `dot` is on `PATH`. Capture this small circuit with CPU inputs:

```python
import torch
from fhelium import Preset
from fhelium.eager import Engine

engine = Engine(Preset.slots8192_scale40_levels7, rng_seed=1)
secret = engine.create_secret_key(device="cpu")
public = engine.create_public_key(secret, device="cpu")
relin = engine.create_relinearization_key(secret, device="cpu")
rotation = engine.create_rotation_key(1, secret, source_basis=engine.parameters.chain[-2], device="cpu")
message = torch.linspace(-0.5, 0.5, engine.num_slots, dtype=torch.float64)
x = engine.encrypt_message(message, public, device="cpu")
weights = torch.full_like(message, 0.25)

def body(x, weights):
    transformed = engine.coefficient_domain_to_ntt_domain(x)
    square = engine.multiply(transformed, transformed)
    reduced = engine.rescale(engine.relinearize(square, relin))
    shifted = engine.rotate_with_key(reduced, rotation)
    total = engine.add(reduced, shifted)
    plain = engine.prepare_plaintext_for_multiplication(
        engine.encode(weights, basis=total.prime_ids)
    )
    product = engine.multiply_plaintext(
        engine.coefficient_domain_to_ntt_domain(total), plain
    )
    return engine.rescale(product)

captured = fc.capture(body, engine, (x, weights))
svg = captured.to_svg("captured.svg")
compiled = fc.compile(body, engine=engine, cache=False, on_miss="compile")
compiled(x, weights)
(specialization,) = compiled.specializations
lowered = specialization.compiled.captured
lowered.to_svg("lowered.svg")
```

Open the SVG in a browser to follow the square, relinearization, rescale, rotation, addition and plaintext product. Hover over a node to read full attributes and operand/result types, including exact scales. Click either figure below to open its full-size SVG.

<figure>
  <a :href="irFigure('captured')" target="_blank" rel="noopener">
    <img :src="irFigure('captured')" alt="Captured CKKS dataflow for a square, relinearization, rescale, rotation, addition and plaintext product" style="width: 100%; height: auto;">
  </a>
  <figcaption>Captured module from the CPU example. Amber outlines identify key-switch operations; folder-shaped nodes bind keys and public inputs. State rows show the Q basis size, scale as a power of two, domain, residues and component count.</figcaption>
</figure>

<details>
<summary>Inspect the compiled RNS/NTT graph</summary>

<figure>
  <a :href="irFigure('lowered')" target="_blank" rel="noopener">
    <img :src="irFigure('lowered')" alt="Lowered RNS and NTT dataflow with key-switch stages and numerical tables" style="width: 100%; height: auto;">
  </a>
  <figcaption>Module obtained from specialization.compiled.captured. Amber outlines follow key-switch decomposition, digit products and modulus reduction. Note-shaped nodes provide tables through dashed edges; the preparation function appears in its own cluster.</figcaption>
</figure>

</details>

Use `fm.render_svg(lowered, "entry.svg", function="entry", rank_direction="LR")` to select one function and change the layout direction. Leave `function` unset to include all module functions and nested regions. Omit the path to receive SVG text without writing a file. Obtain lowered IR from the compiled specialization as above; `default_pipeline()` performs CKKS transformations before Backend lowering.

### Select node fields

Pass a `SvgPresentation` to either rendering entry point:

```python
view = fm.SvgPresentation(
    fields={"name", "opcode", "state", "operands", "num_users"},
)
captured.to_svg("dataflow.svg", presentation=view)
```

Choose fields from the following table. With `fields=None`, display `name`, `opcode` and `state`.

| Field | Node content |
| --- | --- |
| `name` | Graph-local SSA result names |
| `opcode` | Qualified MLIR operation name and key attributes, such as scalar or rotation step |
| `state` | Compact Q basis size, scale, domain, residue form and component count |
| `role` | Ciphertext, plaintext, compressed plaintext, key, table, tensor or public result roles |
| `operands` | Ordered SSA operand names |
| `result_types` | Complete MLIR result types |
| `attributes` | One row per selected operation attribute |
| `num_users` | Number of SSA uses of all results |

Use `state` for an arithmetic overview and `result_types` when inspecting complete type parameters. Follow incoming operand indices on operations with several inputs; single-input edges omit the label.

### Control attributes and node content

Select attribute rows with `attributes` and filter their names with `attribute_names`. Limit each attribute preview with `attribute_preview_chars`; hover over the node for its full selected value. Set the limit to `None` to show the complete text in the node.

```python
attributes = fm.SvgPresentation(
    fields={"name", "opcode", "state", "attributes"},
    attribute_names={"step", "output_domain", "rounding", "implementation"},
    attribute_preview_chars=60,
)
fm.render_svg(lowered, "attributes.svg", presentation=attributes)
```

Leave `attribute_names=None` to select all attributes, or pass an empty set to suppress them. The allowlist also controls the key attributes appended to the opcode header. Attributes that are not selected are omitted from the tooltip; operand and result types remain available there.

Subclass `SvgPresentation` to reorder rows, add derived fields or customize text. For example, put state rows first:

```python
class StateFirst(fm.SvgPresentation):
    def operation_sections(self, context):
        sections = super().operation_sections(context)
        return (
            *(section for section in sections if section.name == "state"),
            *(section for section in sections if section.name != "state"),
        )

captured.to_svg("state-first.svg", presentation=StateFirst())
```

Use the following hooks to customize the read-only presentation. `SvgOperationContext` supplies the MLIR operation and its result/operand names; `SvgNodeSection(name, value, tooltip=None)` adds a row and optional hover detail.

| Hook | Customization |
| --- | --- |
| `select_attributes(operation)` | Select `(name, Attribute)` pairs |
| `format_attribute_value(operation, name, attribute)` | Format one attribute preview |
| `operation_sections(context)` | Add, remove or reorder node rows |
| `operation_tooltip(context, sections)` | Format full hover details |

### Customize colors

Pass a `SvgTheme` independently of the presentation. Override an operation key in `operation_colors`, replace the 18-color `operation_palette`, or group operations with `operation_color_key`:

```python
def color_key(context):
    if context.opcode in {"fhelium_ckks.rotate", "fhelium_ckks.rotate_many"}:
        return "rotations"
    return fm.default_svg_color_key(context)

theme = fm.SvgTheme(
    operation_colors={"rotations": "#F1D499"},
    operation_color_key=color_key,
    input_fill_color="#DCE4FF",
    output_fill_color="#F3D89D",
)
captured.to_svg("custom-colors.svg", presentation=view, theme=theme)
captured.to_svg("dark.svg", theme=fm.SvgTheme.dark())
```

Keep one theme across snapshots so equal operation keys retain their colors. The default key is the qualified opcode, which separates CKKS, RNS and NTT operations; `tensor_call` also includes its ATen target. Known operations use stable brand-palette positions, and other keys map deterministically into the palette. Use `canvas_color`, `node_font_color`, `node_stroke_color`, `edge_color` and `cluster_color` to match a background. Set `material_fill_color`, `table_fill_color`, `constant_fill_color`, `fused_fill_color`, `key_switch_stroke_color` and `fused_stroke_color` to adjust resource and kernel-group styling.

### Compare snapshots

Render the same captured function before and after the caller pipeline, using one presentation and theme:

```python
captured.to_svg("before.svg", presentation=view, theme=theme)
fc.default_pipeline().run(captured)
captured.to_svg("after.svg", presentation=view, theme=theme)
```

Insert a snapshot at any pipeline position with a Python callable:

```python
def snapshot(op, pass_):
    fm.render_svg(op, "after-placement.svg", presentation=view, theme=theme)

fc.Pipeline((*fc.default_pipeline().passes, snapshot)).run(captured)
```

Use a different output path at each position. Render `specialization.compiled.captured` separately to compare the CKKS computation with Backend lowering.

## 6. Generate Eager Python

Run the CKKS pipeline before emitting a function that was captured with managed Ciphertext operators. Emit before RNS/NTT lowering:

```python
from pathlib import Path

source = captured.to_eager_python(entry_point="inspect_eager")
Path("inspect_eager.py").write_text(source)
print(source)
namespace = {}
exec(source, namespace)
result = namespace["inspect_eager"](engine, x, materials=captured.materials)
```

Pass the IR arguments in function order and bind materials by their IR symbols. Inspect the generated material comments for their kinds or key roles. The function runs outlined preparation if its prepared materials are absent and preserves the captured Python result structure. To emit from a bare MLIR module or operation, use `fm.emit_eager_python(module, function="entry")`; its return value is a tuple of IR results.

Use the generated Engine calls to inspect arithmetic and value transitions. The emitter shares its call mapping with `fm.execute`. If emission reports an unsupported operation, select a CKKS stage that uses supported Eager operations; low-level RNS/NTT operations, public `tensor_call` operations, and function calls currently produce an error naming the operation.

## Look up a profiled kernel's source operations

After the first compiled call, use its specialization's `kernel_provenance` table to look up a kernel name copied from a CUDA profiler. Generated pointwise kernels use `fhelium_fused_<id>` and NTT endpoints use `fhelium_endpoint_<id>`, where the 12-digit hexadecimal id identifies their generated source. The table uses the compiled device symbol as its key.

```python
(specialization,) = compiled.specializations
provenance = specialization.kernel_provenance
kernel_name = next(iter(provenance["kernels"]))  # Or a name from the profiler.
for use in provenance["kernels"][kernel_name]:
    entry = provenance["entries"][use["entry"]]
    print("program entry", use["entry"], "direct launch", use["launch"])
    for member in entry["members"]:
        print(member["op"], member["location"])
```

A kernel shared by several regions has several use records. Each entry lists its ordered RNS/NTT member operations and their MLIR locations; source names attached before lowering remain available through those locations. The members describe the whole region, whose execution can contain several kernels. Entry indices are local to the specialization, and launch indices count its entry's direct kernel launches. A called specialization has its own table in `provenance["callees"][entry["callee"]]`. Tables are available after fresh compilation and persistent-cache loads.

Native operators invoked through operator calls also have source entries. Their internal CUDA kernels are identified during profiling; a profiler's correlation with the program entry supplies their use records. Directly launched kernels already appear in `provenance["kernels"]`.

## Verify the outcome

The captured module's argument and result types match the prime ids and scale of the Eager inputs and outputs, and the interpreted result decrypts to the same message as Eager execution of the source. [Example 13](../tutorial/compose-and-execute-compile-pipeline.md) prints a captured module and the operation counts after the pipeline and after lowering.
