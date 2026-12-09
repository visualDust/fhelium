# A Python rewrite pass

**Example source:** [`examples/14_compile_custom_pass.py`](https://github.com/VisualDust/fhelium/blob/main/examples/14_compile_custom_pass.py)

Example 14 defines a pass in Python, runs it in a compile pipeline ahead of the default CKKS passes, and compiles a function with that pipeline. The pass rewrites `negate(negate(z))` to `z` and `add(z, z)` to `multiply_integer_scalar(z, 2)`. The example reports the operation counts before and after the pipeline, the number of rewrites, and the residue equality of the compiled result with Eager.

## Run

```bash
python examples/14_compile_custom_pass.py
```

## The function

```python
def triple(x):
    y = engine.negate(engine.negate(x))
    return engine.add(engine.add(y, y), x)
```

The captured function has five operations: two `fhelium_ckks.negate`, two `fhelium_ckks.add`, and the return. Both rewrites preserve the arithmetic: $-(-z) = z$ modulo every prime, and $z + z = 2z$ residue for residue. `multiply_integer_scalar` multiplies the residues by an integer without consuming level or changing the actual scale, so the result needs no plaintext and no rescale.

## The pass

```python
class SimplifyAdditions:
    def __init__(self):
        self.rewrites = Counter()

    def __call__(self, module, pass_):
        def visit(op):
            if op.name == "fhelium_ckks.negate":
                source = op.operands[0]
                if isinstance(source, ir.OpResult) and source.owner.operation.name == "fhelium_ckks.negate":
                    op.results[0].replace_all_uses_with(source.owner.operation.operands[0])
                    self.rewrites["negate(negate(z)) -> z"] += 1
            elif op.name == "fhelium_ckks.add" and op.operands[0] == op.operands[1]:
                with ir.InsertionPoint(op), op.location:
                    doubled = ck.MultiplyIntegerScalarOp(op.operands[0], scalar=2)
                op.results[0].replace_all_uses_with(doubled.result)
                self.rewrites["add(z, z) -> 2 z"] += 1
            return ir.WalkResult.ADVANCE

        module.walk(visit)
```

A pipeline entry that is a callable receives the module operation and the pass handle. The pass walks the module through the MLIR Python bindings in `fhelium._mlir`, which also provide the `fhelium_ckks` operation builders. `MultiplyIntegerScalarOp` takes only its operand and the `scalar` attribute: native type inference computes the result type, the operand's state, so the rewrite does not construct value types itself. The pass redirects uses and leaves the replaced operations in place; the canonicalizer that follows erases them because they have no uses and no side effects.

## The pipeline

```python
simplify = SimplifyAdditions()
pipeline = fc.Pipeline((simplify, "func.func(canonicalize)", *fc.default_pipeline().passes))
```

The Python pass and the textual passes run in order in one MLIR PassManager, with the module verified after each pass. The same `pipeline` is passed to `fc.compile`, which runs it on the captured module of each specialization before lowering.

## Output

```text
program         operations  by name
captured        5           {'fhelium_ckks.negate': 2, 'fhelium_ckks.add': 2, 'func.return': 1}
after pipeline  3           {'fhelium_ckks.multiply_integer_scalar': 1, 'fhelium_ckks.add': 1, 'func.return': 1}

rewrite                 count
add(z, z) -> 2 z        1
negate(negate(z)) -> z  1

result                   value
equal residues to Eager  True
max abs error            2.375e-08
```

The rewritten function computes $2x + x$ with one integer-scalar multiplication and one addition. Its compiled result has the same residues as Eager execution of the original function, and the decrypted error against $3x$ is the encryption noise of the input.

[Compose a pass pipeline](../how-to/compose-pass-pipeline.md) describes Python passes and their constraints.
