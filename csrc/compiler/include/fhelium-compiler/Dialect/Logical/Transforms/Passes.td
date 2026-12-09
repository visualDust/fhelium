//===- Passes.td - logical dialect passes ------------------*- tablegen -*-===//

#ifndef FHELIUM_DIALECT_LOGICAL_TRANSFORMS_PASSES
#define FHELIUM_DIALECT_LOGICAL_TRANSFORMS_PASSES

include "mlir/Pass/PassBase.td"

def FactorRotations : Pass<"fhelium-factor-rotations", "::mlir::func::FuncOp"> {
  let summary = "Rotate sums instead of summing rotations";
  let description = [{
    A `fhelium_logical.add` or `subtract` of two single-use `roll`s by the
    same normalized shift becomes one `roll` of the sum, so
    $\mathrm{roll}(x, k) \pm \mathrm{roll}(y, k) = \mathrm{roll}(x \pm y, k)$
    takes one key switch instead of two. With `explicit`, a `fhelium_ckks.add`
    or `subtract` of two single-use `rotate`s with the same key, step and
    options is factored the same way, and a `rotate` whose step is a
    multiple of the slot count is removed. The result differs from the
    unfactored rotations by key-switch noise.
  }];
  let options = [
    Option<"explicitOps", "explicit", "bool", "false",
           "Also factor written fhelium_ckks rotations">
  ];
  let statistics = [
    Statistic<"factored", "factored", "Rotations removed by factoring">
  ];
  let dependentDialects = ["::fhelium::ckks::CKKSDialect"];
}

def PlaceCkksManagement : Pass<"fhelium-place-ckks-management", "::mlir::func::FuncOp"> {
  let summary = "Place relinearization, rescaling and alignment of managed values by the lazy rule";
  let description = [{
    Operations are visited in program order; the results of
    `fhelium_logical` operations are managed values, whose state is a
    component count and whether a rescale is pending. A ciphertext product
    stays three-component and unrescaled, and a plaintext or real-scalar
    product stays unrescaled. Before a product, the operands are
    relinearized and rescaled; before a rotation or sum, the source is
    relinearized; before an addition of a public Tensor or a scalar, it is
    relinearized and rescaled. A join of two operands with equal state adds
    them as they are; otherwise both are relinearized and rescaled and then
    aligned: the operand earlier on the module chain is mod-switched when that gives
    the other's actual scale, and otherwise multiplied by the integer
    $\mathrm{round}(\Delta_b D/(\Delta_a R))$ and rescaled onto the other's
    basis, recording its scale $\Delta_b$. Relinearization and rescaling
    update the managed value, so later uses see the applied state. A use by
    another operation or the function return applies everything pending.
    With `explicit`, written `relinearize` and `rescale` operations (with
    default options) become pending state changes, and written `add`,
    `subtract`, `negate`, `multiply_integer_scalar` and `rotate` follow the
    same rule.
  }];
  let options = [
    Option<"explicitOps", "explicit", "bool", "false",
           "Also defer written relinearizations and rescales">
  ];
  let statistics = [
    Statistic<"relinearized", "relinearized", "Inserted relinearizations">,
    Statistic<"rescaled", "rescaled", "Inserted rescales, including fused relinearize-rescales">,
    Statistic<"aligned", "aligned", "Aligned joins">
  ];
  let dependentDialects = ["::fhelium::ckks::CKKSDialect"];
}

#endif // FHELIUM_DIALECT_LOGICAL_TRANSFORMS_PASSES
