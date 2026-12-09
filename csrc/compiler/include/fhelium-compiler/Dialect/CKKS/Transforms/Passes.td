//===- Passes.td - CKKS passes -----------------------------*- tablegen -*-===//

#ifndef FHELIUM_DIALECT_CKKS_TRANSFORMS_PASSES
#define FHELIUM_DIALECT_CKKS_TRANSFORMS_PASSES

include "mlir/Pass/PassBase.td"

def AssignCkksBases : Pass<"fhelium-assign-ckks-bases", "::mlir::func::FuncOp"> {
  let summary = "Assign CKKS prime bases and align additive joins";
  let description = [{
    Arguments with an unassigned basis receive `entry-basis`. Operations are
    visited in order: an `add`, `subtract` or `multiply` whose operands lie
    on different chain bases applies `mod_switch` to the operand earlier on
    the module chain; an unplaced `encode` takes the basis of the
    ciphertext it is multiplied with or added to; every result type is then
    inferred again from its operands, and a rescale of an assigned value
    moves to the next chain basis. The function signature follows the
    returned values.
  }];
  let options = [
    ListOption<"entryBasis", "entry-basis", "int64_t",
               "Prime ids assigned to arguments whose basis is unassigned">
  ];
  let statistics = [
    Statistic<"retyped", "retyped", "Results whose type changed">,
    Statistic<"switched", "switched", "Inserted mod_switch operations">,
    Statistic<"placed", "placed", "Encodes placed on a consumer basis">
  ];
  let dependentDialects = ["::fhelium::ckks::CKKSDialect"];
}

def AssignCkksScales : Pass<"fhelium-assign-ckks-scales", "::mlir::func::FuncOp"> {
  let summary = "Assign unassigned CKKS actual scales and check scale joins";
  let description = [{
    A value whose scale is `0` has no assigned scale; every other scale is
    an actual scale given by the program and is kept. A ciphertext argument
    on an assigned basis receives `entry-scale` when it is positive and
    otherwise the module chain's default scale of its basis. An encoded
    plaintext without a scale takes the actual scale of the ciphertext it is
    added to, and otherwise the chain's default scale of its basis. Result
    types are then inferred again in program order, so products multiply
    scales and rescales divide by the chain's rescale ratio. An
    `add` or `subtract` of two different assigned scales, or an
    `add_plaintext` whose plaintext scale differs from the ciphertext scale,
    is an error. The function signature follows the returned values.
  }];
  let options = [
    Option<"entryScale", "entry-scale", "double", "0.0",
           "Scale of ciphertext arguments without an assigned scale; 0 uses the chain default">
  ];
  let statistics = [
    Statistic<"assigned", "assigned", "Values that received a scale">,
    Statistic<"retyped", "retyped", "Results whose type changed">
  ];
  let dependentDialects = ["::fhelium::ckks::CKKSDialect"];
}

def SinkModSwitch : Pass<"fhelium-sink-mod-switch", "::mlir::func::FuncOp"> {
  let summary = "Move row-selecting mod_switch operations toward producers";
  let description = [{
    A `mod_switch` onto a subbasis of its source's basis selects rows. When
    its source is a single-use `add`, `subtract`, `negate` or
    `multiply_integer_scalar`, the selection moves onto that operation's
    ciphertext operands, which then operate on the target rows only. Every
    residue of the result is unchanged.
  }];
  let statistics = [
    Statistic<"sunk", "sunk", "mod_switch operations moved onto operands">
  ];
  let dependentDialects = ["::fhelium::ckks::CKKSDialect"];
}

def FusingCse : Pass<"fhelium-cse", "::mlir::func::FuncOp"> {
  let summary = "Eliminate common subexpressions, fusing the locations of merged operations";
  let description = [{
    Runs MLIR's common subexpression elimination (`cse`) on the function.
    When an operation is replaced by an equal earlier one, the location of
    the kept operation becomes the fused location of both, its own first, so
    that the kept operation names every source operation whose work it
    performs.
  }];
  let statistics = [
    Statistic<"merged", "merged", "Operations replaced by an equal operation">,
    Statistic<"erased", "erased", "Dead operations erased">
  ];
}

def RecoverStructuredSums : Pass<"fhelium-recover-structured-sums", "::mlir::func::FuncOp"> {
  let summary = "Recover plaintext-product sums and rotation sums written term by term";
  let description = [{
    An addition tree is a tree of `add` operations whose inner sums have no
    other use; its leaves are the operands that are not inner sums.

    A tree whose leaves are single-use `multiply_plaintext` results of
    NTT/Montgomery ciphertexts in one state, with plaintexts of one actual
    scale and without `strided_sparse` compression, computes
    $y = \sum_t c_t p_t$ and becomes `sum_plaintext_products`. Trees with
    one result type over the same multiset of ciphertexts become one
    operation with `group_count` $G$ and rows in the ciphertext order of the
    first tree, placed before the first use of any of their sums; tree $g$
    is replaced by `select_batch` of item $g$. A tree with an operand defined
    after that position is recovered alone. Every residue of the result is
    unchanged.

    A tree whose leaves include at least two single-use nonzero `rotate`
    results with one key layout, default output domain and exact basis
    conversion, equal remaining options and pairwise distinct sources, and
    whose other leaves have the type of those sources and of the sum, becomes
    `rotation_sum` with the unrotated leaves as zero steps. The rotation sum
    divides the summed key products by $P$ once instead of once per
    rotation, so its result differs from the written sum within the same
    error bound. Rotations of one source stay for `fhelium-hoist-rotations`.

    A tree that meets neither condition is unchanged. Each `add` belongs to
    one tree, so the pass is linear in the number of operations.
  }];
  let statistics = [
    Statistic<"sums", "sums", "Recovered sum_plaintext_products operations">,
    Statistic<"groups", "groups", "Recovered operations with several groups">,
    Statistic<"terms", "terms", "Plaintext products placed in recovered sums">,
    Statistic<"rotationSums", "rotation-sums", "Recovered rotation_sum operations">,
    Statistic<"rotationTerms", "rotation-terms", "Terms placed in recovered rotation sums">
  ];
  let dependentDialects = ["::fhelium::ckks::CKKSDialect"];
}

def GroupPlaintextOperands : Pass<"fhelium-group-plaintext-operands", "::mlir::func::FuncOp"> {
  let summary = "Give the plaintexts of each weighted sum as one operand";
  let description = [{
    A `sum_plaintext_products` with several plaintexts reads them as one
    plaintext whose leading batch axes enumerate its row-major items. When
    the plaintexts are batch items `0, 1, ...` of one value with leading
    axes `[n]`, or items `[g, t]` of one value with leading axes `[G, T]`,
    the sum reads that value, stored as one Tensor. When every plaintext is
    a `material` or a batch item of one and all have one type, the sum reads
    a new `material` of the stacked type named `<function>/plaintexts<k>`
    whose `members` and `items` attributes name the item sources; execution
    binds it as a table of the addresses of the separately stored items,
    unless the sum names a `triton-` implementation, which reads Tensors.
    Other sums are unchanged. Selections and materials that no other
    operation reads are erased. Every residue of every result is unchanged.
  }];
  let statistics = [
    Statistic<"stacked", "stacked", "Sums that read the items' source value">,
    Statistic<"grouped", "grouped", "Sums that read a plaintext table">,
    Statistic<"items", "items", "Plaintexts placed in one operand">
  ];
  let dependentDialects = ["::fhelium::ckks::CKKSDialect"];
}

def SelectKeyLayouts : Pass<"fhelium-select-key-layouts", "::mlir::ModuleOp"> {
  let summary = "Select priced key layouts and basis conversions under operator noise bounds";
  let description = [{
    Read numerics from fhelium.requirement, defaulting to bounded. In
    bitwise mode use the original layouts. In bounded mode choose one candidate layout per source
    basis and supplied layout, and the basis conversion of each key-switch
    operation. Candidates carry operation prices, memory, analytical
    error bounds and their admission rule. Memory prices coordinate the
    per-basis choices. Changed key layouts become material declarations; callers
    provision matching keys before execution.
  }];
  let dependentDialects = ["::fhelium::ckks::CKKSDialect"];
}

def HoistRotations : Pass<"fhelium-hoist-rotations", "::mlir::func::FuncOp"> {
  let summary = "Group rotations of one ciphertext into rotate_many";
  let description = [{
    Nonzero rotations of the same coefficient-domain, standard-residue Q
    ciphertext whose keys share one declared layout and whose key-switch
    options agree become `rotate_many` operations with `use_hoisting`, which
    share one key-switch decomposition of the source. A group is placed
    before the first use of any of its results; operand-free definitions of
    its keys move ahead of it. Groups hold at most `max-group-size`
    rotations, or with 0 the size minimizing the estimated seconds of the
    groups plus workspace bytes times the module's memory price. The
    registered cost provider estimates a size-1 group as the rotation and a
    larger one as its rotate_many, each in the operations it lowers to;
    without a provider the largest fitting size is used. One size applies to
    all groups of a block.
    With `memory-limit`, the size is the largest at which the block's live
    ciphertext bytes, with every group placed and each placement's ModUp
    and accumulator workspace, stay within the limit less the bytes of the
    block's arguments and materials, which stay resident throughout; groups
    are not formed when two rotations do not fit. Ciphertext bytes are
    components × active rows × batch × N × `residue-bytes`.
  }];
  let options = [
    Option<"maxGroupSize", "max-group-size", "int64_t", "0", "Rotations per group; 0 selects the operation cost model">,
    Option<"memoryLimit", "memory-limit", "int64_t", "0", "Device bytes available to the block, including its resident arguments and materials; 0 uses fhelium.requirement or 90% of Target capacity">,
    Option<"residueBytes", "residue-bytes", "int64_t", "4", "Bytes of one residue">
  ];
  let statistics = [
    Statistic<"groups", "groups", "rotate_many groups">,
    Statistic<"rotations", "rotations", "Rotations placed in groups">
  ];
}

def OutlinePreparation : Pass<"fhelium-outline-preparation", "::mlir::ModuleOp"> {
  let summary = "Move the ciphertext-independent slice of each public function into its preparation function";
  let description = [{
    An operation is public when none of its operands depends on a function
    argument; its results depend only on materials and constants. For a
    function `@f`, the public operations that a non-public operation uses,
    with their public operands, move to `@f_prepare`; each such value is
    returned from `@f_prepare` and replaced in `@f` by
    `fhelium_ckks.material` with symbol `prepared_<i>` and the same type.
    Existing `@f_prepare` arguments and operations stay first; the
    function attribute `fhelium_ckks.preparation` of `@f` names it.
    Materials and batch selections of materials stay in `@f`. Private
    functions, such as bootstrap callees, are not outlined.
  }];
  let dependentDialects = ["::fhelium::ckks::CKKSDialect", "::mlir::func::FuncDialect"];
}

#endif // FHELIUM_DIALECT_CKKS_TRANSFORMS_PASSES
