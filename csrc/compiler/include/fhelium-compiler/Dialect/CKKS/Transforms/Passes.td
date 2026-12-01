//===- Passes.td - CKKS passes -----------------------------*- tablegen -*-===//

#ifndef FHELIUM_DIALECT_CKKS_TRANSFORMS_PASSES
#define FHELIUM_DIALECT_CKKS_TRANSFORMS_PASSES

include "mlir/Pass/PassBase.td"

def AssignCkksDepths : Pass<"fhelium-assign-ckks-depths", "::mlir::func::FuncOp"> {
  let summary = "Assign CKKS depths and scales and align additive joins";
  let description = [{
    Arguments with unassigned depth receive `entry-depth` and the chain's
    default scale there. Operations are visited in order: an `add` or
    `subtract` whose operand depths differ applies `mod_switch` to the
    lower-depth operand; an unplaced `encode` takes the depth of the
    ciphertext it is multiplied with and the default scale at that depth;
    every result type is then inferred again from its operands. The function
    signature follows the returned values.
  }];
  let options = [
    Option<"entryDepth", "entry-depth", "int64_t", "-1",
           "Depth assigned to arguments whose depth is unassigned">
  ];
  let statistics = [
    Statistic<"retyped", "retyped", "Results whose type changed">,
    Statistic<"switched", "switched", "Inserted mod_switch operations">,
    Statistic<"placed", "placed", "Encodes placed at a consumer depth">
  ];
  let dependentDialects = ["::fhelium::ckks::CKKSDialect"];
}

def AssignCkksScales : Pass<"fhelium-assign-ckks-scales", "::mlir::func::FuncOp"> {
  let summary = "Assign unassigned CKKS actual scales and check scale joins";
  let description = [{
    A value whose scale is `0` has no assigned scale; every other scale is
    an actual scale given by the program and is kept. A ciphertext argument
    at an assigned depth receives `entry-scale` when it is positive and
    otherwise the default scale of its chain at its depth. An encoded
    plaintext without a scale takes the actual scale of the ciphertext it is
    added to, and otherwise the default scale of its chain at its depth.
    Result types are then inferred again in program order, so products
    multiply scales and rescales divide by the chain's rescale ratio. An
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

def HoistRotations : Pass<"fhelium-hoist-rotations", "::mlir::func::FuncOp"> {
  let summary = "Group rotations of one ciphertext into rotate_many";
  let description = [{
    Nonzero rotations of the same coefficient-domain, standard-residue Q
    ciphertext whose keys share one declared layout and whose key-switch
    options agree become `rotate_many` operations with `use_hoisting`, which
    share one key-switch decomposition of the source. A group is placed
    before the first use of any of its results; operand-free definitions of
    its keys move ahead of it. Groups hold at most `max-group-size`
    rotations, or with 0 the size at which doubling it saves less than 5% of
    the per-rotation ring-row traffic: with $L$ active Q rows, $D$ active
    digits and $K$ key rows, the shared part moves $F = L + 5DK$ rows and
    each rotation $r = 3DK + 4K + 6L$. One size applies to all groups of a
    block (the traffic size of its first group, at most its longest group).
    With `memory-limit`, the size is the largest at which the block's live
    ciphertext bytes, with every group placed and each placement's ModUp
    and accumulator workspace, stay within the limit; groups are not formed
    when two rotations do not fit. Ciphertext bytes are components × active
    rows × batch × N × `residue-bytes`.
  }];
  let options = [
    Option<"maxGroupSize", "max-group-size", "int64_t", "0", "Rotations per group; 0 selects the traffic model">,
    Option<"memoryLimit", "memory-limit", "int64_t", "0", "Bytes available to live ciphertexts; 0 imposes no bound">,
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
