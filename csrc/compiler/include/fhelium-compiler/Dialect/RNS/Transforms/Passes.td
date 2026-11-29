//===- Passes.td - RNS passes ------------------------------*- tablegen -*-===//

#ifndef FHELIUM_DIALECT_RNS_TRANSFORMS_PASSES
#define FHELIUM_DIALECT_RNS_TRANSFORMS_PASSES

include "mlir/Pass/PassBase.td"

def FuseRns : Pass<"fhelium-fuse-rns", "::mlir::func::FuncOp"> {
  let summary = "Group RNS and NTT operations into generated-kernel regions";
  let description = [{
    Within each window between key switches and the automorphism and ModDown
    stages of lowered key switches, RNS and NTT operations
    are scheduled in dependency order, preferring the earliest ready
    operation that extends the current region. A region holds operations
    on one prime basis; NTT transforms are anchors, at most `max-anchors`
    per region, and a region with anchors keeps one batch shape across
    its escaping results and transform inputs. Regions with arithmetic and at least `min-operations` operations (a
    tensor product counts two) become `fhelium_rns.fused` operations whose `implementation` is
    `triton-ntt-fused` with anchors and `triton-rns-fused` otherwise.
  }];
  let options = [
    Option<"maxAnchors", "max-anchors", "int64_t", "8", "NTT transforms per region">,
    Option<"minOperations", "min-operations", "int64_t", "2", "Computational operations of the smallest region">,
    Option<"includeNtt", "include-ntt", "bool", "true", "Admit NTT transforms into regions">
  ];
  let statistics = [
    Statistic<"regions", "regions", "Fused regions">,
    Statistic<"fused", "fused", "Operations inside fused regions">
  ];
}

#endif // FHELIUM_DIALECT_RNS_TRANSFORMS_PASSES
