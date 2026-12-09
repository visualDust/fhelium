//===- Passes.td - RNS passes ------------------------------*- tablegen -*-===//

#ifndef FHELIUM_DIALECT_RNS_TRANSFORMS_PASSES
#define FHELIUM_DIALECT_RNS_TRANSFORMS_PASSES

include "mlir/Pass/PassBase.td"

def FuseRns : Pass<"fhelium-fuse-rns", "::mlir::func::FuncOp"> {
  let summary = "Group RNS and NTT operations into generated-kernel regions";
  let description = [{
    Operations are chosen one at a time among those whose operands exist, in program order. An open region takes the earliest ready operation that a generated kernel can evaluate and that reads one of the region's results, together with component selections and packs, when the Triton code generator plans the region within its capability and every planned kernel within the Montgomery-site limit selected by the `sites` option (72 by default); otherwise the region closes. An arithmetic operation that no region joins then joins, with the component selections and packs outside regions that produce its operands, the earliest region or group that reads one of their operands, when their operands are defined before that region's or group's last member, their other readers follow it and the plan admits them; otherwise it starts a group. Regions and groups of at least two arithmetic operations become `fhelium_rns.fused` operations of implementation `triton-fused`, and the operations take the chosen order. The cost provider registered with the context supplies the residue width and NTT algorithm of the plans; without one no region forms.
  }];
  let options = [
    Option<"sites", "sites", "int64_t", "72",
           "Maximum Montgomery sites per generated kernel of a formed region">
  ];
  let statistics = [
    Statistic<"regions", "regions", "Fused regions">,
    Statistic<"fused", "fused", "Operations inside fused regions">
  ];
}

#endif // FHELIUM_DIALECT_RNS_TRANSFORMS_PASSES
