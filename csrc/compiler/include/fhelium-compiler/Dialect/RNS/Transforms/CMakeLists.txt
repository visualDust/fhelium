set(LLVM_TARGET_DEFINITIONS Passes.td)
mlir_tablegen(Passes.h.inc -gen-pass-decls -name FHEliumRNS)
add_public_tablegen_target(FHEliumRNSPassIncGen)
