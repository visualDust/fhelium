set(LLVM_TARGET_DEFINITIONS Passes.td)
mlir_tablegen(Passes.h.inc -gen-pass-decls -name FHEliumCKKS)
add_public_tablegen_target(FHEliumCKKSPassIncGen)
