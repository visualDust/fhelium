set(LLVM_TARGET_DEFINITIONS Passes.td)
mlir_tablegen(Passes.h.inc -gen-pass-decls -name FHEliumConversion)
add_public_tablegen_target(FHEliumConversionPassIncGen)
