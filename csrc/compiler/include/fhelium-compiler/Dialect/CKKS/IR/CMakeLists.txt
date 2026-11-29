set(LLVM_TARGET_DEFINITIONS CKKSOps.td)
mlir_tablegen(CKKSDialect.h.inc -gen-dialect-decls -dialect=fhelium_ckks)
mlir_tablegen(CKKSDialect.cpp.inc -gen-dialect-defs -dialect=fhelium_ckks)
mlir_tablegen(CKKSOps.h.inc -gen-op-decls)
mlir_tablegen(CKKSOps.cpp.inc -gen-op-defs)
mlir_tablegen(CKKSTypes.h.inc -gen-typedef-decls -typedefs-dialect=fhelium_ckks)
mlir_tablegen(CKKSTypes.cpp.inc -gen-typedef-defs
              -typedefs-dialect=fhelium_ckks)
mlir_tablegen(CKKSAttrs.h.inc -gen-attrdef-decls -attrdefs-dialect=fhelium_ckks)
mlir_tablegen(CKKSAttrs.cpp.inc -gen-attrdef-defs
              -attrdefs-dialect=fhelium_ckks)
mlir_tablegen(CKKSEnums.h.inc -gen-enum-decls)
mlir_tablegen(CKKSEnums.cpp.inc -gen-enum-defs)
add_public_tablegen_target(FHEliumCKKSIncGen)
