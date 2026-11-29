set(LLVM_TARGET_DEFINITIONS DistOps.td)
mlir_tablegen(DistDialect.h.inc -gen-dialect-decls -dialect=fhelium_dist)
mlir_tablegen(DistDialect.cpp.inc -gen-dialect-defs -dialect=fhelium_dist)
mlir_tablegen(DistTypes.h.inc -gen-typedef-decls -typedefs-dialect=fhelium_dist)
mlir_tablegen(DistTypes.cpp.inc -gen-typedef-defs
              -typedefs-dialect=fhelium_dist)
mlir_tablegen(DistOps.h.inc -gen-op-decls)
mlir_tablegen(DistOps.cpp.inc -gen-op-defs)
add_public_tablegen_target(FHEliumDistIncGen)
