add_mlir_dialect_library(
  FHEliumDistDialect
  DistDialect.cpp
  DEPENDS
  FHEliumDistIncGen
  LINK_LIBS
  PUBLIC
  MLIRIR)
