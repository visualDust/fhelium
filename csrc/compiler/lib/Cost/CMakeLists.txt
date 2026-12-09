# Time and peak-memory model of work graphs and the placement of buffers by
# lifetime. They depend only on the C++ standard library; the _fhelium_cost
# extension and compiler passes call their C++ interface, so they are declared
# as a C API library and linked into the shared library that the Python
# extensions embed.
add_mlir_public_c_api_library(FHEliumCost Model.cpp Placement.cpp
                              PARTIAL_SOURCES_INTENDED)
# Work graphs of compiler IR from the work of their operations.
add_mlir_public_c_api_library(
  FHEliumCostGraph
  Graph.cpp
  Fusion.cpp
  PARTIAL_SOURCES_INTENDED
  DEPENDS
  FHEliumCKKSIncGen
  FHEliumNTTIncGen
  FHEliumRNSIncGen
  LINK_LIBS
  PUBLIC
  FHEliumCost
  FHEliumAnalysis
  FHEliumCKKSDialect
  FHEliumNTTDialect
  FHEliumRNSDialect
  MLIRFuncDialect
  MLIRIR)
