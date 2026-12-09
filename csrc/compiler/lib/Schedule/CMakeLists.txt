# Translation of exec functions into Runner schedules and their storage and
# Graph-segment planning. The _fhelium_schedule extension calls this C++
# interface directly, so it is declared as a C API library and linked into the
# shared library that the Python extensions embed.
add_mlir_public_c_api_library(
  FHEliumSchedule
  ScheduleTranslation.cpp
  SchedulePlanning.cpp
  DEPENDS
  FHEliumExecIncGen
  LINK_LIBS
  PUBLIC
  FHEliumCost
  FHEliumExecDialect
  MLIRIR
  MLIRParser
  MLIRFuncDialect
  MLIRSCFDialect
  MLIRArithDialect)
