#include "fhelium-compiler-c/Passes.h"

#include "fhelium-compiler/Conversion/Passes.h"
#include "fhelium-compiler/Dialect/CKKS/Transforms/Passes.h"
#include "fhelium-compiler/Dialect/Logical/Transforms/Passes.h"
#include "fhelium-compiler/Dialect/RNS/Transforms/Passes.h"

void fheliumRegisterCompilerPasses(void) {
  fhelium::registerFHEliumLogicalPasses();
  fhelium::registerLowerLogicalToCkks();
  fhelium::registerAssignCkksBases();
  fhelium::registerAssignCkksScales();
  fhelium::registerSinkModSwitch();
  fhelium::registerFusingCse();
  fhelium::registerOutlinePreparation();
}

void fheliumRegisterBackendPasses(void) {
  fhelium::registerLowerCkksToRns();
  fhelium::registerHoistRotations();
  fhelium::registerSelectKeyLayouts();
  fhelium::registerRecoverStructuredSums();
  fhelium::registerGroupPlaintextOperands();
  fhelium::registerFHEliumRNSPasses();
}
