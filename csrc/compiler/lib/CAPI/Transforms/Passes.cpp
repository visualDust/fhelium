#include "fhelium-compiler-c/Passes.h"

#include "fhelium-compiler/Conversion/Passes.h"
#include "fhelium-compiler/Dialect/CKKS/Transforms/Passes.h"
#include "fhelium-compiler/Dialect/Logical/Transforms/Passes.h"
#include "fhelium-compiler/Dialect/RNS/Transforms/Passes.h"

void fheliumRegisterCompilerPasses(void) {
  fhelium::registerFHEliumLogicalPasses();
  fhelium::registerLowerLogicalToCkks();
  fhelium::registerAssignCkksDepths();
  fhelium::registerAssignCkksScales();
  fhelium::registerSinkModSwitch();
  fhelium::registerOutlinePreparation();
}

void fheliumRegisterBackendPasses(void) {
  fhelium::registerLowerCkksToRns();
  fhelium::registerHoistRotations();
  fhelium::registerRecoverStructuredSums();
  fhelium::registerGroupPlaintextOperands();
  fhelium::registerFHEliumRNSPasses();
}
