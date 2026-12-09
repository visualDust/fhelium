//===- CKKSDialect.td - FHElium CKKS dialect ---------------*- tablegen -*-===//

#ifndef FHELIUM_DIALECT_CKKS_DIALECT
#define FHELIUM_DIALECT_CKKS_DIALECT

include "mlir/IR/OpBase.td"

def CKKS_Dialect : Dialect {
  let name = "fhelium_ckks";
  let summary = "CKKS values and operations over RNS prime bases";
  let description = [{
    A ciphertext has residues modulo the primes of its Q basis, a list of
    prime ids of the module's `fhelium_ckks.primes` pool. Its type records
    the basis, actual scale $\Delta$, polynomial domain, residue
    representation and component count.
  }];
  let cppNamespace = "::fhelium::ckks";
  let useDefaultAttributePrinterParser = 1;
  let useDefaultTypePrinterParser = 1;
  let extraClassDeclaration = [{
    void registerTypes();
    void registerAttributes();
  }];
}

#endif // FHELIUM_DIALECT_CKKS_DIALECT
