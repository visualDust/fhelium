//===- CKKSDialect.td - FHElium CKKS dialect ---------------*- tablegen -*-===//

#ifndef FHELIUM_DIALECT_CKKS_DIALECT
#define FHELIUM_DIALECT_CKKS_DIALECT

include "mlir/IR/OpBase.td"

def CKKS_Dialect : Dialect {
  let name = "fhelium_ckks";
  let summary = "CKKS values and operations over an RNS modulus chain";
  let description = [{
    A ciphertext at depth $d$ has residues modulo the Q primes of the
    chain's basis at $d$. Its type records depth, actual scale $\Delta$,
    polynomial domain, residue representation and component count.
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
