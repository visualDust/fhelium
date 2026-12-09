//===- Passes.td - FHElium dialect conversions -------------*- tablegen -*-===//

#ifndef FHELIUM_CONVERSION_PASSES
#define FHELIUM_CONVERSION_PASSES

include "mlir/Pass/PassBase.td"

def LowerLogicalToCkks : Pass<"fhelium-lower-logical-to-ckks", "::mlir::func::FuncOp"> {
  let summary = "Lower logical slot arithmetic to CKKS operations one to one";
  let description = [{
    Each operation keeps its operands' state: `add`/`subtract` of two
    ciphertexts becomes `fhelium_ckks.add`/`subtract`; a public Tensor is
    encoded on the ciphertext's basis at its actual scale and added as an RNS
    Montgomery plaintext ($x - t = -(-x + t)$). A ciphertext product becomes
    NTT conversions and `multiply`; a Tensor product encodes at the chain's
    default scale of the basis and multiplies in the NTT domain; an f64 scalar
    becomes `multiply_scalar` at the default scale and an integer
    `multiply_integer_scalar`. `roll` by `shift` becomes `rotate` with the
    material `rotation_key_<step>` of the normalized step, and `sum`
    $\log_2 S$ additions of such rotations by $1, 2, \ldots, S/2$. No
    relinearization or rescale is inserted; fhelium-place-ckks-management
    places them first.
  }];
  let dependentDialects = ["::fhelium::ckks::CKKSDialect"];
}

def LowerCkksToRns : Pass<"fhelium-lower-ckks-to-rns", "::mlir::func::FuncOp"> {
  let summary = "Lower CKKS arithmetic and representation transitions to RNS and NTT operations";
  let description = [{
    Ciphertext addition, subtraction, negation and products, plaintext
    arithmetic, NTT transitions, residue conversion, rescale and subbasis
    mod_switch become `fhelium_rns`/`fhelium_ntt` operations. Each lowered
    operation reads `fhelium_rns.table` values described by prime ids of the
    module's `fhelium_ckks.primes` pool: the RNS parameters of the result
    prime ids, the operand tables of the NTT context, and the rational
    rescale tables from the source basis to the result basis. Equal descriptions
    share one table value at the function entry. `copy` is replaced by its
    source, `reinterpret_scale` by an alias, and `sum_plaintext_products`
    by a Montgomery weighted sum.

    With `key-switches`, rotations of coefficient ciphertexts and
    relinearizations with rescale of NTT ciphertexts become hybrid key
    switches over the key's digits: per active digit a ModUp to QP, a
    forward transform and the digit-key product, accumulated lazily; then
    the P quotient (rotation) or the joint P and Q-group quotient
    (relinearization). Their tables are `key_switch` table groups of the
    source basis and key layout, and the rotation's automorphism reads the
    `galois` tables of its step. Other key switches (`rotate_many`,
    `conjugate`, NTT-input rotations, key layouts that are not declared)
    stay whole operations.
  }];
  let options = [
    Option<"keySwitches", "key-switches", "bool", "true", "Lower key switches to RNS and NTT operations">
  ];
  let statistics = [
    Statistic<"lowered", "lowered", "Lowered CKKS operations">,
    Statistic<"tables", "tables", "Distinct table values">
  ];
  let dependentDialects = ["::fhelium::rns::RNSDialect",
                           "::fhelium::ntt::NTTDialect"];
}

#endif // FHELIUM_CONVERSION_PASSES
