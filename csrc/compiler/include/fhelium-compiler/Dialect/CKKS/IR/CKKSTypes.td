//===- CKKSTypes.td - CKKS value types ---------------------*- tablegen -*-===//
//
// Ciphertext and plaintext types carry their value state as typed
// parameters.
//
//===----------------------------------------------------------------------===//

#ifndef FHELIUM_DIALECT_CKKS_TYPES
#define FHELIUM_DIALECT_CKKS_TYPES

include "fhelium-compiler/Dialect/CKKS/IR/CKKSAttributes.td"

class CKKS_Type<string name, string typeMnemonic> : TypeDef<CKKS_Dialect, name> {
  let mnemonic = typeMnemonic;
}

def CKKS_BasisParameter : EnumParameter<CKKS_ModulusBasis> {
  let defaultValue = "::fhelium::ckks::ModulusBasis::Q";
}

// A bracketed integer list, `[2, 3]`; omitted when empty.
def CKKS_IntegersParameter : OptionalArrayRefParameter<"int64_t"> {
  let parser = "::fhelium::ckks::parseIntegers($_parser)";
  let printer = "::fhelium::ckks::printIntegers($_printer, $_self)";
}

def CKKS_CiphertextType : CKKS_Type<"Ciphertext", "ciphertext"> {
  let summary = "CKKS ciphertext with its value state";
  let description = [{
    A value of `batch_shape` holds one ciphertext per batch index, all
    sharing this state. Its residues are modulo the primes of the Q basis
    `prime_ids` of the module's prime pool, followed for
    `modulus_basis = QP` by the pool primes outside every chain basis. The
    type lists only the Q basis; an Eager QP value lists every row in its
    `prime_ids`. `scale` is the actual scale $\Delta$ of the value. An
    empty `prime_ids` and scale `0` denote a basis and a scale that are not
    assigned yet.
  }];
  let parameters = (ins
    CKKS_IntegersParameter:$prime_ids,
    "::mlir::FloatAttr":$scale,
    EnumParameter<CKKS_Domain>:$domain,
    EnumParameter<CKKS_Residues>:$residues,
    "int64_t":$components,
    CKKS_BasisParameter:$modulus_basis,
    CKKS_IntegersParameter:$batch_shape
  );
  let skipDefaultBuilders = 1;
  let builders = [
    TypeBuilderWithInferredContext<(ins
        "::llvm::ArrayRef<int64_t>":$prime_ids,
        "::mlir::FloatAttr":$scale, "Domain":$domain, "Residues":$residues,
        "int64_t":$components,
        CArg<"ModulusBasis", "ModulusBasis::Q">:$modulus_basis,
        CArg<"::llvm::ArrayRef<int64_t>", "{}">:$batch_shape), [{
      return $_get(scale.getContext(), prime_ids, scale, domain, residues,
                   components, modulus_basis, batch_shape);
    }]>,
    TypeBuilder<(ins "::llvm::ArrayRef<int64_t>":$prime_ids,
        "::mlir::FloatAttr":$scale, "Domain":$domain, "Residues":$residues,
        "int64_t":$components,
        CArg<"ModulusBasis", "ModulusBasis::Q">:$modulus_basis,
        CArg<"::llvm::ArrayRef<int64_t>", "{}">:$batch_shape), [{
      return $_get($_ctxt, prime_ids, scale, domain, residues,
                   components, modulus_basis, batch_shape);
    }]>
  ];
  let assemblyFormat = "`<` struct(params) `>`";
  let extraClassDeclaration = [{
    double getScaleValue() const { return getScale().getValueAsDouble(); }
    /// The same value on the Q basis `primeIds` with actual scale `scale`.
    CiphertextType withBasis(::llvm::ArrayRef<int64_t> primeIds,
                             ::mlir::FloatAttr scale) const;
    CiphertextType withScale(::mlir::FloatAttr scale) const;
    /// The value in `domain`: NTT values hold Montgomery residues,
    /// coefficient values standard residues.
    CiphertextType withDomain(Domain domain) const;
    CiphertextType withComponents(int64_t components) const;
  }];
}

def CKKS_PlaintextType : CKKS_Type<"Plaintext", "plaintext"> {
  let summary = "CKKS plaintext with its value state";
  let description = [{
    An `integer_coefficients` plaintext holds the integers of $m(X)$ before
    RNS reduction for the Q basis `prime_ids`; an `rns` plaintext holds
    residues modulo `prime_ids` and, for `modulus_basis = QP`, the pool
    primes outside every chain basis.
  }];
  let parameters = (ins
    CKKS_IntegersParameter:$prime_ids,
    "::mlir::FloatAttr":$scale,
    EnumParameter<CKKS_Encoding>:$encoding,
    EnumParameter<CKKS_Domain>:$domain,
    EnumParameter<CKKS_Residues>:$residues,
    CKKS_BasisParameter:$modulus_basis,
    CKKS_IntegersParameter:$batch_shape
  );
  let skipDefaultBuilders = 1;
  let builders = [
    TypeBuilderWithInferredContext<(ins
        "::llvm::ArrayRef<int64_t>":$prime_ids,
        "::mlir::FloatAttr":$scale, "Encoding":$encoding, "Domain":$domain,
        "Residues":$residues,
        CArg<"ModulusBasis", "ModulusBasis::Q">:$modulus_basis,
        CArg<"::llvm::ArrayRef<int64_t>", "{}">:$batch_shape), [{
      return $_get(scale.getContext(), prime_ids, scale, encoding, domain,
                   residues, modulus_basis, batch_shape);
    }]>,
    TypeBuilder<(ins "::llvm::ArrayRef<int64_t>":$prime_ids,
        "::mlir::FloatAttr":$scale, "Encoding":$encoding, "Domain":$domain,
        "Residues":$residues,
        CArg<"ModulusBasis", "ModulusBasis::Q">:$modulus_basis,
        CArg<"::llvm::ArrayRef<int64_t>", "{}">:$batch_shape), [{
      return $_get($_ctxt, prime_ids, scale, encoding, domain,
                   residues, modulus_basis, batch_shape);
    }]>
  ];
  let assemblyFormat = "`<` struct(params) `>`";
  let extraClassDeclaration = [{
    double getScaleValue() const { return getScale().getValueAsDouble(); }
    PlaintextType withBasis(::llvm::ArrayRef<int64_t> primeIds,
                            ::mlir::FloatAttr scale) const;
    PlaintextType withScale(::mlir::FloatAttr scale) const;
  }];
}

def CKKS_CompressedPlaintextType
    : CKKS_Type<"CompressedPlaintext", "compressed_plaintext"> {
  let summary = "RNS plaintext stored as repeated compact rows";
  let description = [{
    Each residue row stores `unique_count` values whose expansion to the ring
    dimension follows `layout`: `cyclic` repeats the row, `contiguous`
    repeats each value $N/U$ times, and `strided_sparse` places the values
    $N/U$ apart over a per-row implicit value.
  }];
  let parameters = (ins
    CKKS_IntegersParameter:$prime_ids,
    "::mlir::FloatAttr":$scale,
    EnumParameter<CKKS_Domain>:$domain,
    EnumParameter<CKKS_Residues>:$residues,
    EnumParameter<CKKS_CompressionLayout>:$layout,
    "int64_t":$unique_count,
    CKKS_BasisParameter:$modulus_basis,
    CKKS_IntegersParameter:$batch_shape
  );
  let assemblyFormat = "`<` struct(params) `>`";
  let extraClassDeclaration = [{
    double getScaleValue() const { return getScale().getValueAsDouble(); }
  }];
}

def CKKS_KeyType : CKKS_Type<"Key", "key"> {
  let summary = "Key-switching key and its prime layout";
  let description = [{
    `prime_ids` lists the key's rows in order; digit `i` consists of the Q
    prime ids `digit_ids[digit_offsets[i] : digit_offsets[i + 1]]`. An empty
    `prime_ids` declares the role without a layout.
  }];
  let parameters = (ins
    StringRefParameter<"key role">:$role,
    CKKS_IntegersParameter:$prime_ids,
    CKKS_IntegersParameter:$digit_offsets,
    CKKS_IntegersParameter:$digit_ids
  );
  let skipDefaultBuilders = 1;
  let builders = [
    TypeBuilder<(ins "::llvm::StringRef":$role,
        CArg<"::llvm::ArrayRef<int64_t>", "{}">:$prime_ids,
        CArg<"::llvm::ArrayRef<int64_t>", "{}">:$digit_offsets,
        CArg<"::llvm::ArrayRef<int64_t>", "{}">:$digit_ids), [{
      return $_get($_ctxt, role, prime_ids, digit_offsets, digit_ids);
    }]>
  ];
  let assemblyFormat = "`<` struct(params) `>`";
  let extraClassDeclaration = [{
    int64_t getDigitCount() const {
      return getDigitOffsets().empty() ? 0 : getDigitOffsets().size() - 1;
    }
    ::llvm::ArrayRef<int64_t> digitPrimeIds(int64_t digit) const {
      auto offsets = getDigitOffsets();
      return getDigitIds().slice(offsets[digit],
                                 offsets[digit + 1] - offsets[digit]);
    }
  }];
}

def CKKS_Ciphertext : Type<CPred<"::llvm::isa<::fhelium::ckks::CiphertextType>($_self)">, "ciphertext", "::fhelium::ckks::CiphertextType">;
def CKKS_Plaintext : Type<CPred<"::llvm::isa<::fhelium::ckks::PlaintextType>($_self)">, "plaintext", "::fhelium::ckks::PlaintextType">;
def CKKS_CompressedPlaintext : Type<CPred<"::llvm::isa<::fhelium::ckks::CompressedPlaintextType>($_self)">, "compressed plaintext", "::fhelium::ckks::CompressedPlaintextType">;
def CKKS_Value : AnyTypeOf<[CKKS_Ciphertext, CKKS_Plaintext]>;
def CKKS_AnyPlaintext : AnyTypeOf<[CKKS_Plaintext, CKKS_CompressedPlaintext]>;
def CKKS_AnyValue : AnyTypeOf<[CKKS_Ciphertext, CKKS_Plaintext, CKKS_CompressedPlaintext]>;
def CKKS_Key : Type<CPred<"::llvm::isa<::fhelium::ckks::KeyType>($_self)">, "key", "::fhelium::ckks::KeyType">;

#endif // FHELIUM_DIALECT_CKKS_TYPES
