//===- CKKSAttributes.td - CKKS enumerations and attributes ---*- tablegen -*-===//

#ifndef FHELIUM_DIALECT_CKKS_ATTRIBUTES
#define FHELIUM_DIALECT_CKKS_ATTRIBUTES

include "fhelium-compiler/Dialect/CKKS/IR/CKKSDialect.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/BuiltinAttributes.td"
include "mlir/IR/EnumAttr.td"

def CKKS_Domain : I32EnumAttr<"Domain", "polynomial domain", [
  I32EnumAttrCase<"coefficient", 0>,
  I32EnumAttrCase<"ntt", 1>
]> {
  let cppNamespace = "::fhelium::ckks";
  let genSpecializedAttr = 0;
}

def CKKS_Residues : I32EnumAttr<"Residues", "residue representation", [
  I32EnumAttrCase<"standard", 0>,
  I32EnumAttrCase<"montgomery", 1>
]> {
  let cppNamespace = "::fhelium::ckks";
  let genSpecializedAttr = 0;
}

def CKKS_Encoding : I32EnumAttr<"Encoding", "plaintext encoding", [
  I32EnumAttrCase<"integer_coefficients", 0>,
  I32EnumAttrCase<"rns", 1>
]> {
  let cppNamespace = "::fhelium::ckks";
  let genSpecializedAttr = 0;
}

def CKKS_ModulusBasis : I32EnumAttr<"ModulusBasis", "modulus basis", [
  I32EnumAttrCase<"Q", 0>,
  I32EnumAttrCase<"QP", 1>
]> {
  let cppNamespace = "::fhelium::ckks";
  let genSpecializedAttr = 0;
}

def CKKS_CompressionLayout : I32EnumAttr<"CompressionLayout",
    "expansion of a compressed plaintext row", [
  I32EnumAttrCase<"cyclic", 0>,
  I32EnumAttrCase<"contiguous", 1>,
  I32EnumAttrCase<"strided_sparse", 2>
]> {
  let cppNamespace = "::fhelium::ckks";
  let genSpecializedAttr = 0;
}

//===----------------------------------------------------------------------===//
// Attributes
//===----------------------------------------------------------------------===//

// Binary64 values printed in their shortest round-trip decimal form, so that
// text and bytecode keep every bit.
def CKKS_F64ArrayParameter
    : AttrParameter<"::mlir::DenseF64ArrayAttr", "binary64 values"> {
  let printer = [{
    $_printer << '[';
    ::llvm::interleaveComma($_self.asArrayRef(), $_printer, [&](double value) {
      $_printer.printFloat(::llvm::APFloat(value));
    });
    $_printer << ']';
  }];
  let parser = [{
    [&]() -> ::mlir::FailureOr<::mlir::DenseF64ArrayAttr> {
      ::llvm::SmallVector<double> values;
      if (::mlir::failed($_parser.parseCommaSeparatedList(
              ::mlir::AsmParser::Delimiter::Square, [&]() -> ::mlir::ParseResult {
                double value;
                if ($_parser.parseFloat(value))
                  return ::mlir::failure();
                values.push_back(value);
                return ::mlir::success();
              })))
        return ::mlir::failure();
      return ::mlir::DenseF64ArrayAttr::get($_parser.getContext(), values);
    }()
  }];
}

def CKKS_PrimesAttr : AttrDef<CKKS_Dialect, "Primes"> {
  let mnemonic = "primes";
  let summary = "Prime pool and ring of a CKKS program";
  let description = [{
    Prime id `i` names `moduli[i]`; value and key types list their rows by
    prime id. The ring is $\mathbb{Z}[X]/(X^N+1)$ with $N$ =
    `ring_dimension`; slot rotations use powers of the Galois generator 5.
    A module carries its pool as the `fhelium_ckks.primes` attribute.
  }];
  let parameters = (ins
    "::mlir::DenseI64ArrayAttr":$moduli,
    "int64_t":$ring_dimension
  );
  let assemblyFormat = "`<` struct(params) `>`";
}

def CKKS_ChainAttr : AttrDef<CKKS_Dialect, "Chain"> {
  let mnemonic = "chain";
  let summary = "Default modulus chain of a CKKS program";
  let description = [{
    Basis of level `i` of the chain is the increasing prime-id list
    `basis_ids[basis_offsets[i] : basis_offsets[i + 1]]`. `scales[i]` is
    the default scale of values placed on basis `i` without a scale;
    `rescale_divisors[i]` is the binary64 value of the rescale ratio
    $\rho_i = D_i/R_i$ from level `i` to `i - 1`, where $D_i$ and $R_i$ are
    the products of the primes the transition drops and restores.
    `auxiliary_ids[auxiliary_offsets[i] : auxiliary_offsets[i + 1]]`, when
    present, lists the auxiliary primes of the default key layout of basis
    `i`. A module carries its chain as the `fhelium_ckks.chain` attribute;
    placement and scale assignment follow it, and a QP value holds the rows
    of its Q basis followed by the pool primes outside every chain basis.
  }];
  let parameters = (ins
    "::mlir::DenseI64ArrayAttr":$basis_offsets,
    "::mlir::DenseI64ArrayAttr":$basis_ids,
    CKKS_F64ArrayParameter:$scales,
    CKKS_F64ArrayParameter:$rescale_divisors,
    OptionalParameter<"::mlir::DenseI64ArrayAttr">:$auxiliary_offsets,
    OptionalParameter<"::mlir::DenseI64ArrayAttr">:$auxiliary_ids
  );
  let assemblyFormat = "`<` struct(params) `>`";
  let extraClassDeclaration = [{
    int64_t size() const { return getScales().size(); }
    /// Prime ids of chain basis `index`.
    ::llvm::ArrayRef<int64_t> basis(int64_t index) const;
    /// Level of the basis `ids` on the chain, or nullopt.
    std::optional<int64_t> level(::llvm::ArrayRef<int64_t> ids) const;
  }];
}

#endif // FHELIUM_DIALECT_CKKS_ATTRIBUTES
