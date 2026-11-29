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

def CKKS_ChainAttr : AttrDef<CKKS_Dialect, "Chain"> {
  let mnemonic = "chain";
  let summary = "RNS modulus chain of a CKKS configuration";
  let description = [{
    Prime id `i < |q_moduli|` names Q prime `q_moduli[i]`; id
    `|q_moduli| + j` names P prime `p_moduli[j]`, the order of the
    configuration's complete QP prime sequence. The Q basis at depth `d` is
    `basis_ids[basis_offsets[d] : basis_offsets[d + 1]]`. `scales[d]` is the
    default scale of values created at depth `d` without a scale;
    `rescale_divisors[d]` is the binary64 value of the rescale ratio
    $\rho_d = D_d/R_d$ from depth `d` to `d + 1`. The ring is
    $\mathbb{Z}[X]/(X^N+1)$ with $N$ = `ring_dimension`; slot rotations use
    powers of `galois_generator`.
  }];
  let parameters = (ins
    "::mlir::DenseI64ArrayAttr":$q_moduli,
    "::mlir::DenseI64ArrayAttr":$p_moduli,
    "::mlir::DenseI64ArrayAttr":$basis_offsets,
    "::mlir::DenseI64ArrayAttr":$basis_ids,
    CKKS_F64ArrayParameter:$scales,
    CKKS_F64ArrayParameter:$rescale_divisors,
    "int64_t":$ring_dimension,
    "int64_t":$galois_generator
  );
  let assemblyFormat = "`<` struct(params) `>`";
  let extraClassDeclaration = [{
    int64_t getMaxDepth() const { return getScales().size() - 1; }
    int64_t getPCount() const { return getPModuli().size(); }
    /// Ordered Q prime ids active at `depth`.
    ::llvm::ArrayRef<int64_t> primeIds(int64_t depth) const;
    /// Whether the basis at `target` is contained in the basis at `source`.
    bool isSubbasis(int64_t source, int64_t target) const;
    /// Modulus of prime id `id` in the complete QP sequence.
    int64_t modulus(int64_t id) const;
  }];
}

#endif // FHELIUM_DIALECT_CKKS_ATTRIBUTES
