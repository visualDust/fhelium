# Operations and implementations

This index connects each FHElium operation to the code that defines, lowers, and executes it. Operation definitions with their equations and state transitions are the TableGen files in `csrc/compiler/include/fhelium-compiler/Dialect/`: `CKKS/IR/CKKSOps.td` (`fhelium_ckks`), `Logical/IR/LogicalOps.td` (`fhelium_logical`), `RNS/IR/RNSOps.td` (`fhelium_rns`), `NTT/IR/NTTOps.td` (`fhelium_ntt`), `Dist/IR/DistOps.td` (`fhelium_dist`), `Memory/IR/MemoryOps.td` (`fhelium_memory`), and `Exec/IR/ExecOps.td` (`exec`). `fhelium.ir._operations.OPERATIONS` records the effect and the residue structure of every operation that Eager dispatches or the Backend registry resolves, and `OperationBackend().registry.available(name)` lists its implementations; implementation paths below are relative to `fhelium/`. An operation with a *fusable structure* registers the residue structure that `fhelium-fuse-rns` and the Triton code generator read.

## Logical operations

`fhelium_logical.add`, `subtract`, `multiply`, `negate`, `add_scalar`, `multiply_scalar`, `roll`, and `sum` (`LogicalOps.td`, `LogicalDialect.cpp`) express slot arithmetic on ciphertexts and public Tensors whose relinearization, rescaling and alignment are left to `fhelium-place-ckks-management`; `fhelium-lower-logical-to-ckks` (`csrc/compiler/lib/Conversion/LogicalToCKKS/LogicalToCKKS.cpp`) lowers each placed operation to CKKS operations.

## CKKS operations

CKKS operations carry value state in their types and infer result types natively (`csrc/compiler/lib/Dialect/CKKS/IR/CKKSDialect.cpp`). Capture records them from Engine calls (`compile/mlir/_capture.py`), and the interpreter executes each through the Engine method it was captured from (`compile/mlir/_interpret.py`). `fhelium-lower-ckks-to-rns` (`csrc/compiler/lib/Conversion/CKKSToRNS/CKKSToRNS.cpp`) rewrites those marked below into RNS and NTT operations; its `key-switches` option keeps key switches whole, which then run through their whole-operation implementations. Operations without a lowering run through their whole-operation implementation in compiled functions as in Eager.

| Operation | Lowered by `fhelium-lower-ckks-to-rns` | Whole-operation implementations |
| --- | --- | --- |
| `fhelium_ckks.add` | yes |  |
| `fhelium_ckks.add_plaintext` | yes |  |
| `fhelium_ckks.add_scalar` |  | `native-ckks-scalar-arithmetic` (`backend/ckks/scalar.py`) |
| `fhelium_ckks.bootstrap` | becomes `func.call` of its private callee |  |
| `fhelium_ckks.conjugate` | yes | `native-key-switch-streaming` (`backend/ckks/key_switch.py`) |
| `fhelium_ckks.copy` | forwards its operand |  |
| `fhelium_ckks.decode` |  | `native-ckks-decode` (`backend/ckks/codec/_implementation.py`) |
| `fhelium_ckks.decrypt` |  | `native-ckks-decrypt` (`backend/ckks/crypto/_decryption.py`) |
| `fhelium_ckks.encapsulated_modulus_raise` |  | `native-modulus-raise` (`backend/ckks/modulus_raise.py`) |
| `fhelium_ckks.encode` |  | `native-ckks-encode` (`backend/ckks/codec/_implementation.py`) |
| `fhelium_ckks.encrypt` |  | `native-ckks-encrypt` (`backend/ckks/crypto/_encryption.py`) |
| `fhelium_ckks.from_ntt` | yes |  |
| `fhelium_ckks.from_tensors` | outlined into the preparation function |  |
| `fhelium_ckks.grouped_rotation_weighted_sum` |  | `native-grouped-rotation-weighted-sum` (`backend/ckks/rotation/operations.py`) |
| `fhelium_ckks.integer_coefficients_to_rns` |  | `native-ckks-integer-coefficients-to-rns` (`backend/ckks/codec/_implementation.py`) |
| `fhelium_ckks.mod_switch` | yes |  |
| `fhelium_ckks.modulus_raise` |  | `native-modulus-raise` (`backend/ckks/modulus_raise.py`) |
| `fhelium_ckks.multiply` | yes | `native-ct2-convolution` (`backend/ckks/arithmetic.py`) |
| `fhelium_ckks.multiply_integer_scalar` | yes |  |
| `fhelium_ckks.multiply_monomial` | yes |  |
| `fhelium_ckks.multiply_plaintext` | yes |  |
| `fhelium_ckks.multiply_scalar` |  | `native-ckks-scalar-arithmetic` (`backend/ckks/scalar.py`) |
| `fhelium_ckks.negate` | yes |  |
| `fhelium_ckks.prepare_compressed` |  | `native-prepare-compressed-plaintext` (`backend/ckks/codec/_periodic.py`) |
| `fhelium_ckks.reinterpret_scale` | becomes `fhelium_rns.alias` |  |
| `fhelium_ckks.relinearize` | yes | `native-relinearize-streaming` (`backend/ckks/key_switch.py`) |
| `fhelium_ckks.rescale` | yes |  |
| `fhelium_ckks.rotate` | yes | `native-rotate-streaming` (`backend/ckks/rotation/operations.py`) |
| `fhelium_ckks.rotate_many` |  | `native-rotate-many-hoisted` (`backend/ckks/rotation/operations.py`) |
| `fhelium_ckks.rotation_sum` | yes | `native-rotation-sum-aggregate` (`backend/ckks/rotation/operations.py`) |
| `fhelium_ckks.select_batch` |  | `torch-batch` (`backend/ckks/batch.py`) |
| `fhelium_ckks.stack_batch` |  | `torch-batch` (`backend/ckks/batch.py`) |
| `fhelium_ckks.subtract` | yes |  |
| `fhelium_ckks.sum_batch` | yes |  |
| `fhelium_ckks.sum_plaintext_products` | yes |  |
| `fhelium_ckks.switch_key` |  | `native-key-switch-streaming` (`backend/ckks/key_switch.py`) |
| `fhelium_ckks.tensor_call` |  | `torch-tensor` (`backend/torch.py`) |
| `fhelium_ckks.to_montgomery` | yes |  |
| `fhelium_ckks.to_ntt` | yes |  |
| `fhelium_ckks.to_standard` | yes |  |

## RNS and NTT operations

RNS and NTT operations act on residue Tensors; their numerical tables are `fhelium_rns.table` values that linking resolves against the Backend resources of the execution device (`compile/mlir/_link.py`). `fhelium_rns.fused` regions run through the fusion implementation named in their `implementation` attribute, and an operation's own `implementation` attribute selects among its implementations.

| Operation | Effect | Fusable structure | Implementations |
| --- | --- | --- | --- |
| `fhelium_ntt.automorphism` | pure | yes | `native-ntt-automorphism` (`backend/ntt/automorphism.py`) |
| `fhelium_ntt.coefficient_montgomery_to_ntt_montgomery` | pure | yes | `native-ntt` (`backend/ntt/operations.py`) |
| `fhelium_ntt.coefficient_standard_to_ntt_montgomery` | pure | yes | `native-ntt` (`backend/ntt/operations.py`) |
| `fhelium_ntt.ntt_montgomery_to_coefficient_montgomery` | pure | yes | `native-ntt` (`backend/ntt/operations.py`) |
| `fhelium_ntt.ntt_montgomery_to_coefficient_standard` | pure | yes | `native-ntt` (`backend/ntt/operations.py`) |
| `fhelium_rns.add_compressed_plaintext` | pure | yes | `native-compressed-plaintext` (`backend/ckks/arithmetic.py`) |
| `fhelium_rns.add_montgomery_lazy` | pure | yes | `native-montgomery-accumulate` (`backend/rns/operations.py`) |
| `fhelium_rns.add_plaintext` | pure | yes | `native-plaintext-arithmetic` (`backend/rns/operations.py`) |
| `fhelium_rns.add_standard` | pure | yes | `native-rns-linear` (`backend/rns/operations.py`) |
| `fhelium_rns.centered_basis_extend` | pure |  | `native-centered-basis-extension` (`backend/rns/basis_extension.py`) |
| `fhelium_rns.coefficient_automorphism` | pure | yes | `native-coefficient-automorphism` (`backend/rns/automorphism.py`) |
| `fhelium_rns.crt_basis_extend` | pure |  | `native-crt-basis-extension` (`backend/rns/crt.py`) |
| `fhelium_rns.crt_modup_digit` | pure |  | `native-crt-basis-extension` (`backend/rns/crt.py`) |
| `fhelium_rns.extract_component` | pure | yes | `native-rns-structure` (`backend/rns/operations.py`) |
| `fhelium_rns.fused` | pure |  | `triton-fused` (`backend/triton/_pointwise.py`) |
| `fhelium_rns.hybrid_modup_digit` | pure |  | `native-hybrid-modup` (`backend/rns/modup.py`) |
| `fhelium_rns.key_switch_digit_product` | pure | yes | `native-key-switch-digit-product` (`backend/rns/key_product.py`) |
| `fhelium_rns.moddown_add_rescale` | pure | yes | `native-key-switch-moddown` (`backend/rns/moddown.py`) |
| `fhelium_rns.moddown_ntt_qp_to_q` | pure | yes | `native-key-switch-moddown` (`backend/rns/moddown.py`) |
| `fhelium_rns.moddown_qp_to_q` | pure | yes | `native-key-switch-moddown` (`backend/rns/moddown.py`) |
| `fhelium_rns.montgomery_multiply` | pure | yes | `native-montgomery-multiply` (`backend/rns/operations.py`) |
| `fhelium_rns.montgomery_to_standard` | pure | yes | `native-rns-transition` (`backend/rns/operations.py`) |
| `fhelium_rns.montgomery_weighted_sum` | pure |  | `native-montgomery-weighted-sum` (`backend/rns/operations.py`); `triton-montgomery-weighted-sum` (`backend/triton/_weighted_sum.py`) |
| `fhelium_rns.montgomery_weighted_sums` | pure |  | `native-montgomery-weighted-sum` (`backend/rns/operations.py`); `triton-montgomery-weighted-sum` (`backend/triton/_weighted_sum.py`) |
| `fhelium_rns.multiply_compressed_plaintext` | pure | yes | `native-compressed-plaintext` (`backend/ckks/arithmetic.py`) |
| `fhelium_rns.multiply_integer_scalar` | pure |  | `native-ckks-scalar-arithmetic` (`backend/ckks/scalar.py`) |
| `fhelium_rns.multiply_plaintext` | pure | yes | `native-plaintext-arithmetic` (`backend/rns/operations.py`) |
| `fhelium_rns.negate_standard` | pure | yes | `native-rns-linear` (`backend/rns/operations.py`) |
| `fhelium_rns.pack_three_components` | pure | yes | `native-rns-structure` (`backend/rns/operations.py`) |
| `fhelium_rns.pack_two_components` | pure | yes | `native-rns-structure` (`backend/rns/operations.py`) |
| `fhelium_rns.reinterpret_scale` | pure |  | `native-rns-transition` (`backend/rns/operations.py`) |
| `fhelium_rns.rescale` | pure | yes | `native-rescale` (`backend/rns/rescale.py`) |
| `fhelium_rns.restrict_basis` | pure |  | `native-rns-transition` (`backend/rns/operations.py`) |
| `fhelium_rns.rounded_trailing_quotient` | pure |  | `native-key-switch-moddown` (`backend/rns/moddown.py`) |
| `fhelium_rns.scale_and_pad_rows` | pure |  | `native-rns-structure` (`backend/rns/operations.py`) |
| `fhelium_rns.slice_rows` | pure |  | `native-rns-structure` (`backend/rns/operations.py`) |
| `fhelium_rns.standard_to_montgomery` | pure | yes | `native-rns-transition` (`backend/rns/operations.py`) |
| `fhelium_rns.subtract_standard` | pure | yes | `native-rns-linear` (`backend/rns/operations.py`) |
| `fhelium_rns.sum_standard_batch` | pure |  | `native-batch-sum` (`backend/rns/operations.py`) |
| `fhelium_rns.tensor_product` | pure | yes | `native-tensor-product` (`backend/rns/operations.py`) |

## Distributed and memory operations

| Operation | Effect | Implementations |
| --- | --- | --- |
| `fhelium_dist.all_reduce_add_ciphertext` | opaque | `torch-ciphertext-all-reduce` (`backend/distributed/operations.py`) |
| `fhelium_dist.broadcast` | opaque | `torch-broadcast` (`backend/distributed/operations.py`) |
| `fhelium_dist.group_size` | pure | `torch-process-group-query` (`backend/distributed/operations.py`) |
| `fhelium_dist.rank` | pure | `torch-process-group-query` (`backend/distributed/operations.py`) |
| `fhelium_memory.transfer` | pure | `torch-memory-transfer` (`backend/memory/operations.py`) |


Process groups are materials of type `!fhelium_dist.group`; the collective implementations read the bound group when the schedule runs and keep the cross-rank order of collectives.

## Exec operations

The `exec` dialect is the lowered form of fragments and specializations: buffers, host registers, operator calls, kernel launches, views, allocations, copies, collectives, Python calls, and structured `scf.for` and `scf.if` control flow. `fhelium/backend/lowering.py:ExecBuilder` records it, `fhelium/backend/schedule.py` and `csrc/compiler/lib/Schedule/ScheduleTranslation.cpp` translate it into Runner schedules, and `SchedulePlanning.cpp` plans their storage, transfers, and Graph segments.

## Continue

- [Operation registration and implementation selection](./operation-registration-and-selection.md)
- [Dialects, capture, and passes](./ir-capture-and-passes.md)
- [Values, operation semantics, and Eager dispatch](./compiler-state-and-eager-execution.md)
- [Distributed internals](./distributed-internals.md)
