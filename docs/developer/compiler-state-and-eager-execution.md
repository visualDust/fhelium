# Values, operation semantics, and Eager dispatch

Eager evaluates individual CKKS operations over public values. An `Engine` owns a CKKS configuration and lazily prepared device services; its methods calculate result metadata and dispatch Tensor payloads without constructing an IR. This page traces the value-state and direct-call mechanism. The [architecture overview](engine-native-stack.md) places it alongside compiled execution.

## What gives a Tensor its CKKS meaning?

`fhelium.values` defines `Ciphertext`, `Plaintext`, `CompressedPlaintext`, and key values. Their Tensor storage is interpreted through polynomial domain, residue representation, ordered `prime_ids`, and modulus basis. Ciphertexts and plaintexts additionally carry an actual scale; their `prime_ids` name the Q basis in the prime pool. Ciphertext component count describes the polynomial in the secret key; it is independent of the batch axes.

For a ciphertext with components $c_i$, decryption evaluates $\sum_i c_i s^i$ modulo the active basis. Scale $\Delta$ relates that encoded polynomial to the approximate message. Tensor shape alone cannot establish the scale or the meaning of a prime row. Equal row counts do not establish equal ordered primes.

`values/state.py` and the value classes describe public state. `ir/ckks_state.py` implements operation-specific metadata equations shared with symbolic Eager capture. `CkksParameters` supplies mathematical parameters alongside that per-value state.

## Which transitions belong to an operation?

For compatible operands at one level, addition preserves scale and active rows. Multiplication multiplies scales. Multiplying two two-component ciphertexts produces

$$
(c_0,c_1,c_2)=(a_0b_0,\ a_0b_1+a_1b_0,\ a_1b_1),\qquad \Delta_c=\Delta_a\Delta_b.
$$

The polynomial product is implemented in NTT/Montgomery form. Relinearization reduces three components to two using a supplied evaluation key; its output keeps the represented basis and scale. The [arithmetic article](multiplication-keyswitch-rescale.md) gives the key-switch decomposition and rounding equations.

Rescale from level $d$ to $d+1$ drops the primes $D_d=B_d\setminus B_{d+1}$, introduces $R_d=B_{d+1}\setminus B_d$, and divides by $\rho_d=\prod D_d/\prod R_d$. It advances level, records the prime IDs of $B_{d+1}$, and changes scale to $\Delta/\rho_d$. Domain-specific implementations preserve the requested coefficient/standard or NTT/Montgomery result representation. A level transition can remove and introduce several primes.

Modulus restriction selects a target basis contained in the source basis without performing the rescale quotient; a target basis outside the source basis is reached by an integer multiplication followed by one rescale. Reinterpreting scale changes the represented message interpretation without changing residue bytes. These are distinct operations with distinct state transitions.

## How does an Engine call reach arithmetic?

```text
Engine method in eager/_engine.py
  → public input adaptation and CKKS metadata equations
  → _EagerOperationDispatcher in eager/_operation_dispatch.py
  → OperationInvocation and registry-selected implementation
  → Tensor arithmetic with numerical operands and bound handles
  → public value construction or in-place replacement
```

`OperationInvocation` carries an operation class, operand/result counts, and attributes needed by the implementation. `_EagerOperationDispatcher` caches invocations and resolved direct calls using operation metadata. Its `_prepare_call` resolves non-Tensor requirements from device services; numerical parameters, transform tables, and key payloads are passed as Tensor operands.

The chosen operation class identifies the computation being executed. A whole CKKS implementation can compose native RNS/NTT arithmetic internally. Lower-level operations can also be dispatched directly. Registry lookup selects an implementation of the requested operation.

An in-place Engine method computes the new state, performs arithmetic, then updates the public value. Metadata is committed after successful execution. Native mutation and storage aliasing follow the called operator's contract.

## Who selects placement and key storage?

Factories follow PyTorch defaults unless a device is supplied. An Engine has no default-device ownership. Operations on materialized values follow operand placement and select the corresponding lazy device services. Public conversion methods with a device argument may perform their documented transfer; ordinary arithmetic requires compatible operand placement.

`Engine._evaluation_key` (`eager/_engine.py`) selects a key of the requested role, rotation step, Q rows and device from `engine.keys`, caches the selection per set version, and otherwise replicates (opt-in) or generates one and adds it to the set; each key is validated once when it enters use. `eager/_operators.py` implements Ciphertext operators: the pending state, the materialization of pending values and scale alignment. A direct dispatch cache retains prepared implementation and handle objects.

## How does capture reuse these semantics?

While `fhelium.compile.mlir.capture` runs a function, the Engine's capture hook routes its value operations on the capturing thread to handlers in `compile/mlir/_capture.py`, which append `fhelium_ckks` operations instead of running kernels. Each operation's result type is inferred natively from the operand types with the same state equations as `ir/ckks_state.py`, so a traced value reports the level, scale, and representation that Eager would assign. An Engine operation without a handler runs its Eager definition on the traced values and is captured through the operations it calls.

This shared mathematical model keeps immediate execution and capture aligned. Graph scheduling remains a Compile responsibility: Eager executes the rescale, relinearization, and representation transitions requested by the caller. See [Dialects, capture, and passes](ir-capture-and-passes.md) for capture scope and pass pipelines.

## Extending a public operation

Define the input/output equations and storage behavior in the public method and in the dialect operation with its type inference. Reuse an existing metadata transition when the mathematics matches, or add the corresponding operation-specific rule in `ir/ckks_state.py` and the native inference. Connect Tensor execution through the owning Backend family. For capture support, add a handler that records the operation from the same public arguments; capture does not run the Eager kernel to infer results.

Check the public result state and numerical payload together, including functional versus in-place behavior.
