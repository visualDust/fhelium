# Client and server roles

## Decide what the service promises

Describe the private input, the information the server sees, the model's owner, the output recipient, and whether the server is assumed to follow the protocol. The gallery applications use a semi-honest server with plaintext model weights and encrypted client inputs. Public shape, token count, padding positions, or routing decisions are part of that contract. Model confidentiality and verification of a malicious server's answer require their own protocol choices.

Write the returned value as concretely as the input: ten class logits, a packed hidden vector, or vocabulary projections plus a scalar needed for client completion. Include which slots the client reads and how packing scales are undone. A locally runnable benchmark can hold both roles, while deployment gives the evaluation process only the materials it consumes.

## Move work according to the information available

Tokenization, embedding lookup, image normalization, and input permutations are inexpensive client computations when the client has the required model data. BERT's client computes embedding LayerNorm and encrypts three ciphertexts for a 128×768 embedded sequence. MobileNetV2's client performs a 2×2 space-to-depth rearrangement, turning a 3×224×224 image into 12×112×112 before encryption; the first server convolution is transformed to match.

Final argmax and token sampling are natural client operations because the client decrypts the output anyway. Final normalization can sometimes move as well: the Llama applications return unnormalized vocabulary projections and the hidden mean square, and the client computes `logits / sqrt(mean_square + epsilon)`. This avoids an encrypted final inverse square root. Returning the additional statistic is a disclosure choice for the client-facing interface.

Interactive decoding uses one encrypted embedding per step and retains an encrypted KV cache on the server. Decide whether latency includes client completion and the round trip, and whether an initial cache came from encrypted prefill or client-encrypted reference values. Those choices affect both functionality and the reported timing scope.

## Map the contract to FHElium

The client creates keys, encodes or encrypts inputs, and decrypts outputs. The server constructs an `Engine(parameters, keys=evaluation_keys, allow_automatic_key_generation=False)` or loads a compiled artifact with supplied keys. Deployment must not generate missing keys automatically or receive a secret key merely to make an operation work. Missing rotations and relinearizations should be resolved during provisioning.

`fh.save_value` and `fh.load_value` transport values and evaluation keys; `fc.export` and `fc.load` transport compiled programs. Key layouts can be declared with `engine.declare_key` before key data exists, allowing compilation and later binding of compatible keys. See [programming](../references/programming.md) for key creation and [deployment](../references/compile-deploy.md) for artifact behavior.

A useful design record is a small table of each message's meaning, shape, encryption status, slot layout, and sender/recipient. It makes the threat model and the evaluator's input/output contract testable.
