# Use multiparty CKKS

The `fhelium-mpc` plugin runs CKKS with a secret key shared among several parties. $N$ parties hold additive shares $s_i$ of a joint secret key $s=\sum_i s_i$; they generate the joint public key and the evaluation keys by exchanging messages, a server evaluates the encrypted program with ordinary FHElium keys, and any $t$ of the parties decrypt the result, re-encrypt it under another public key, or refresh it to a higher level. This guide simulates three parties with threshold $t=2$ in one process and walks through each protocol.

::: warning Experimental
`fhelium-mpc` is an Experimental plugin whose interface can change between releases. Its security model is semi-honest parties of which at most $t-1$ collude. It does not authenticate parties or messages, detect malicious shares, or transport messages.
:::

## Prerequisites

Install FHElium and then the plugin from the repository's `plugins/mpc` directory with `python -m pip install ./plugins/mpc`; in the uv developer environment `uv sync` installs it. The repository example `plugins/mpc/examples/multiparty_ckks.py` contains the complete program of this guide.

## 1. Describe the protocol instance

A `Descriptor` holds the public parameters every party agrees on: the CKKS parameter digest of the configuration, the ordered party names, the threshold, a common reference string (CRS) seed and the evaluation-key layout. Each party runs its own Engine with the same configuration and holds its state in a `Party`, which samples a ternary secret share by default. The server Engine holds no secret.

```python
import math
import secrets
import torch
import fhelium_mpc as mpc
from fhelium import Ring, assemble_chain
from fhelium.eager import Engine, flooding_profile

parameters = assemble_chain(ring=Ring(logN=14), rescales=(50,) * 4, terminal=50, auxiliary=(2, 60), scale=2.0**50)
server = Engine(parameters, allow_automatic_key_generation=False)
desc = mpc.Descriptor(server, parties=["A", "B", "C"], threshold=2, crs_seed=secrets.token_bytes(32))
parties = {name: mpc.Party(Engine(parameters), desc, name, device="cuda:0") for name in desc.parties}
```

Every message records the descriptor digest, and the aggregation functions reject messages of another instance. `mpc.encode(message)` converts a message to bytes in the FHElium value container format and `mpc.decode(data, device=...)` restores it; the application carries the bytes between parties.

## 2. Generate the joint keys

Key generation runs with every party online. The uniform polynomial $a$ of each key is derived from the CRS seed, so a share carries only the component $-a s_i+\ldots$, and the aggregated key is an ordinary FHElium key.

```python
public_key = mpc.aggregate_public_key(server, desc, [p.ckg_share() for p in parties.values()])

round1 = mpc.aggregate_rkg_round1(server, desc, [p.rkg_round1() for p in parties.values()])
relinearization_key = mpc.aggregate_relinearization_key(
    server, desc, round1, [p.rkg_round2(round1) for p in parties.values()]
)
rotation_key = mpc.aggregate_rotation_key(server, desc, [p.rotation_key_share(1) for p in parties.values()])

server.set_public_key(public_key)
server.keys.add(relinearization_key)
server.keys.add(rotation_key)
```

The public-key share is $p_{0,i}=-a s_i+e_i$ and the joint key is $(\sum_i p_{0,i},a)$. Relinearization-key generation takes two rounds: party $i$ samples an ephemeral ternary $u_i$ and sends $h_{0,i}=-u_ia+Ps_i+e_{0,i}$ and $h_{1,i}=s_ia+e_{1,i}$, where $P$ is the auxiliary modulus of hybrid key switching; after the sums $h_0,h_1$ are broadcast it sends $h'_{0,i}=s_ih_0+e_{2,i}$ and $h'_{1,i}=(u_i-s_i)h_1+e_{3,i}$. The key $(\sum_i h'_{0,i}+h'_{1,i},\,h_1)$ satisfies $k_0+k_1s=Ps^2+se_0+ue_1+e_2+e_3$ on each digit. A `Party` produces each round once and erases $u_i$ after round two. Rotation and conjugation shares are $-as_i+P\sigma_g(s_i)+e_i$ for the automorphism $\sigma_g$ of the rotation step.

## 3. Deal threshold shares

With $t<N$, each party deals its secret share with a Shamir polynomial $f_i$ of degree $t-1$, $f_i(0)=s_i$, and sends $f_i(\alpha_j)$ to party $j$, where $\alpha_j$ is the one-based position of $j$ in the descriptor. Threshold shares are secret and require a confidential channel to their recipient.

```python
inbox = {name: [] for name in desc.parties}
for party in parties.values():
    for share in party.threshold_shares():
        inbox[share.recipient].append(share)
for name, party in parties.items():
    party.receive_threshold_shares(inbox[name])
```

For an online set $T$ with $|T|\ge t$, party $j$ then uses $s'_j=\lambda_j(T)\sum_i f_i(\alpha_j)$ with $\lambda_j(T)=\prod_{k\in T,k\ne j}\alpha_k/(\alpha_k-\alpha_j)$, so that $\sum_{j\in T}s'_j=s$. With every party online it uses $s_j$.

## 4. Compute on the server

Ciphertexts encrypted under the joint public key are ordinary FHElium ciphertexts; the server evaluates them with Eager operations or `fhelium.compile`.

```python
ct_x = server.encrypt_message(x, device="cuda:0")
ct_y = server.encrypt_message(y, device="cuda:0")
result = (ct_x * ct_y).roll(1)
```

## 5. Decrypt with any two parties

A decryption share is $h_i=c_1s'_i+e^{\mathrm{flood}}_i$, and the combined phase is $c_0+\sum_{i\in T}h_i=\Delta m+e+\sum_ie^{\mathrm{flood}}_i$. The flooding noise $e^{\mathrm{flood}}_i$ is Gaussian with standard deviation $\sigma=2^{\lambda}B$ for a ciphertext noise bound $B$ and statistical security parameter $\lambda$, and hides the secret-dependent noise $e$ from whoever sees the phase. `flooding_profile` records $B$, $\lambda$ and the source of $B$; its `slot_error_bits(scale, N)` gives the slot RMS error $\log_2(\sigma\sqrt N/\Delta)$ of one share.

```python
profile = flooding_profile(noise_bits=12, statistical_security=20)
online = ["A", "C"]
shares = [parties[name].decryption_share(result, active=online, flooding=profile) for name in online]
values = server.decode(mpc.combine_decryption(server, desc, result, shares), is_real=True)
```

The flooding noise costs about $\lambda+\log_2B-\log_2\Delta$ bits of precision, so it constrains the scale: at $\Delta=2^{50}$, $N=2^{14}$, $B=2^{12}$ and $\lambda=20$ the slot error is about $2^{-11}$.

## 6. Switch to a querier's public key

Public-key switching (PCKS) re-encrypts a result under the public key $(p'_0,p'_1)$ of a party outside the protocol. Each online party sends $(c_1s'_i+u_ip'_0+e^{\mathrm{flood}}_i,\ u_ip'_1+e_i)$ for a fresh ephemeral $u_i$, and `combine_public_key_switch` returns $(c_0+\sum_ih_{0,i},\,\sum_ih_{1,i})$, which the querier decrypts with its own secret key.

```python
shares = [parties[n].public_key_switch_share(result, querier_public_key, active=online, flooding=profile) for n in online]
switched = mpc.combine_public_key_switch(server, desc, result, shares)
```

## 7. Refresh instead of bootstrapping

Collective refresh moves a ciphertext on Q basis $B_\ell$ and scale $\Delta_{\mathrm{in}}$ to a target basis and scale $\Delta_{\mathrm{out}}$ with one round of messages. Party $i$ samples a mask $M_i$ uniform on $[-2^b,2^b)$ and sends $h_{0,i}=c_1s'_i-M_i+e^{\mathrm{flood}}_i$ modulo the input primes $q_\ell$ and $h_{1,i}=-as'_i+\lfloor rM_i\rceil+e_i$ modulo the target primes, with $r=\Delta_{\mathrm{out}}/\Delta_{\mathrm{in}}$. The combiner reconstructs the integer $x=c_0+\sum_ih_{0,i}$ and outputs $(\lfloor rx\rceil+\sum_ih_{1,i},\,a)$, whose phase is $r(\Delta_{\mathrm{in}}m+e+\sum_ie^{\mathrm{flood}}_i)$.

```python
shares = [
    parties[n].refresh_share(result, nonce=0, message_bits=math.log2(result.scale), flooding=profile, active=online)
    for n in online
]
refreshed = mpc.combine_refresh(server, desc, result, shares)  # highest-level chain basis, configured scale
```

`message_bits` bounds $\log_2|\Delta_{\mathrm{in}}m+e|$. The mask width $b$ exceeds this bound and the flooding noise bound by `statistical_security` bits, and the reconstruction requires $q_\ell>2^{b+1}|T|$: the input level must retain about $\lambda$ bits of modulus beyond the message. The refreshed precision equals that of a flooded decryption. Each refresh uses a new `nonce`, which selects its CRS polynomial $a$; a party rejects a reused nonce.
