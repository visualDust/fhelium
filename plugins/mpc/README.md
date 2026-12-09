# fhelium-mpc

`fhelium-mpc` is an Experimental FHElium plugin for multiparty and threshold CKKS. $N$ parties hold additive shares $s_i$ of a joint secret key $s=\sum_i s_i$ that no single party knows. The parties generate the joint public key and the relinearization, rotation and conjugation keys by exchanging messages; the resulting keys are ordinary FHElium keys, so a server evaluates encrypted programs with Eager operations or `fhelium.compile` exactly as with a single key. Afterwards any $t$ of the $N$ parties decrypt a result together, re-encrypt it under another public key, or refresh it to a higher level in place of bootstrapping.

The protocols follow Mouchet, Troncoso-Pastoriza, Bossuat and Hubaux, "Multiparty Homomorphic Encryption from Ring-Learning-with-Errors" (PETS 2021). The interface can change between releases.

## Installation

Install FHElium first, then install the plugin from this directory:

```bash
python -m pip install ./plugins/mpc
```

In the repository's uv developer environment, `uv sync` installs the plugin in editable mode.

## Security model

Parties are semi-honest: they follow the protocol, and at most $t-1$ of them collude. Under this assumption the joint secret key and the inputs of the output protocols remain hidden from the colluding parties and from the server. The plugin does not authenticate parties or messages, detect malicious shares, or transport messages; the application provides these, and delivers threshold shares over confidential channels.

Decryption, public-key switching and refresh shares add Gaussian flooding noise of standard deviation $\sigma=2^{\lambda}B$, where $B$ bounds the ciphertext noise and $\lambda$ is a statistical security parameter (`fhelium.eager.flooding_profile`). The flooding noise hides the secret-dependent ciphertext noise from whoever sees the decrypted phase; it costs about $\log_2\sigma-\log_2\Delta$ bits of precision at scale $\Delta$. The parameters, the noise bound and its source (given or measured) are the caller's choices.

## Protocols

A `Descriptor` fixes the public parameters of one protocol instance: the CKKS parameter digest, the ordered party names, the threshold $t$, a common reference string (CRS) seed and the evaluation-key layout. Every message records the descriptor digest. The uniform polynomial $a$ of each key and each refresh is derived from the CRS seed and a label, so parties compute it locally and messages carry only the other key component. A `Party(engine, descriptor, name)` holds one party's secret share and its one-time protocol state.

Below, $e$ terms are fresh Gaussian errors, $P$ is the auxiliary modulus of hybrid key switching, and digit $d$ of a key embeds $P s$ on the rows of that digit.

| Protocol | Party message | Combination |
| --- | --- | --- |
| Public key (CKG) | `ckg_share()`: $p_{0,i}=-a s_i+e_i$ | `aggregate_public_key`: $(\sum_i p_{0,i},\,a)$ |
| Relinearization key (RKG), round 1 | `rkg_round1()`: $h_{0,i}=-u_i a+P s_i+e_{0,i}$, $h_{1,i}=s_i a+e_{1,i}$ with a fresh ternary $u_i$ | `aggregate_rkg_round1`: $(h_0,h_1)=(\sum_i h_{0,i},\sum_i h_{1,i})$ |
| RKG, round 2 | `rkg_round2(round1)`: $h'_{0,i}=s_i h_0+e_{2,i}$, $h'_{1,i}=(u_i-s_i)h_1+e_{3,i}$ | `aggregate_relinearization_key`: $(\sum_i h'_{0,i}+h'_{1,i},\,h_1)$ |
| Rotation and conjugation keys | `rotation_key_share(step)`, `conjugation_key_share()`: $-a s_i+P\sigma_g(s_i)+e_i$ | `aggregate_rotation_key`, `aggregate_conjugation_key`: $(\sum_i h_i,\,a)$ |
| Collective decryption | `decryption_share(ct, active, flooding)`: $c_1 s'_i+e^{\mathrm{flood}}_i$ | `combine_decryption`: plaintext of $c_0+\sum_i h_i$ |
| Public-key switching (PCKS) to $(p'_0,p'_1)$ | `public_key_switch_share(ct, pk, active, flooding)`: $(c_1 s'_i+u_ip'_0+e^{\mathrm{flood}}_i,\ u_ip'_1+e_i)$ | `combine_public_key_switch`: $(c_0+\sum_i h_{0,i},\,\sum_i h_{1,i})$ |
| Collective refresh | `refresh_share(ct, nonce, message_bits, flooding, active)` | `combine_refresh`: a ciphertext at the target level |

The RKG result satisfies $k_0+k_1 s=P s^2+s e_0+u e_1+e_2+e_3$ on each digit, with $u=\sum_i u_i$. A party produces each RKG round once and erases $u_i$ after round two.

### Threshold decryption

With $t<N$, every party deals its share once with `threshold_shares()`: party $i$ draws a polynomial $f_i$ of degree $t-1$ with $f_i(0)=s_i$ and uniform coefficients modulo each prime, and sends $f_i(\alpha_j)$ to party $j$, where $\alpha_j$ is the one-based position of $j$ in the descriptor. `receive_threshold_shares` sums the shares received into $\sum_i f_i(\alpha_j)$. For an online set $T$ with $|T|\ge t$, party $j$ uses $s'_j=\lambda_j(T)\sum_i f_i(\alpha_j)$ with the Lagrange coefficient $\lambda_j(T)=\prod_{k\in T,k\ne j}\alpha_k/(\alpha_k-\alpha_j)$, so $\sum_{j\in T}s'_j=s$. With every party online, $s'_i=s_i$. Key generation runs with every party online; the output protocols accept any online set of at least $t$ parties.

### Collective refresh

Refresh replaces bootstrapping when the parties are online. For a ciphertext at level $\ell$ with scale $\Delta_{\mathrm{in}}$ and a target level with scale $\Delta_{\mathrm{out}}$, let $r=\Delta_{\mathrm{out}}/\Delta_{\mathrm{in}}$. Party $i$ samples a mask $M_i$ uniformly from $[-2^b,2^b)$, where $b$ exceeds both `message_bits` (a bound on $\log_2|\Delta_{\mathrm{in}}m+e|$) and the flooding noise bound by the statistical security parameter $\lambda$, and sends

$$h_{0,i}=c_1s'_i-M_i+e^{\mathrm{flood}}_i \pmod{q_\ell},\qquad h_{1,i}=-a s'_i+\lfloor rM_i\rceil+e_i \pmod{Q_{\mathrm{out}}}.$$

The combiner reconstructs $x=c_0+\sum_i h_{0,i}=\Delta_{\mathrm{in}}m+e+\sum_i e^{\mathrm{flood}}_i-\sum_i M_i$ as an integer, which requires $q_\ell>2^{b+1}|T|$, that is, about $\lambda$ bits of input modulus beyond the message bound. The output is $(\lfloor rx\rceil+\sum_i h_{1,i},\,a)$, whose phase is $r(\Delta_{\mathrm{in}}m+e+\sum_ie^{\mathrm{flood}}_i)$ at scale $\Delta_{\mathrm{out}}$ up to rounding. The flooding noise sets the precision of the refreshed value. Each refresh uses a new `nonce`, which selects its CRS polynomial $a$; a party rejects a reused nonce.

## Usage

```python
import secrets
import fhelium_mpc as mpc
from fhelium.eager import Engine, flooding_profile

server = Engine(parameters, allow_automatic_key_generation=False)
desc = mpc.Descriptor(server, parties=["A", "B", "C"], threshold=2, crs_seed=secrets.token_bytes(32))
parties = [mpc.Party(Engine(parameters), desc, name, device="cuda:0") for name in desc.parties]

server.set_public_key(mpc.aggregate_public_key(server, desc, [p.ckg_share() for p in parties]))
round1 = mpc.aggregate_rkg_round1(server, desc, [p.rkg_round1() for p in parties])
server.keys.add(mpc.aggregate_relinearization_key(server, desc, round1, [p.rkg_round2(round1) for p in parties]))
server.keys.add(mpc.aggregate_rotation_key(server, desc, [p.rotation_key_share(1) for p in parties]))

# ... threshold dealing, then encrypted computation on the server ...

profile = flooding_profile(noise_bits=12, statistical_security=40)
online = [parties[0], parties[2]]
shares = [p.decryption_share(ct, active=["A", "C"], flooding=profile) for p in online]
result = server.decode(mpc.combine_decryption(server, desc, ct, shares), is_real=True)
```

`mpc.encode(message)` returns the bytes of a message in the FHElium value container format, and `mpc.decode(data, device=...)` restores it. [`examples/multiparty_ckks.py`](examples/multiparty_ckks.py) simulates the complete message flow of three parties in one process, including threshold dealing, PCKS and refresh.
