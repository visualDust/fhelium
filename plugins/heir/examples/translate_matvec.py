r"""Execute a HEIR-compiled matrix-vector product with FHElium.

``matvec.mlir`` computes $y=Wx$ for a constant $8\times4$ matrix $W$ and a secret vector $x$. ``matvec.ckks.mlir`` is its CKKS program, printed by HEIR in generic form for the 40-bit suffix chain ``assemble_chain(ring=Ring(logN=14), rescales=(40,) * 6, terminal=40, auxiliary=(2, 60), scale=2.0**40)``; pass ``--heir-opt`` to regenerate it from ``matvec.mlir`` with the options of :func:`fhelium_heir.heir_options`. The script translates the program, encrypts $x$ in HEIR's slot layout, provisions the rotation keys for the chain bases that the program uses, runs the server computation through Eager execution and ``fhelium.compile``, and compares the decrypted result with $Wx$.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import tempfile
import time

import torch

import fhelium as fh
import fhelium_heir

HERE = Path(__file__).resolve().parent
W = torch.arange(32, dtype=torch.float64).reshape(8, 4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--heir-opt",
        help="regenerate matvec.ckks.mlir with this heir-opt executable",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="also write the generated FHElium module here",
    )
    args = parser.parse_args()
    device = torch.device(args.device)
    parameters = fh.assemble_chain(
        ring=fh.Ring(logN=14),
        rescales=(40,) * 6,
        terminal=40,
        auxiliary=(2, 60),
        scale=2.0**40,
    )

    program = (HERE / "matvec.ckks.mlir").read_text()
    if args.heir_opt:
        with tempfile.TemporaryDirectory() as directory:
            options = fhelium_heir.heir_options(
                parameters, parameter_file=f"{directory}/params.yaml"
            )
            Path(options.parameter_file).write_text(options.parameters)
            command = options.command(args.heir_opt, str(HERE / "matvec.mlir"))
            program = subprocess.run(
                command, capture_output=True, text=True, check=True
            ).stdout
    print(
        f"HEIR levels cover FHElium levels {fhelium_heir.level_range(parameters)}"
    )

    if args.output:
        fhelium_heir.translate(program, parameters, output=args.output)
    module = fhelium_heir.load(program, parameters, name="matvec_program")

    engine = module.engine(
        device=device, rng_seed=0, allow_automatic_key_generation=False
    )
    keys = module.create_keys(engine, device=device)
    print(
        f"evaluation keys: {len(keys)} for rotations {[step for _, step in module.ROTATIONS]}"
    )
    x = torch.tensor(
        [0.5, -0.25, 0.75, 1.0], dtype=torch.float64, device=device
    )
    ciphertexts = module.encrypt_arg0(engine, x)
    print(
        f"input: {len(ciphertexts)} ciphertext on {len(ciphertexts[0].prime_ids)} primes"
    )

    expected = (W.to(device) @ x).cpu()
    for label, function in (
        ("eager", module.matvec.reference),
        ("compiled", module.matvec),
    ):
        result = function(engine, ciphertexts)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        result = function(engine, ciphertexts)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds = time.perf_counter() - start
        decrypted = module.decrypt_result0(engine, result).cpu()
        error = (decrypted - expected).abs().max().item()
        print(
            f"{label}: {seconds * 1e3:.2f} ms, output on {len(result[0].prime_ids)} primes, max error {error:.2e}"
        )
    print(f"Wx = {expected.tolist()}")


if __name__ == "__main__":
    main()
