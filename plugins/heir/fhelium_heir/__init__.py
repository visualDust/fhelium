"""Translate HEIR CKKS programs into FHElium Python modules (Experimental).

HEIR compiles an MLIR program over secret tensors into a CKKS program: it chooses slot layouts, places relinearization, rescaling and bootstrapping, and selects parameters. :func:`translate` reads the CKKS-level output of ``heir-opt --mlir-to-ckks``, printed in generic form, and returns the source of a Python module that executes it with FHElium: the server computation as Engine operations under ``fhelium.compile``, the client packing as Torch index tables, and the preprocessed plaintexts as Tensor constants that the compiled program encodes. :func:`heir_options` returns the HEIR parameter file and ``heir-opt`` options that plan a program on a given FHElium configuration and bootstrap plan; :func:`compile_source` runs ``heir-opt`` with them and loads the translation.

The plugin reads the output syntax of the HEIR nightly :data:`HEIR_NIGHTLY`.
"""

from __future__ import annotations

from collections.abc import Mapping
import linecache
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
from typing import Any

from ._heir import HEIR_NIGHTLY, UnsupportedProgram
from ._options import HeirOptions, level_range, heir_options
from ._syntax import ParseError
from ._translate import translate_text


def _text(source: str | os.PathLike[str]) -> str:
    if isinstance(source, os.PathLike) or (
        isinstance(source, str)
        and "\n" not in source
        and Path(source).is_file()
    ):
        return Path(source).read_text()
    return str(source)


def translate(
    source: str | os.PathLike[str],
    parameters: Any = None,
    *,
    plan: Mapping[str, Any] | None = None,
    headroom_bits: float = 20.0,
    compile: bool = True,
    output: str | os.PathLike[str] | None = None,
) -> str:
    """Return the FHElium module source for a HEIR CKKS module.

    ``source`` is a path or the generic-form text of the module. ``parameters`` is the :class:`fhelium.CkksParameters` or :class:`fhelium.Preset` that HEIR planned for (see :func:`heir_options`); without it the module's own scheme parameters must form an FHElium suffix chain. ``parameters``, ``plan`` and ``headroom_bits`` must be those given to :func:`heir_options`, which determine the level of each HEIR level. ``plan`` holds keyword arguments of :func:`fhelium.bootstrap.plan` (``preset`` names the profile) and is required when the module bootstraps. ``compile=False`` leaves the server function undecorated. The source is also written to ``output`` when given.
    """

    text = translate_text(
        _text(source),
        parameters,
        plan=plan,
        headroom_bits=headroom_bits,
        compile=compile,
    )
    if output is not None:
        Path(output).write_text(text)
    return text


def _module(text: str, name: str, path: str | None) -> types.ModuleType:
    module = types.ModuleType(name)
    filename = path or f"<fhelium-heir:{name}>"
    if path is None:
        linecache.cache[filename] = (
            len(text),
            None,
            text.splitlines(True),
            filename,
        )
    module.__file__ = filename
    exec(compile(text, filename, "exec"), module.__dict__)
    return module


def load(
    source: str | os.PathLike[str],
    parameters: Any = None,
    *,
    plan: Mapping[str, Any] | None = None,
    headroom_bits: float = 20.0,
    compile: bool = True,
    name: str = "heir_program",
) -> types.ModuleType:
    """Translate a HEIR CKKS module and return the generated module object.

    A source loaded this way has no file, so ``fhelium.compile`` does not cache its compilations on disk; write the source with :func:`translate` for cached use.
    """

    text = translate(
        source,
        parameters,
        plan=plan,
        headroom_bits=headroom_bits,
        compile=compile,
    )
    return _module(text, name, None)


def load_file(
    path: str | os.PathLike[str], name: str | None = None
) -> types.ModuleType:
    """Import a module written by :func:`translate`."""

    path = Path(path)
    module = _module(path.read_text(), name or path.stem, str(path.resolve()))
    sys.modules.setdefault(module.__name__, module)
    return module


def compile_source(
    source: str | os.PathLike[str],
    parameters: Any,
    *,
    plan: Mapping[str, Any] | None = None,
    heir_opt: str | os.PathLike[str] | None = None,
    pipeline_options: Mapping[str, Any] | None = None,
    headroom_bits: float = 20.0,
    output: str | os.PathLike[str] | None = None,
    name: str = "heir_program",
) -> types.ModuleType:
    """Run ``heir-opt`` on an MLIR program for ``parameters`` and ``plan`` and load the translation.

    ``source`` is a path or MLIR text with ``secret.secret`` arguments. ``heir_opt`` defaults to ``heir-opt`` on ``PATH``. With ``output``, the generated source is written there and imported from that file.
    """

    executable = (
        str(heir_opt) if heir_opt is not None else shutil.which("heir-opt")
    )
    if executable is None:
        raise FileNotFoundError("heir-opt was not found; pass heir_opt=...")
    with tempfile.TemporaryDirectory(prefix="fhelium-heir-") as directory:
        parameter_path = Path(directory, "params.yaml")
        options = heir_options(
            parameters,
            plan,
            parameter_file=str(parameter_path),
            pipeline_options=pipeline_options,
            headroom_bits=headroom_bits,
        )
        parameter_path.write_text(options.parameters)
        program = Path(directory, "program.mlir")
        program.write_text(_text(source))
        completed = subprocess.run(
            options.command(executable, str(program)),
            capture_output=True,
            text=True,
            check=False,
        )
    if completed.returncode != 0:
        raise RuntimeError(f"heir-opt failed:\n{completed.stderr}")
    text = translate_text(
        completed.stdout, parameters, plan=plan, headroom_bits=headroom_bits
    )
    if output is not None:
        Path(output).write_text(text)
        return load_file(output, name)
    return _module(text, name, None)


__all__ = [
    "HEIR_NIGHTLY",
    "HeirOptions",
    "ParseError",
    "UnsupportedProgram",
    "compile_source",
    "level_range",
    "heir_options",
    "load",
    "load_file",
    "translate",
]
