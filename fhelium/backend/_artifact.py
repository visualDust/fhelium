"""Artifact records of materials and the recorded computation that rebuilds tables at load time.

A material that an artifact entry reads is recorded by symbol, shape, dtype and device with its binding: ``caller`` (supplied by the loader's caller), ``built`` (an output of a recorded entry that runs once at load) or ``embedded`` (stored as a container Tensor).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import is_dataclass
from typing import Any

import torch
from torch.overrides import TorchFunctionMode
from torch.utils._pytree import tree_flatten, tree_map


class ArtifactIneligible(Exception):
    """The executable cannot be stored as artifact entries."""


def registry_identity(registry) -> tuple[object, ...] | None:
    """Describe registered implementations, or return None when one is defined outside FHElium.

    Application-defined implementations are excluded because their source is not part of the package fingerprint that keys persistent artifacts.
    """
    described = []
    for implementation in registry.implementations:
        kind = type(implementation)
        if not kind.__module__.startswith("fhelium."):
            return None
        described.append(
            (
                kind.__module__,
                kind.__qualname__,
                getattr(implementation, "name", None),
                repr(implementation) if is_dataclass(implementation) else None,
            )
        )
    return tuple(described)


def material_record(
    symbol: str, tensor: torch.Tensor, binding: str = "caller"
) -> dict[str, object]:
    """Return the artifact material record of a Tensor the loader binds by symbol."""
    return {
        "symbol": symbol,
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
        "binding": binding,
    }


class _BuilderRecorder(TorchFunctionMode):
    """Run table construction and record it into an ExecBuilder.

    A registered ``fhelium_*`` operator call is recorded as a call of that operator with its computed results; any other PyTorch call that reads a recorded result is replayed on the placeholders under the builder's tracing, which records its ATen operations.
    """

    def __init__(self, builder: Any) -> None:
        super().__init__()
        self.builder = builder
        self.placed: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def _placeholder(self, value: object) -> object:
        entry = (
            self.placed.get(id(value))
            if isinstance(value, torch.Tensor)
            else None
        )
        return value if entry is None else entry[1]

    def __torch_function__(self, func, types, args=(), kwargs=None):
        from .lowering import isolated

        kwargs = kwargs or {}
        with isolated():
            output = func(*args, **kwargs)
        results = tree_flatten(output)[0]
        if not any(isinstance(leaf, torch.Tensor) for leaf in results):
            return output
        placed_args, placed_kwargs = tree_map(self._placeholder, (args, kwargs))
        operator = _builder_operator(func)
        if operator is not None:
            with isolated():
                recorded = self.builder.record_call(
                    operator, placed_args, placed_kwargs, output
                )
        elif any(
            isinstance(leaf, torch.Tensor) and id(leaf) in self.placed
            for leaf in tree_flatten((args, kwargs))[0]
        ):
            try:
                recorded = func(*placed_args, **placed_kwargs)
            except Exception:
                # Data-dependent Python code: its results stay unrecorded.
                return output
        else:
            return output
        replayed = tree_flatten(recorded)[0]
        if len(replayed) == len(results):
            for real, fake in zip(results, replayed):
                if isinstance(real, torch.Tensor) and isinstance(
                    fake, torch.Tensor
                ):
                    self.placed[id(real)] = (real, fake)
        return output

    def result(self, tensor: torch.Tensor) -> torch.Tensor | None:
        """Return the placeholder of a recorded result or of a view into one."""
        entry = self.placed.get(id(tensor))
        if entry is not None:
            return entry[1]
        storage = tensor.untyped_storage().data_ptr()
        for real, fake in self.placed.values():
            if real.untyped_storage().data_ptr() == storage:
                return self.builder.view_of(fake, tensor)
        return None


def _builder_operator(func: object) -> Any:
    if isinstance(func, torch._ops.OpOverloadPacket):
        if func.overloads() != ["default"]:
            return None
        func = func.default
    if isinstance(func, torch._ops.OpOverload) and func.namespace.startswith(
        "fhelium_"
    ):
        return func
    return None


def export_tables(
    writer: Any,
    tables: Mapping[str, tuple[Mapping[str, object], torch.Tensor]],
    builders: Callable[
        [], Callable[[str, Mapping[str, object]], torch.Tensor | None]
    ],
    name: str = "tables",
) -> tuple[dict[str, dict[str, object]], dict[str, torch.Tensor]]:
    """Store the computation that reproduces ``tables`` as entry ``name`` of ``writer``.

    ``tables`` maps material symbols to their provider selection and bound Tensor. ``builders()`` returns a function that recomputes one table from fresh providers, which hold no cached tables; registered ``fhelium_*`` operator calls and the PyTorch operations applied to their results are recorded while it runs. The recorded entry takes no inputs and runs once at load; it is executed here and keeps the tables it reproduces bitwise. Returns the material record of every table, ``built`` with its entry output position or ``embedded`` when its value is not reproduced by recorded operations, and the container Tensors of the embedded tables.
    """
    from .lowering import compile_fragment, isolated

    excluded: set[str] = set()
    while True:
        outputs: list[str] = []

        def lower(builder, values):
            recorder = _BuilderRecorder(builder)
            build = builders()
            results = []
            with recorder:
                built = {
                    symbol: build(symbol, selection)
                    for symbol, (selection, _) in tables.items()
                    if symbol not in excluded
                }
            for symbol, tensor in built.items():
                with isolated():
                    placed = None if tensor is None else recorder.result(tensor)
                if placed is not None:
                    outputs.append(symbol)
                    results.append(placed)
            return results

        fragment = compile_fragment(lower, ())
        if not outputs:
            break
        produced = fragment.function()
        wrong = {
            symbol
            for symbol, value in zip(outputs, produced, strict=True)
            if not (
                isinstance(value, torch.Tensor)
                and value.shape == tables[symbol][1].shape
                and value.dtype == tables[symbol][1].dtype
                and torch.equal(value.cpu(), tables[symbol][1].cpu())
            )
        }
        del produced
        if not wrong:
            writer.entry(name, fragment.function, binding=lambda bound: None)
            break
        excluded |= wrong
    records: dict[str, dict[str, object]] = {}
    embedded: dict[str, torch.Tensor] = {}
    for symbol, (selection, tensor) in tables.items():
        if symbol in outputs:
            records[symbol] = {
                **material_record(symbol, tensor, "built"),
                "entry": name,
                "output": outputs.index(symbol),
                "builder": selection.get("kind"),
            }
        else:
            records[symbol] = {
                **embedded_record(symbol, tensor, embedded),
                "builder": selection.get("kind"),
            }
    return records, embedded


def embedded_record(
    symbol: str, tensor: torch.Tensor, tensors: dict[str, torch.Tensor]
) -> dict[str, object]:
    """Add ``tensor`` to the container ``tensors`` and return its ``embedded`` material record.

    A view that covers part of its storage is recorded as ``view`` (sizes, strides, offset in elements) of one flat base holding the whole storage, so views of one storage are stored and loaded once.
    """
    storage = tensor.untyped_storage()
    element = tensor.element_size()
    covers = (
        tensor.is_contiguous() and tensor.numel() * element == storage.nbytes()
    )
    if covers or storage.nbytes() % element:
        name = f"material.{symbol}"
        tensors[name] = tensor.contiguous()
        return {**material_record(symbol, tensor, "embedded"), "tensor": name}
    name = f"storage.{tensor.device}.{storage.data_ptr():x}.{str(tensor.dtype)[6:]}"
    if name not in tensors:
        tensors[name] = tensor.as_strided(
            (storage.nbytes() // element,), (1,), 0
        )
    return {
        **material_record(symbol, tensor, "embedded"),
        "tensor": name,
        "view": {
            "sizes": list(tensor.shape),
            "strides": list(tensor.stride()),
            "offset": tensor.storage_offset(),
        },
    }
