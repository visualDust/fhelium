"""Export compiled callables as artifacts and load them for execution."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from copy import copy
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

import torch

from fhelium.backend.distributed.resources import ProcessGroupExecutionResource
from fhelium.values import (
    Ciphertext,
    KeySwitchKey,
    PublicKey,
    SecretKey,
)

from ._callable import _Fields, _flatten
from ._specialization import (
    ArgumentSignature,
    CallSignature,
    SpecializationMiss,
    prepare_match,
)
from .mlir._cache import _decode_structure, _encode_structure, _state
from .mlir._compile import _returned, _version
from .mlir._ir import ValueState
from .mlir._link import _payload, _wrap
from .mlir._prepare import _resolve

if TYPE_CHECKING:
    from fhelium.backend.runner import ArtifactFunction, LoadedArtifact
    from fhelium.eager import Engine

    from .mlir._prepare import Preparation

    from ._callable import CompiledCallable

_KEYS = (SecretKey, PublicKey, KeySwitchKey)
_SCALARS: dict[str, type] = {
    "NoneType": type(None),
    "bool": bool,
    "int": int,
    "float": float,
    "complex": complex,
    "str": str,
}


class ExportError(ValueError):
    """The compiled callable cannot be stored as an artifact."""


def _plain(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (torch.dtype, torch.device)):
        return str(value)
    return value


def _frozen(value: object) -> object:
    if isinstance(value, list):
        return tuple(_frozen(item) for item in value)
    return value


def key_layout(key: SecretKey | PublicKey | KeySwitchKey) -> dict[str, object]:
    """The prime and digit layout of a key, as the loader compares it with the metadata of supplied keys."""
    result: dict[str, object] = {
        "kind": type(key).__name__,
        "prime_ids": list(key.prime_ids),
        "polynomial_domain": key.polynomial_domain,
        "modulus_basis": key.modulus_basis,
        "residue_representation": key.residue_representation,
    }
    if isinstance(key, KeySwitchKey):
        result["digit_prime_ids"] = [list(rows) for rows in key.digit_prime_ids]
    step = getattr(key, "rotation_step", None)
    if step is not None:
        result["rotation_step"] = step
    return cast(dict[str, object], _plain(result))


def _signature_record(signature: CallSignature) -> list[dict[str, object]]:
    return [
        {
            "kind": argument.kind,
            "properties": _plain(argument.properties),
        }
        for argument in signature.arguments
    ]


def _signature(
    arguments: Sequence[Mapping[str, Any]], loaded: LoadedArtifact
) -> CallSignature:
    """The recorded call signature with the devices of its arguments placed as ``loaded`` places them."""

    def property_value(name: str, value: object) -> object:
        if (
            name.endswith("device")
            and isinstance(value, str)
            and value.startswith("cuda")
        ):
            return str(loaded.place(value))
        return _frozen(value)

    return CallSignature(
        tuple(
            ArgumentSignature(
                str(index),
                item["kind"],
                tuple(
                    (name, property_value(name, value))
                    for name, value in item["properties"]
                ),
            )
            for index, item in enumerate(arguments)
        )
    )


def _argument_type(kind: str) -> type:
    import fhelium.values as values

    if kind == "Tensor":
        return torch.Tensor
    if kind.startswith(("list[", "tuple[")):
        return list if kind.startswith("list") else tuple
    return _SCALARS.get(kind) or cast(type, getattr(values, kind))


def _results(output: object) -> list[dict[str, object]]:
    """Value-file type and metadata of each output leaf, in output order."""
    from torch.utils._pytree import tree_flatten

    from fhelium.serialization.value import ValueEnvelope

    results: list[dict[str, object]] = []
    for leaf in tree_flatten(output)[0]:
        envelope = ValueEnvelope.from_value(cast(Any, leaf))
        results.append(
            {
                "value_type": envelope.value_type,
                "value_metadata": envelope.metadata,
            }
        )
    return results


def _encode_arguments(structure: object) -> object:
    """The argument structure of a call as JSON."""
    if structure is None or type(structure) is int:
        return structure
    kind, *parts = cast(tuple, structure)
    if kind is _Fields:
        raise ExportError(
            "Artifacts take tuples, lists and dictionaries of arguments; "
            f"{parts[0].__name__} arguments are not exported"
        )
    if kind is dict:
        keys, items = parts
        return {
            "type": "dict",
            "keys": list(keys),
            "items": [_encode_arguments(i) for i in items],
        }
    return {
        "type": kind.__name__,
        "items": [_encode_arguments(i) for i in parts[0]],
    }


def _table_symbol(kind: str, item: object, position: int) -> str:
    digest = hashlib.blake2b(
        json.dumps([kind, item], sort_keys=True).encode(), digest_size=8
    ).hexdigest()
    return f"table.{digest}.{position}"


def export(
    function: CompiledCallable,
    path: str | os.PathLike[str],
    *,
    signatures: Iterable[Sequence[object] | Mapping[str, object]],
    targets: Sequence[str] = (),
    overwrite: bool = False,
) -> None:
    """Write the specializations of ``function`` for the example calls ``signatures`` to the artifact ``path``.

    Each example is a sequence of positional arguments or a mapping of keyword arguments. ``function`` is compiled for it, without its caches and without running it, and the planned schedule of the linked function is stored as entry ``call<i>``, with ``call<i>.graphs`` planned with CUDA Graph segments for CUDA examples. The example keys may be declared without data (:meth:`fhelium.eager.Engine.declare_key`). The Ciphertext arguments are the entry's inputs and the constants it reads are artifact materials:

    - keys are ``caller`` materials with their role and prime and digit layout; the loader binds supplied keys that match them;
    - NTT, RNS and key-switching tables are ``built`` outputs of the ``tables`` entry, the registered builder operator calls that produce them on fresh Backend resources, which the loader runs once on its device; a table those calls do not reproduce is ``embedded``;
    - when the preparation function (plaintext encoding and public Tensor work) reads materials located in the call arguments, such as a weight or mask Tensor argument, it is stored as the per-call entry ``call<i>.prepare``: its inputs are those argument payloads and the other materials it reads, which are ``embedded``, and its outputs are the prepared materials of the entry, with binding ``prepare``; the loaded function runs it on calls whose argument Tensors changed, rounding with the artifact's rounding state;
    - other materials, including the prepared plaintexts of a preparation function that reads no call argument and the Plaintexts and Tensors located in the call arguments or read by the function, are ``embedded`` under their material symbols (``material_names``); the loaded function binds those located in the call arguments on each call, and :meth:`LoadedFunction.bind` replaces the others;
    - a weighted sum that reads its plaintexts through a table of their addresses (``fhelium-group-plaintext-operands``) reads a ``table`` material of the ``plaintext_tables`` section, which lists its member materials and batch items; the loader writes it when the members are bound and rewrites it at the same address when one is bound again.

    ``targets`` adds kernel images compiled for further CUDA architectures, for example ``("sm_90",)``. Raises :class:`ExportError` when a schedule calls Python, when the examples use Engines of different CKKS configurations, or when a key is compact (expand it with ``KeySwitchKey.expand`` first).
    """
    from fhelium.backend._artifact import (
        embedded_record,
        export_tables,
        material_record,
    )
    from fhelium.native.artifact import (
        ArtifactWriter,
        ExportError as NativeExportError,
        save_artifact,
    )

    def external_inputs(callee: Any) -> list[tuple[int, str]]:
        # The constants that a called specialization's entry reads on every
        # call are materials of the artifact, recorded like the caller's.
        inner = callee.specialization
        recipes = [inner.recipes[index] for _, index in callee.fixed]
        return [
            (
                position,
                constant_symbol(
                    kind,
                    item,
                    part,
                    cast(torch.Tensor, inner.constants[index]),
                    inner.materials,
                    "function",
                ),
            )
            for (position, index), (kind, item, part) in zip(
                callee.fixed, recipes, strict=True
            )
        ]

    writer = ArtifactWriter(targets=tuple(targets), externals=external_inputs)
    records: dict[str, dict[str, dict[str, object]]] = {
        "keys": {},
        "rounding": {},
        "tables": {},
        "weights": {},
        "plaintext_tables": {},
    }
    tensors: dict[str, torch.Tensor] = {}
    tables: dict[str, tuple[Mapping[str, object], torch.Tensor]] = {}
    owners: dict[str, torch.Tensor] = {}
    prepare: dict[str, dict[str, object]] = {}
    # Group materials captured on the default process group.
    default_groups: set[str] = set()
    signature_records = []
    engine = None
    execution: torch.device | None = None

    def material_symbol(
        material: str,
        position: int,
        tensor: torch.Tensor,
        value: object,
        entry: str,
    ) -> str:
        symbol = (
            material if len(_payload(value)) == 1 else f"{material}.{position}"
        )
        if owners.get(symbol, tensor) is not tensor:
            symbol = f"{entry}.{symbol}"
        owners[symbol] = tensor
        return symbol

    def constant_symbol(
        kind: str,
        item: object,
        position: int,
        tensor: torch.Tensor,
        materials: Mapping[str, object],
        entry: str,
        member: Callable[[str, int], str] | None = None,
    ) -> str:
        """The artifact symbol of a constant that the recipe ``(kind, item, position)`` describes, recording the material, key, table or rounding state it binds.

        ``member`` returns the symbol of payload ``position`` of a member material of a plaintext table; by default it records the material as a constant.
        """
        if kind == "plaintexts":
            group = cast(Mapping[str, Any], item)

            def recorded(material: str, position: int) -> str:
                return constant_symbol(
                    "material",
                    material,
                    position,
                    cast(
                        torch.Tensor,
                        _payload(materials[material])[position],
                    ),
                    materials,
                    entry,
                )

            symbols = member or recorded
            symbol = f"{entry}.{group['symbol']}"
            records["plaintext_tables"][symbol] = {
                **material_record(symbol, tensor, "table"),
                "members": [symbols(m, 0) for m in group["members"]],
                "implicit": [symbols(m, 1) for m in group["members"]]
                if group["layout"] == "strided_sparse"
                else [],
                "items": list(group["items"]),
                "layout": group["layout"],
                "groups": group["groups"],
            }
            return symbol
        if kind == "rounding" or (
            kind == "device"
            and cast(Mapping[str, object], item)["kind"] == "rounding"
        ):
            # The loader seeds one rounding stream per device.
            symbol = f"rounding.{tensor.device}"
            records["rounding"][symbol] = {
                **material_record(symbol, tensor),
                "kind": "rounding_state",
            }
            return symbol
        if kind != "material":
            symbol = _table_symbol(kind, item, position)
            tables.setdefault(
                symbol,
                ({"kind": kind, "item": item, "position": position}, tensor),
            )
            return symbol
        material = cast(str, item)
        value = materials[material]
        symbol = material_symbol(material, position, tensor, value, entry)
        if isinstance(value, _KEYS):
            if position:
                raise ExportError(
                    f"material {material} is a compact key; export expanded keys"
                )
            records["keys"][symbol] = {
                # A declared key binds on the execution device.
                **material_record(symbol, tensor),
                "device": str(execution),
                "role": type(value).__name__,
                "layout": key_layout(value),
            }
        else:
            records["weights"].setdefault(
                symbol, embedded_record(symbol, tensor, tensors)
            )
        return symbol

    for index, example in enumerate(signatures):
        args, kwargs = (
            ((), dict(example))
            if isinstance(example, Mapping)
            else (tuple(example), {})
        )
        specialization, leaves, structure = function._compile(args, kwargs)
        if (
            engine is not None
            and function._engine(leaves).config != engine.config
        ):
            raise ExportError(
                "the examples use Engines of different CKKS configurations"
            )
        engine = function._engine(leaves)
        compiled = cast(Any, specialization.compiled)
        default_groups.update(
            symbol
            for symbol, value in specialization.materials.items()
            if isinstance(value, ProcessGroupExecutionResource)
            and value.group is None
        )
        entry = f"call{index}"
        device = cast(
            Ciphertext, leaves[specialization.positions[0]]
        ).data.device
        execution = execution or device
        locations = specialization.guard.locations
        arguments = {
            symbol: path
            for symbol, (root, path) in locations.items()
            if root == "arguments"
        }
        if any(
            not arguments.keys().isdisjoint(item.sources.values())
            for item in specialization.derived
        ):
            raise ExportError(
                "a called compiled function prepares materials from the call "
                "arguments, which the artifact cannot prepare again; compile "
                "that function with inline=True to export the caller"
            )

        def artifact_symbol(
            material: str, position: int, tensor: torch.Tensor
        ) -> str:
            return material_symbol(
                material,
                position,
                tensor,
                specialization.materials[material],
                entry,
            )

        preparation = specialization.preparation
        prepared: dict[tuple[str, int], str] = {}
        prepare_arguments: list[list[object]] = []
        if preparation is not None and not preparation.inputs.isdisjoint(
            arguments
        ):
            prepared, prepare_arguments = _preparation_entry(
                writer,
                f"{entry}.prepare",
                preparation,
                engine,
                specialization.materials,
                arguments,
                artifact_symbol,
                records,
                tensors,
                prepare,
            )
        symbols: list[str] = []
        bound: dict[str, torch.Tensor] = {}
        located: dict[str, list[object]] = {}

        def member_symbol(material: str, position: int) -> str:
            tensor = cast(
                torch.Tensor,
                _payload(specialization.materials[material])[position],
            )
            symbol = prepared.get((material, position)) or constant_symbol(
                "material",
                material,
                position,
                tensor,
                specialization.materials,
                entry,
            )
            if material in arguments:
                located[symbol] = [_plain(arguments[material]), position]
            return symbol

        for (kind, item, position), tensor in zip(
            specialization.recipes, specialization.constants, strict=True
        ):
            tensor = cast(torch.Tensor, tensor)
            # Outputs of the per-call preparation entry have their records.
            symbol = (
                prepared.get((cast(str, item), position))
                if kind == "material"
                else None
            )
            if symbol is None:
                symbol = constant_symbol(
                    kind,
                    item,
                    position,
                    tensor,
                    specialization.materials,
                    entry,
                    member_symbol,
                )
            if kind == "material":
                material = cast(str, item)
                if material in arguments:
                    located[symbol] = [
                        _plain(arguments[material]),
                        position,
                    ]
            owners[symbol] = tensor
            symbols.append(symbol)
            bound[symbol] = tensor
        linked = compiled.linked
        schedule = linked.schedule(
            compiled.captured.context, name=entry, constants=symbols
        ).with_materials(bound)
        try:
            writer.entry(entry, schedule, binding=lambda value: None)
            if device.type == "cuda":
                writer.entry(
                    f"{entry}.graphs",
                    schedule.graphed(None, adaptive=True),
                    binding=lambda value: None,
                )
        except NativeExportError as error:
            raise ExportError(str(error)) from None
        signature = function._signature(leaves, (None, structure))
        signature_records.append(
            {
                "name": entry,
                "entry": entry,
                "graphs": device.type == "cuda",
                "arguments": _signature_record(signature),
                "structure": _encode_arguments(structure),
                "positions": list(specialization.positions),
                "located": located,
                **(
                    {
                        "prepare": f"{entry}.prepare",
                        "prepare_arguments": prepare_arguments,
                    }
                    if prepared
                    else {}
                ),
                "states": [list(state) for _, state in linked.outputs],
                "output_structure": _encode_structure(linked.structure),
                "results": _results(_wrap(linked, list(linked.result_layouts))),
            }
        )
    if not signature_records or engine is None or execution is None:
        raise ValueError("export requires at least one example call")

    from fhelium.backend.ckks.materialization import CkksDeviceResources
    from fhelium.compile.mlir._link import operation_tables, table_tensors

    def builders():
        fresh: dict[torch.device, Any] = {}
        found: dict[str, tuple[torch.Tensor, ...]] = {}

        def resources_for(device: torch.device) -> Any:
            resources = fresh.get(device)
            if resources is None:
                resources = fresh[device] = CkksDeviceResources(
                    config=engine.config,
                    rns_layout=engine._rns_layout,
                    device=device,
                    ntt_backend=engine._ntt_backend,
                    rns_dtype=engine.dtype,
                )
            return resources

        def build(symbol: str, selection: Mapping[str, object]):
            kind, item = (
                cast(str, selection["kind"]),
                cast(Mapping[str, object], selection["item"]),
            )
            if kind == "device":
                kind, item = (
                    cast(str, item["kind"]),
                    cast(Mapping[str, object], item["item"]),
                )
            token = json.dumps([kind, item], sort_keys=True)
            if token not in found:
                resources = resources_for(tables[symbol][1].device)
                found[token] = (
                    table_tensors(resources, item)
                    if kind == "table"
                    else operation_tables(kind, resources, item)
                )
            return found[token][cast(int, selection["position"])]

        return build

    built, embedded = export_tables(writer, tables, builders)
    records["tables"].update(built)
    tensors.update(embedded)
    writer.devices.update(
        torch.device(cast(str, record["device"]))
        for group in records.values()
        for record in group.values()
        if cast(str, record["device"]).startswith("cuda")
    )
    manifest, stored = writer.build(execution)
    stored.update(tensors)
    manifest["materials"] = {
        kind: list(group.values()) for kind, group in records.items()
    }
    manifest["signatures"] = signature_records
    manifest["prepare"] = prepare
    manifest["config"] = engine.config.dumps()
    manifest["parameters"] = list(function.__signature__.parameters)
    manifest["rank"] = _schedule_rank(function)
    manifest["default_groups"] = sorted(default_groups)
    save_artifact(path, manifest, stored, overwrite=overwrite)


def _with_payload(value: object, payload: Sequence[torch.Tensor]) -> object:
    """``value`` with the Tensors of :func:`._link._payload` replaced by ``payload``."""
    if isinstance(value, torch.Tensor):
        return payload[0]
    result = copy(value)
    object.__setattr__(result, "data", payload[0])
    if len(payload) > 1:
        object.__setattr__(result, "implicit_data", payload[1])
    return result


def _preparation_entry(
    writer: Any,
    name: str,
    preparation: Preparation,
    engine: Engine,
    materials: Mapping[str, object],
    arguments: Mapping[str, object],
    artifact_symbol: Callable[[str, int, torch.Tensor], str],
    records: dict[str, dict[str, dict[str, object]]],
    tensors: dict[str, torch.Tensor],
    prepare: dict[str, dict[str, object]],
) -> tuple[dict[tuple[str, int], str], list[list[object]]]:
    """Write the preparation function as the per-call entry ``name`` and return the artifact symbols of its outputs by material and payload position, and the argument path and payload position of each caller Tensor it reads.

    The entry's inputs are the payloads of the materials the preparation function reads: those located in the call arguments are caller Tensors, the others are embedded. Plaintext encoding in the entry reads and advances the artifact's rounding state.
    """
    from fhelium.backend._artifact import embedded_record, material_record
    from fhelium.backend.lowering import compile_fragment
    from fhelium.backend.runner import State
    from fhelium.native.artifact import ExportError as NativeExportError

    from .mlir._interpret import run_function

    inputs: list[object] = []
    sources: list[list[object]] = []
    samples: list[torch.Tensor] = []
    order = sorted(preparation.inputs & materials.keys())
    for material in order:
        for position, tensor in enumerate(_payload(materials[material])):
            tensor = cast(torch.Tensor, tensor)
            samples.append(tensor)
            if material in arguments:
                inputs.append({"argument": len(sources)})
                sources.append([_plain(arguments[material]), position])
                continue
            symbol = artifact_symbol(material, position, tensor)
            records["weights"].setdefault(
                symbol, embedded_record(symbol, tensor, tensors)
            )
            inputs.append(symbol)

    def lower(builder: Any, values: tuple[object, ...]) -> list[torch.Tensor]:
        bound = dict(materials)
        remaining = iter(values)
        for material in order:
            count = len(_payload(materials[material]))
            bound[material] = _with_payload(
                materials[material],
                [cast(torch.Tensor, next(remaining)) for _ in range(count)],
            )
        results = run_function(preparation.function, engine, (), bound)
        return [
            cast(torch.Tensor, tensor)
            for result in results
            for tensor in _payload(result)
        ]

    def binding(bound: object) -> str | None:
        if isinstance(bound, State) and bound.field == "seed":
            tensor = getattr(bound.resource, "seed")
            symbol = f"rounding.{tensor.device}"
            records["rounding"][symbol] = {
                **material_record(symbol, tensor),
                "kind": "rounding_state",
            }
            return symbol
        return None

    fragment = compile_fragment(lower, samples)
    try:
        writer.entry(name, fragment.function, binding=binding)
    except NativeExportError as error:
        raise ExportError(str(error)) from None
    outputs: dict[tuple[str, int], str] = {}
    names: list[str] = []
    for material in preparation.symbols:
        for position, tensor in enumerate(_payload(materials[material])):
            tensor = cast(torch.Tensor, tensor)
            symbol = artifact_symbol(material, position, tensor)
            records["weights"][symbol] = {
                **material_record(symbol, tensor, "prepare"),
                "entry": name,
                "output": len(names),
            }
            outputs[(material, position)] = symbol
            names.append(symbol)
    prepare[name] = {"entry": name, "inputs": inputs, "outputs": names}
    return outputs, sources


def _schedule_rank(function: CompiledCallable) -> int | None:
    """The process rank the source reads while it is captured, else None.

    Collectives read the group rank and size when they run. A source that reads ``torch.distributed.get_rank``, or whose reads cannot be identified, records the rank of the exporting process.
    """
    import torch.distributed as torch_distributed

    from ._source import CacheIneligible, source_identity

    if not torch_distributed.is_initialized():
        return None
    try:
        identity = source_identity(
            function._source, material_names=function._material_names
        )
    except CacheIneligible:
        return torch_distributed.get_rank()
    return torch_distributed.get_rank() if identity.reads_rank else None


def _bind_groups(
    loaded: Any, rank: int | None, groups: Mapping[str, object] | None
) -> None:
    import torch.distributed as torch_distributed

    symbols = {
        group["symbol"]
        for entry in loaded.manifest["entries"].values()
        for group in entry.get("groups", ())
    }
    if rank is not None or symbols:
        if not torch_distributed.is_initialized():
            raise RuntimeError(
                "the artifact runs collectives or was captured for one process rank; initialize torch.distributed before loading it"
            )
    if rank is not None and torch_distributed.get_rank() != rank:
        raise RuntimeError(
            f"the artifact was captured for process rank {rank}; this process has rank {torch_distributed.get_rank()}"
        )
    for symbol in sorted(symbols):
        group = (groups or {}).get(symbol)
        if group is None and (
            symbol == "world"
            or symbol in loaded.manifest.get("default_groups", ())
        ):
            group = torch_distributed.group.WORLD
        if group is None:
            raise ValueError(
                f"supply the process group for artifact group {symbol!r}"
            )
        loaded.bind_group(symbol, cast(Any, group).group_name)


@dataclass(frozen=True)
class ArtifactMaterial:
    """The manifest record of a material an artifact declares.

    ``kind`` names the manifest section (``keys``, ``rounding``, ``tables``, ``weights`` or ``plaintext_tables``); ``role`` is the value type of a key. ``binding`` states who supplies the Tensor: ``caller``, ``embedded`` (stored in the artifact), ``built`` (computed by the ``tables`` entry while loading), ``prepare`` (computed from call arguments by a per-call preparation entry) or ``table`` (the addresses of the plaintext items of bound members, written by the loader). ``layout`` holds the prime and digit layout fields of a key. ``bound`` reports whether a Tensor is bound when the record is read.
    """

    symbol: str
    kind: str
    role: str | None
    shape: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device
    binding: str
    layout: Mapping[str, object] | None
    bound: bool


class _Materials(Mapping[str, ArtifactMaterial]):
    def __init__(self, loaded: LoadedArtifact) -> None:
        self._loaded = loaded
        self._kinds = {
            record["symbol"]: kind
            for kind, records in loaded.manifest.get("materials", {}).items()
            for record in records
        }

    def __getitem__(self, symbol: str) -> ArtifactMaterial:
        record = self._loaded.materials[symbol]
        layout = record.get("layout")
        return ArtifactMaterial(
            symbol,
            self._kinds[symbol],
            record.get("role"),
            tuple(record["shape"]),
            getattr(torch, record["dtype"].removeprefix("torch.")),
            self._loaded.place(record["device"]),
            record["binding"],
            None
            if layout is None
            else {name: _frozen(value) for name, value in layout.items()},
            symbol not in set(self._loaded.artifact.unbound()),
        )

    def __iter__(self) -> Iterator[str]:
        return iter(self._loaded.materials)

    def __len__(self) -> int:
        return len(self._loaded.materials)


def _mismatches(
    loaded: LoadedArtifact, symbols: Iterable[str], keys: Iterable[object]
) -> list[str]:
    """The layout fields in which each supplied key differs from a key material in ``symbols`` of its role and rotation step."""
    wanted = set(symbols)
    found = []
    for record in loaded.manifest["materials"].get("keys", ()):
        exported = record["layout"]
        if record["symbol"] not in wanted:
            continue
        for key in keys:
            if (
                isinstance(key, KeySwitchKey)
                and type(key).__name__ == record["role"]
                and getattr(key, "rotation_step", None)
                == exported.get("rotation_step")
            ):
                fields = "; ".join(
                    f"{name}: exported {exported.get(name)}, supplied {value}"
                    for name, value in key_layout(key).items()
                    if exported.get(name) != value
                )
                found.append(
                    f"Key material {record['symbol']} has another layout ({fields})."
                )
    return found


def _bind_key(loaded: LoadedArtifact, key: object) -> tuple[str, ...]:
    from fhelium.serialization.value import ValueEnvelope

    shapes = {
        tuple(record["shape"])
        for record in loaded.manifest["materials"].get("keys", ())
    }
    if isinstance(key, KeySwitchKey) and tuple(key.data.shape) not in shapes:
        # A compact key, such as one returned by load_value, is expanded on
        # its device unless the artifact was captured with compact keys.
        key = key.expand()
    envelope = ValueEnvelope.from_value(cast(Any, key))
    # A live key holds its expanded rows; binding them shares the key's storage.
    return tuple(
        loaded.artifact.bind_key(
            envelope.value_type,
            json.dumps(envelope.metadata),
            {"data": cast(Any, key).data},
        )
    )


@dataclass
class _Stored:
    """One specialization stored in an artifact."""

    function: ArtifactFunction
    signature: CallSignature
    matches: Any
    structure: object
    positions: tuple[int, ...]
    located: dict[str, tuple[list[tuple], int]]
    results: Any
    # The per-call preparation entry, the argument path and payload position of each caller Tensor it reads, and the materials it reads.
    prepare: str | None = None
    prepare_arguments: tuple[tuple[list[tuple], int], ...] = ()
    prepare_materials: tuple[str, ...] = ()
    prepared_versions: tuple | None = None

    def refresh(self, artifact: Any, call: Sequence[object]) -> None:
        """Run the per-call preparation entry when a Tensor it reads was replaced or modified since its last run."""
        if self.prepare is None:
            return
        arguments = [
            cast(torch.Tensor, _payload(_resolve(call, path))[position])
            for path, position in self.prepare_arguments
        ]
        versions = tuple(
            (id(tensor), _version(tensor))
            for tensor in (
                *arguments,
                *(
                    artifact.material(symbol)
                    for symbol in self.prepare_materials
                ),
            )
        )
        if versions != self.prepared_versions:
            artifact.refresh(self.prepare, arguments)
            self.prepared_versions = versions


class LoadedFunction:
    """Call the specializations stored in an artifact.

    A call flattens its arguments as the compiled callable does, selects the specialization whose recorded argument structure and conditions match the leaves and runs its entry through the artifact's Runners. Materials that the specialization located in the call arguments are bound from them first, and its per-call preparation entry, which encodes call-argument Tensors such as public masks or weights, runs when one of the Tensors it reads was replaced or modified (by Tensor version counter) since its last run.

    :attr:`materials` describes the materials the artifact declares. A caller replaces one either in place, by writing into the Tensor :meth:`material` returns, or with :meth:`bind` and :meth:`bind_key`, which the entries read from their next run on; a Tensor with the previous address and layout keeps the captured CUDA Graphs, and another Tensor makes the entries capture them again. The caller orders these writes and bindings against running calls, for example by issuing them on the stream the calls run on.
    """

    def __init__(
        self,
        loaded: LoadedArtifact,
        specializations: tuple[_Stored, ...],
        parameters: tuple[str, ...],
    ) -> None:
        self.artifact = loaded
        self.specializations = specializations
        self._parameters = parameters

    @property
    def materials(self) -> Mapping[str, ArtifactMaterial]:
        """The materials the artifact declares, by symbol."""
        return _Materials(self.artifact)

    @property
    def devices(self) -> Mapping[torch.device, torch.device]:
        """Each device the artifact uses, mapped to the device it runs on in this process.

        The first item is the execution device, which the Ciphertext arguments and results lie on; the others are further CUDA devices that the exported function placed Tensors on.
        """
        return MappingProxyType(self.artifact.devices)

    def material(self, symbol: str) -> torch.Tensor:
        """Return the Tensor bound to material ``symbol``."""
        if symbol in self.artifact.artifact.unbound():
            raise KeyError(f"material {symbol} is not bound")
        return self.artifact.artifact.material(symbol)

    def bind(self, materials: Mapping[str, torch.Tensor]) -> None:
        """Bind the Tensors in ``materials`` by symbol; each must have the declared shape, dtype and device."""
        for symbol, value in materials.items():
            self.artifact.artifact.bind(symbol, value)

    def bind_key(self, key: object) -> tuple[str, ...]:
        """Bind ``key`` to every key material whose role and layout it matches and return their symbols.

        The artifact's key switches are built for the layouts of the exported keys, so a key binds only to materials with the same prime rows and digit partition. A key that matches no material but has the role and rotation step of one raises :class:`ValueError` listing the layout fields that differ.
        """
        bound = _bind_key(self.artifact, key)
        if not bound:
            symbols = [
                record["symbol"]
                for record in self.artifact.manifest["materials"].get(
                    "keys", ()
                )
            ]
            mismatched = _mismatches(self.artifact, symbols, (key,))
            if mismatched:
                raise ValueError(" ".join(mismatched))
        return bound

    def __call__(self, *args: object, **kwargs: object) -> Any:
        values = list(args)
        for name in self._parameters[len(args) :]:
            if name in kwargs:
                values.append(kwargs[name])
        leaves: list[object] = []
        structure = (
            None
            if not any(type(value) in (tuple, list, dict) for value in values)
            else _encode_arguments(_flatten(tuple(values), leaves))
        )
        if structure is None:
            leaves = values
        call = tuple(leaves)
        for stored in self.specializations:
            if stored.structure == structure and stored.matches(call):
                for symbol, (path, position) in stored.located.items():
                    tensor = _payload(_resolve(call, path))[position]
                    if tensor is not self.artifact.artifact.material(symbol):
                        self.artifact.artifact.bind(symbol, tensor)
                stored.refresh(self.artifact.artifact, call)
                payloads = [
                    cast(Ciphertext, call[i]).data for i in stored.positions
                ]
                return _returned(stored.results, stored.function(*payloads))
        raise SpecializationMiss(
            "No specialization stored in the artifact matches these arguments"
        )


def _path(steps: Sequence[Sequence[object]]) -> list[tuple]:
    return [tuple(_frozen(item) for item in step) for step in steps]


def load(
    path: str | os.PathLike[str],
    *,
    keys: Mapping[str, object] | Iterable[object] = (),
    device: torch.device
    | str
    | Mapping[torch.device | str, torch.device | str]
    | None = None,
    graph: bool | str = "auto",
    groups: Mapping[str, object] | None = None,
    seed: int | None = None,
) -> LoadedFunction:
    """Load an artifact written by :func:`export` and return its callable.

    ``keys`` supplies the keys the artifact declares, as a mapping from material symbol or as key objects matched to the recorded roles and layouts. The artifact's key switches are built for the exported layouts, so a key object binds only to materials with the same prime rows and digit partition; when a key material stays unbound, the ValueError lists the layout fields in which the supplied keys of its role and step differ. ``device`` places the artifact's CUDA devices. A single CUDA device, such as ``"cuda:1"``, places the execution device, the device the Ciphertext arguments lay on in the example calls, on that device. A mapping from artifact CUDA devices to CUDA devices, such as ``{"cuda:0": "cuda:2", "cuda:1": "cuda:3"}``, places each device it names as ``torch.load(map_location=...)`` maps storage devices. Devices that ``device`` does not name keep their index, so an artifact of a function that also placed Tensors on ``cuda:1`` uses ``cuda:1`` again; without ``device``, the execution device is placed on the current CUDA device. An artifact that uses a CUDA device this process does not have, for example a two-GPU artifact loaded on a one-GPU machine, raises a ValueError that names the device to map. :attr:`LoadedFunction.devices` reports the placement. ``graph`` selects Graph execution as in :func:`fhelium.compile.compile`. ``groups`` maps the process-group symbols of the artifact's collectives to ``torch.distributed`` process groups; a group captured as the default process group binds the default group unless ``groups`` supplies one. An artifact captured from a source that reads the process rank runs only on the rank that exported it. Plaintext encoding and scalar arithmetic in the artifact round with one random stream per device, derived from ``seed`` as ``Engine(rng_seed=seed)`` derives it, or seeded from the operating system. The artifact's ``tables`` entry runs once while loading.
    """
    from fhelium.backend.runner import ArtifactFunction, LoadedArtifact
    from fhelium.config import CkksConfig
    from fhelium.native.artifact import read_container_header

    from .mlir._compile import _Results

    metadata, _ = read_container_header(path)
    manifest = json.loads(metadata["fhelium.manifest"])
    signatures = manifest["signatures"]
    if not isinstance(device, Mapping):
        device = torch.device(
            device
            if device is not None
            else "cuda"
            if manifest["devices"]["execution"].startswith("cuda")
            else "cpu"
        )
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
    loaded = LoadedArtifact(os.fspath(path), device)
    placed = loaded.device
    _bind_groups(loaded, manifest.get("rank"), groups)
    if isinstance(keys, Mapping):
        objects = []
        for symbol, value in keys.items():
            if symbol in loaded.materials:
                loaded.artifact.bind(
                    symbol, cast(torch.Tensor, getattr(value, "data", value))
                )
            else:
                objects.append(value)
    else:
        objects = list(keys)
    for key in objects:
        _bind_key(loaded, key)
    unbound = set(loaded.artifact.unbound())
    records = [
        record
        for record in loaded.manifest["materials"].get("keys", ())
        if record["symbol"] in unbound
    ]
    if records:
        missing = ", ".join(f"{r['symbol']} ({r['role']})" for r in records)
        mismatched = _mismatches(
            loaded, (r["symbol"] for r in records), objects
        )
        raise ValueError(
            " ".join(
                [
                    f"No supplied key matches artifact keys {missing}.",
                    *mismatched,
                ]
            )
        )
    if seed is not None:
        loaded.artifact.seed_rounding(seed)
    loaded.artifact.prepare()
    config = CkksConfig.parse(manifest["config"])
    graphs = bool(graph) and placed.type == "cuda"
    specializations = []
    for item in signatures:
        signature = _signature(item["arguments"], loaded)
        entry = item["entry"]
        function = (
            ArtifactFunction(
                loaded, f"{entry}.graphs", graphs=True, adaptive=graph == "auto"
            )
            if graphs and item["graphs"]
            else ArtifactFunction(loaded, entry)
        )
        specializations.append(
            _Stored(
                function,
                signature,
                prepare_match(
                    signature,
                    tuple(_argument_type(a.kind) for a in signature.arguments),
                ),
                item["structure"],
                tuple(item["positions"]),
                {
                    symbol: (_path(steps), position)
                    for symbol, (steps, position) in item["located"].items()
                },
                _Results(
                    config,
                    [
                        (index, ValueState(*_state(state)))
                        for index, state in enumerate(item["states"])
                    ],
                    _decode_structure(item["output_structure"]),
                ),
                prepare=item.get("prepare"),
                prepare_arguments=tuple(
                    (_path(steps), position)
                    for steps, position in item.get("prepare_arguments", ())
                ),
                prepare_materials=tuple(
                    source
                    for source in manifest["prepare"][item["prepare"]]["inputs"]
                    if isinstance(source, str)
                )
                if item.get("prepare")
                else (),
            )
        )
    return LoadedFunction(
        loaded, tuple(specializations), tuple(manifest["parameters"])
    )


__all__ = [
    "ArtifactMaterial",
    "ExportError",
    "LoadedFunction",
    "export",
    "key_layout",
    "load",
]
