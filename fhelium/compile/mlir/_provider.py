"""The work of compiler IR operations that the cost model of compiler passes evaluates.

Compiler passes query a provider (``fhelium-compiler/Cost/Graph.h``) for the work of an operation. A provider that has not seen an operation's signature lowers its isolated module here: CKKS operations to RNS operations, then :func:`~._link.link` without execution, and runs the linked fragments in record mode on meta Tensors, which notes the launches of native operations and executes none. The recorded launches become the operation's work graph, whose accesses name the operation's slots.
"""

from __future__ import annotations

import bisect
import contextlib
import functools
import hashlib
import json
from collections.abc import Callable, Iterator, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from fhelium._mlir import ir
from fhelium._mlir._mlir_libs import _fhelium_cost
from fhelium._mlir.dialects import fhelium_ckks as ck
from fhelium._mlir.dialects import func
from fhelium._mlir.passmanager import PassManager
from fhelium.values import Ciphertext, KeySwitchKey, Plaintext

from ._capture import CapturedFunction
from ._ir import (
    _ELEMENT_TYPES,
    set_module_parameters,
    ciphertext_type,
    create_context,
    key_type,
    value_state,
)
from ._link import (
    _python,
    _value_state,
    constant_tensors,
    key_rows,
    key_switch_resources,
    link,
    plaintext_group,
    register_backend,
)

_SELECTED = "fhelium.strategy.key_layout"
_SOURCE = "fhelium.strategy.key_source"
_LOWERING = (
    "builtin.module(func.func(fhelium-lower-ckks-to-rns{key-switches=true}),"
    "func.func(fhelium-cse))"
)
_OPERAND, _RESULT, _WORKSPACE, _CONSTANT, _VIEW = range(5)


def provider(
    captured: CapturedFunction,
    engine: Any,
    device: torch.device,
    target: Any,
    materials: Mapping[str, object] | None = None,
) -> Any:
    """The provider of operation work for the passes of ``captured``, whose materials ``materials`` (the captured bindings by default) supply the keys, plaintexts and tables of operations; None without a Target or a CUDA device to record on.

    Launch code sizes grids for the multiprocessors of ``target``; the work is kept in the process and under :func:`~fhelium.compile.cost.cost_directory` by the build, the files of the implementation that records it (:func:`_implementation`), the residue dtype, the NTT implementation and that multiprocessor count.
    """
    from fhelium import knobs
    from fhelium.compile.cost import CostModel, build_identity, cost_directory
    from fhelium.compile.cost._tables import (
        operation_uncertainty,
        calibration_status,
    )

    if target is None or not torch.cuda.is_available():
        return None
    if device.type != "cuda":
        device = torch.device("cuda", torch.cuda.current_device())
    multiprocessors = int(target.get("devices.gpu.multiprocessors"))
    identity = repr(
        (
            sorted(build_identity().items()),
            _implementation(),
            str(engine.dtype),
            engine.ntt_backend_name(device),
            multiprocessors,
        )
    )
    digest = hashlib.sha256(identity.encode()).hexdigest()[:32]
    register_backend(captured.context)
    lowering = _Lowering(
        captured,
        engine,
        device,
        multiprocessors,
        captured.materials if materials is None else materials,
    )
    return _fhelium_cost.cached_provider(
        lowering,
        CostModel(target).prices,
        operation_uncertainty(target),
        engine.dtype.itemsize,
        engine.parameters.ring.sigma,
        _ntt_policy(device, engine.parameters.ring.N),
        identity,
        str(cost_directory() / "work" / digest)
        if knobs.cache_dir is not None
        else "",
        calibrated=calibration_status(target)["calibrated"],
    )


def rotation_cost(
    engine: Any,
    device: torch.device,
    target: Any,
    *,
    basis: tuple[int, ...],
    key: KeySwitchKey,
    batch_shape: tuple[int, ...],
    output_domain: str,
    count: int,
) -> tuple[float, int] | None:
    """Estimated seconds and workspace bytes of one hoisted ``rotate_many`` of ``count`` rotations of a coefficient-domain ciphertext on the chain basis ``basis`` with keys of ``key``'s layout, results in ``output_domain``; None without a provider (:func:`provider`)."""
    context = create_context()
    with context, ir.Location.unknown():
        source = ciphertext_type(
            context,
            prime_ids=basis,
            scale=engine.parameters.chain.scale(basis),
            batch_shape=batch_shape,
        )
        module = ir.Module.create()
        set_module_parameters(module.operation, engine.parameters)
        with ir.InsertionPoint(module.body):
            function = func.FuncOp("entry", ([source], []))
            block = function.add_entry_block()
        with ir.InsertionPoint(block):
            keys = [
                ck.MaterialOp(
                    key_type(
                        context, "rotation", key.prime_ids, key.digit_prime_ids
                    ),
                    f"key{index}",
                ).result
                for index in range(count)
            ]
            rotated = ck.RotateManyOp(
                block.arguments[0],
                keys,
                list(range(1, count + 1)),
                use_hoisting=True,
                output_domain=output_domain,
            )
            func.ReturnOp([])
        materials: dict[str, object] = {
            f"key{index}": replace(key, rotation_step=index + 1)
            for index in range(count)
        }
        captured = CapturedFunction(
            context, module, engine.parameters, materials, []
        )
        found = provider(captured, engine, device, target)
        if found is None or not found.calibrated:
            return None
        return _fhelium_cost.estimate(rotated.operation, found)


def _ntt_policy(device: torch.device, ring_dimension: int) -> str:
    """The NTT algorithm of generated transforms on ``device`` (the Triton fusion's default selection)."""
    from fhelium.backend.ntt._selection import select_policy

    policy = select_policy(
        device_type=device.type, log_n=ring_dimension.bit_length() - 1
    )
    return "" if policy is None else policy.name


@functools.cache
def _implementation() -> str:
    """Digest of the sizes and modification times of the native libraries and the FHElium Python sources that lower, record and describe operation work; the build identity changes only with operator schemas and versions."""
    import fhelium
    from fhelium.native.runtime import native_status

    files = [
        *(native_status().sdk_root / "lib").iterdir(),
        *Path(_fhelium_cost.__file__).parent.iterdir(),
        *Path(fhelium.__file__).parent.rglob("*.py"),
    ]
    stats = sorted(
        (str(path), status.st_size, status.st_mtime_ns)
        for path in files
        if path.is_file() and (status := path.stat())
    )
    return hashlib.sha256(repr(stats).encode()).hexdigest()


@contextlib.contextmanager
def providing(context: ir.Context, found: Any) -> Iterator[Any]:
    """Register ``found`` as the provider of the passes that run in ``context`` within this block; ``context`` runs passes on the calling thread meanwhile, since the provider can call back into Python."""
    if found is None:
        yield found
        return
    _fhelium_cost.set_provider(context, found)
    try:
        yield found
    finally:
        _fhelium_cost.set_provider(context, None)


def constant_storages(
    engine: Any, device: torch.device, materials: Mapping[str, object]
) -> Callable[[str], tuple[str, int, int] | None]:
    """The storage of a constant of an operation's work on ``device`` by its token, the JSON text of its recipe (:func:`~._link.constant_tensors`), for ``function_graph``: the storage's identity, the constant's byte offset in it and the storage's bytes, or None for a constant that is not a Tensor."""
    resources = engine._dispatcher_for(device).device_resources

    @functools.cache
    def storage(token: str) -> tuple[str, int, int] | None:
        (tensor,) = constant_tensors(
            [tuple(json.loads(token))],
            resources,
            materials,
            lambda target: engine._dispatcher_for(target).device_resources,
        )
        if not isinstance(tensor, torch.Tensor):
            return None
        found = tensor.untyped_storage()
        return (
            f"{tensor.device}:{found.data_ptr():x}",
            int(tensor.storage_offset()) * tensor.element_size(),
            found.nbytes(),
        )

    return storage


class _Lowering:
    """The work of an isolated operation module (``isolate`` of ``fhelium-compiler/Cost/Graph.h``)."""

    def __init__(
        self,
        captured: CapturedFunction,
        engine: Any,
        device: torch.device,
        multiprocessors: int,
        materials: Mapping[str, object],
    ) -> None:
        self.captured = captured
        self.engine = engine
        self.device = device
        self.resources = engine._dispatcher_for(device).device_resources
        self.multiprocessors = multiprocessors
        self.materials = materials
        # The QP rows of the program's keys, which share their prime rows.
        self.qp_ids = next(
            (
                value.prime_ids
                for value in materials.values()
                if isinstance(value, KeySwitchKey)
            ),
            None,
        )
        self.pass_manager: Any = None

    def __call__(self, module: ir.Module) -> tuple[dict[str, Any], list[tuple]]:
        from fhelium.backend.lowering import Fragment
        from fhelium.backend.schedule import fragment_function
        from fhelium.compile.cost._describe import (
            _build,
            _native,
            _table,
            schedule_kernels,
        )
        from fhelium.compile.cost._model import work_columns

        context = self.captured.context
        entry = module.body.operations[0]
        block = entry.regions[0].blocks[0]
        op = list(block.operations)[-2]
        # The first operand position of each argument of the entry.
        positions: dict[int, int] = {}
        for index, operand in enumerate(op.operands):
            if isinstance(operand.owner, ir.Block):
                positions.setdefault(
                    ir.BlockArgument(operand).arg_number, index
                )
        materials = self._materials(module)
        if op.name.startswith("fhelium_ckks."):
            if self.pass_manager is None:
                self.pass_manager = PassManager.parse(_LOWERING, context)
            self.pass_manager.run(module.operation)
        # QP rows: those of the key switch of a table of the operation, else
        # of the program's keys.
        qp_ids = self.qp_ids
        for table in block.operations:
            if table.name != "fhelium_rns.table":
                continue
            description = cast(
                dict[str, Any], _python(table.attributes["description"])
            )
            if description.get("kind") == "key_switch":
                _, facts = key_switch_resources(self.resources, description)
                qp_ids = key_rows(description["key_prime_ids"], facts)
                break
        arguments = [
            self._argument(argument.type, qp_ids)
            for argument in block.arguments
        ]
        captured = CapturedFunction(
            context,
            module,
            self.captured.parameters,
            materials,
            list(range(len(op.results))),
            calls=self.captured.calls,
        )
        linked, _ = link(
            captured, self.engine, arguments, materials=materials, execute=False
        )
        native = _native()
        values: dict[int, Any] = {}
        # Slots of the work: arguments, constants, then results.
        slots: list[tuple] = []
        ranges: list[tuple[int, int, int, int]] = []

        def tensor_range(tensor: torch.Tensor) -> tuple[int, int]:
            start = tensor.data_ptr()
            span = (
                sum((n - 1) * s for n, s in zip(tensor.shape, tensor.stride()))
                + 1
                if tensor.numel()
                else 0
            )
            return start, start + span * tensor.element_size()

        for index, argument in enumerate(arguments):
            sample = argument.data
            tensor = values[index] = native.record_input(
                torch.empty_strided(
                    tuple(sample.shape),
                    tuple(sample.stride()),
                    dtype=sample.dtype,
                    device="meta",
                )
            )
            start, end = tensor_range(tensor)
            ranges.append((start, end, len(slots), start))
            slots.append((_OPERAND, positions[index], 0, end - start, 0, 0, ""))
        for slot, tensor in linked.initial.items():
            if not isinstance(tensor, torch.Tensor):
                values[slot] = tensor
                continue
            tensor = values[slot] = native.record_input(tensor)
            start, end = tensor_range(tensor)
            ranges.append((start, end, len(slots), start))
            slots.append(
                (
                    _CONSTANT,
                    -1,
                    0,
                    end - start,
                    0,
                    0,
                    json.dumps(linked.sources[slot], sort_keys=True),
                )
            )
        functions = [
            fragment_function(cast(Fragment, fragment), direct=False)
            for fragment, _, _ in linked.program
        ]
        native.record_begin(self.multiprocessors, self.device.index or 0)
        try:
            for index, (function, (_, inputs, outputs)) in enumerate(
                zip(functions, linked.program)
            ):
                results = function(*(values[slot] for slot in inputs))
                values.update(zip(outputs, results))
                for slot in linked.releases[index]:
                    del values[slot]
        except BaseException:
            native.describe_abandon()
            raise
        tables = native.record_end()
        held = []
        operands = ranges[: len(arguments)]
        for index, (slot, _) in enumerate(linked.outputs):
            tensor = values[slot]
            start, end = tensor_range(tensor)
            held.append(tensor.untyped_storage().data_ptr())
            # A result within an operand is a view of it.
            within = next(
                (
                    argument
                    for argument, (low, high, _, _) in enumerate(operands)
                    if low <= start and end <= high
                ),
                None,
            )
            if within is not None:
                slots.append(
                    (
                        _VIEW,
                        index,
                        positions[within],
                        end - start,
                        start - operands[within][0],
                        0,
                        "",
                    )
                )
                continue
            ranges.append((start, end, len(slots), start))
            slots.append((_RESULT, index, 0, end - start, 0, 0, ""))
        generated: dict[str, Any] = {}
        for function in functions:
            generated.update(schedule_kernels(function))
        with torch.cuda.device(self.device):
            description = _build(tables, generated, {}, [])
        n = len(description)
        # Storage that the recording allocated other than results: workspaces
        # over the nodes from their allocation to their release.
        allocated: dict[int, tuple[int, int]] = {}
        for flag, _, address, size, nodes in _table(tables[7]).tolist():
            if flag:
                allocated[address] = (size, nodes)
            elif address in allocated:
                size, start = allocated.pop(address)
                if address not in held:
                    ranges.append(
                        (address, address + size, len(slots), address)
                    )
                    slots.append((_WORKSPACE, -1, 0, size, start, nodes, ""))
        for address, (size, start) in allocated.items():
            if address not in held:
                ranges.append((address, address + size, len(slots), address))
                slots.append((_WORKSPACE, -1, 0, size, start, n, ""))
        ranges.sort()
        starts = [item[0] for item in ranges]
        columns = work_columns(description)
        addresses = columns["address"]
        value = np.full(len(addresses), -1, np.int64)
        offset = np.zeros(len(addresses), np.int64)
        for access, address in enumerate(addresses.tolist()):
            if not address:
                continue
            # The innermost range that holds the address.
            position = bisect.bisect_right(starts, address)
            for item in reversed(ranges[:position]):
                if address < item[1]:
                    value[access] = item[2]
                    offset[access] = address - item[3]
                    break
        columns["value"] = value
        columns["address"] = offset
        return columns, slots

    def _materials(self, module: ir.Module) -> dict[str, object]:
        """The materials of the functions of the isolated module, including the members of plaintext tables: bound objects, with a key of a selected or candidate layout (``fhelium.strategy.key_layout``) declared on the meta device from its source key."""
        found: dict[str, object] = {}
        for op in (
            op
            for function in module.body.operations
            for op in function.regions[0].blocks[0].operations
        ):
            if "members" in op.attributes:
                for member in cast(list[str], plaintext_group(op)["members"]):
                    found[member] = self.materials[member]
                continue
            if op.name != "fhelium_ckks.material":
                continue
            symbol = ir.StringAttr(op.attributes["symbol"]).value
            value = self.materials.get(symbol)
            shaped = op.results[0].type
            if isinstance(shaped, ir.RankedTensorType):
                # Values such as prepared weights exist only after
                # preparation; their declared type determines the work.
                with self.captured.context:
                    dtype = next(
                        d
                        for d, element in _ELEMENT_TYPES.items()
                        if element() == shaped.element_type
                    )
                value = torch.zeros(
                    tuple(shaped.shape), dtype=dtype, device=self.device
                )
            if _SELECTED in op.attributes and value is None:
                source = cast(
                    KeySwitchKey,
                    self.materials[ir.StringAttr(op.attributes[_SOURCE]).value],
                )
                layout = ir.DictAttr(op.attributes[_SELECTED])
                prime_ids = _rows(layout["prime_ids"])
                offsets = _rows(layout["digit_offsets"])
                ids = _rows(layout["digit_ids"])
                digits = tuple(ids[a:b] for a, b in zip(offsets, offsets[1:]))
                value = replace(
                    source,
                    prime_ids=prime_ids,
                    digit_prime_ids=digits,
                    seed=None,
                    seed_spec=None,
                    data=torch.empty(
                        (
                            len(digits),
                            2,
                            len(prime_ids),
                            self.engine.parameters.ring.N,
                        ),
                        dtype=source.data.dtype,
                        device="meta",
                    ),
                )
            found[symbol] = value
        return found

    def _argument(self, type_: ir.Type, qp_ids: tuple[int, ...] | None) -> Any:
        """A Ciphertext or Plaintext of ``type_`` whose payload is a fake Tensor on the recording device; a QP value has the rows ``qp_ids``."""
        state = value_state(type_)
        _, fields = _value_state(
            type_,
            self.resources,
            self.captured.parameters,
            None,
            str(self.device),
            str(self.engine.dtype),
            qp_ids,
        )
        with FakeTensorMode():
            data = torch.empty(
                cast(tuple[int, ...], fields["shape"]),
                dtype=self.engine.dtype,
                device=self.device,
            )
        value = (
            Ciphertext.__new__(Ciphertext)
            if state.kind == "ciphertext"
            else Plaintext.__new__(Plaintext)
        )
        value.data = data
        return value


def _rows(attribute: ir.Attribute) -> tuple[int, ...]:
    return tuple(ir.IntegerAttr(item).value for item in ir.ArrayAttr(attribute))


__all__ = ["provider", "providing", "rotation_cost"]
