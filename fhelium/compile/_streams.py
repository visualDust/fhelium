"""Order prepared resources across caller and preparation CUDA streams."""

from __future__ import annotations

import weakref
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import cast

import torch

from fhelium.values import TensorResident


def _tensors(value: object, out: list[torch.Tensor]) -> list[torch.Tensor]:
    """Append the CUDA Tensors of ``value``, a Tensor, a TensorResident value or a container of them, to ``out``."""
    kind = type(value)
    if kind is list or kind is tuple:
        for item in cast(Sequence[object], value):
            _tensors(item, out)
    elif isinstance(value, torch.Tensor):
        if value.is_cuda:
            out.append(value)
    elif issubclass(kind, TensorResident):
        out.extend(
            tensor
            for tensor in cast(TensorResident, value)._resident_tensors
            if tensor.is_cuda
        )
    elif isinstance(value, dict):
        for item in value.values():
            _tensors(item, out)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _tensors(item, out)
    return out


def _storages(
    values: Iterable[object],
) -> dict[tuple[torch.device, int], list[torch.Tensor]]:
    """The CUDA Tensors of ``values`` by device and storage address."""
    storages: dict[tuple[torch.device, int], list[torch.Tensor]] = {}
    for tensor in _tensors(list(values), []):
        key = (tensor.device, tensor.untyped_storage().data_ptr())
        storages.setdefault(key, []).append(tensor)
    return storages


def _record(
    devices: Iterable[torch.device],
) -> dict[torch.device, tuple[torch.cuda.Event, bool]]:
    """An event recorded on the current stream of each of ``devices``, with whether that stream captures a CUDA Graph."""
    events = {}
    for device in devices:
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(device))
        with torch.cuda.device(device):
            events[device] = (event, torch.cuda.is_current_stream_capturing())
    return events


@dataclass
class PreparedStreams:
    """Publish prepared material readiness and track its consumer streams.

    Record this object after preparation has queued its device work. Each new consumer stream waits for readiness before execution; a stream that is capturing a CUDA Graph cannot wait for uncaptured work, so the host waits for readiness instead, which CUDA permits in the relaxed capture mode, while readiness recorded in the capture is waited for in the Graph. The object registers material storage with the CUDA allocator, once per storage: views of one storage, such as the items of a batch, share one registration. Material Tensors, the Tensor attributes of the bound values, are referenced weakly, so recording does not extend their lifetime; allocator stream tracking keeps the storage of a released material from reuse until the work queued on its consumer streams completes. Stream references remain live with this object. Calls to use are serialized by the owning callable.
    """

    # The readiness event of each device and whether it was recorded in a
    # CUDA Graph capture.
    _events: dict[torch.device, tuple[torch.cuda.Event, bool]]
    # The weakly referenced material Tensors of each storage.
    _materials: tuple[tuple[weakref.ref[torch.Tensor], ...], ...]
    _consumers: dict[tuple[torch.device, int], torch.cuda.Stream] = field(
        default_factory=dict
    )

    @classmethod
    def record(
        cls,
        arguments: Iterable[object],
        material_bindings: Iterable[object],
    ) -> PreparedStreams:
        """Record preparation completion on argument and material devices."""
        materials = _storages(material_bindings)
        devices = {device for device, _ in materials}
        devices.update(
            tensor.device for tensor in _tensors(list(arguments), [])
        )
        return cls(
            _record(devices),
            tuple(
                tuple(map(weakref.ref, tensors))
                for tensors in materials.values()
            ),
        )

    def fork(self) -> PreparedStreams:
        """Retain readiness and materials for an independently linked callable."""
        return PreparedStreams(dict(self._events), self._materials)

    def use(self) -> None:
        """Order first use on each consumer stream and track material lifetimes."""
        for device, (event, captured) in self._events.items():
            stream = torch.cuda.current_stream(device)
            identity = (device, stream.cuda_stream)
            if identity in self._consumers:
                continue
            with torch.cuda.device(device):
                capturing = torch.cuda.is_current_stream_capturing()
            if capturing and not captured:
                # A capturing stream cannot wait for uncaptured work; the
                # host waits, so the captured work follows preparation.
                event.synchronize()
            else:
                stream.wait_event(event)
            for references in self._materials:
                for reference in references:
                    tensor = reference()
                    if tensor is not None:
                        if tensor.device == device:
                            tensor.record_stream(stream)
                        break
            self._consumers[identity] = stream
