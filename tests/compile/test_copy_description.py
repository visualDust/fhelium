"""Copy descriptions record direction, devices and host allocation kind."""

from __future__ import annotations

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from fhelium.compile.cost import Description, describe, describe_program
from fhelium.compile.cost import _describe
from fhelium.native.runtime import host_numa_node


def test_copy_records_retain_pageable_host_and_device_metadata(monkeypatch):
    monkeypatch.setattr(_describe, "_architecture", lambda: "sm_80")
    nodes = torch.zeros((5, _describe._NODE_COLUMNS), dtype=torch.int64)
    nodes[:, 0] = 2
    nodes[4, 0] = 1
    nodes[:, 1] = -1
    nodes[:, 12] = 256
    nodes[:, 13:15] = -1
    nodes[:, 15:20] = torch.tensor(
        [
            [1, -1, 0, 0, 2],
            [2, 0, -1, 0, -1],
            [3, 0, 0, -1, -1],
            [4, 0, 1, -1, -1],
            [0, -2, -2, -1, -1],
        ]
    )
    empty = torch.empty((0, 6), dtype=torch.int64)
    description = _describe._build(
        (
            nodes,
            empty,
            empty,
            empty,
            empty,
            empty[:, :4],
            empty[:, :2],
            empty,
            [],
        ),
        {},
        {},
        (),
    )
    joined = Description.concatenate([description, description])
    expected = [
        ("HtoD", -1, 0, False, 2),
        ("DtoH", 0, -1, False, None),
        ("DtoD", 0, 0, None, None),
        ("PtoP", 0, 1, None, None),
        ("", None, None, None, None),
    ]
    assert [
        (
            r.copy_kind,
            r.source_device,
            r.target_device,
            r.host_pinned,
            r.host_numa,
        )
        for r in joined.records()
    ] == expected * 2
    for record in description.records()[:4]:
        assert sum(s.read_bytes for s in record.streams) == 256
        assert sum(s.write_bytes for s in record.streams) == 256


def test_copy_and_memset_keep_frame_storage_uses(monkeypatch):
    monkeypatch.setattr(_describe, "_architecture", lambda: "sm_80")
    nodes = torch.zeros((2, _describe._NODE_COLUMNS), dtype=torch.int64)
    nodes[:, 0] = torch.tensor([2, 1])
    nodes[:, 1] = -1
    nodes[:, 12] = 256
    nodes[:, 13] = -1
    nodes[:, 14] = torch.tensor([0, 1])
    nodes[0, 15:20] = torch.tensor([3, 0, 0, -1, -1])
    frames = torch.tensor(
        [[0, -1, 0, 1, 0, 2], [1, -1, 1, 2, 2, 3]], dtype=torch.int64
    )
    streams = torch.tensor(
        [
            [-1, 100, 256, 0, 100, 256, 256, 0],
            [-1, 200, 0, 256, 200, 256, 0, 0],
            [-1, 300, 0, 256, 300, 256, 0, 0],
        ],
        dtype=torch.int64,
    )
    empty = torch.empty((0, 6), dtype=torch.int64)
    description = _describe._build(
        (
            nodes,
            empty,
            empty,
            frames,
            streams,
            empty[:, :4],
            empty[:, :2],
            empty,
            ["aten::copy_", "aten::zero_"],
        ),
        {},
        {},
        (),
    )
    assert description.stream_address.tolist() == [100, 200, 300]
    assert description.stream_read.tolist() == [256, 0, 0]
    assert description.stream_write.tolist() == [0, 256, 256]
    lifetime = description.lifetimes
    uses = sorted(
        zip(
            lifetime["use_start"].tolist(),
            lifetime["use_end"].tolist(),
            strict=True,
        )
    )
    assert uses == [(0, 1), (0, 1), (1, 2)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("copy_kind", "describe_call", "host_pinned"),
    [
        ("HtoD", describe, True),
        ("DtoH", describe, True),
        ("DtoD", describe, None),
        ("PtoP", describe, None),
        ("PtoP", describe_program, None),
        ("HtoD", describe, False),
        ("DtoH", describe, False),
    ],
)
def test_copy_description_classifies_without_executing(
    copy_kind, describe_call, host_pinned
):
    if copy_kind == "PtoP" and torch.cuda.device_count() < 2:
        pytest.skip("requires two CUDA devices")
    source_device = -1 if copy_kind == "HtoD" else 0
    target_device = (
        -1 if copy_kind == "DtoH" else (1 if copy_kind == "PtoP" else 0)
    )
    source = torch.full(
        (1024,),
        7.0,
        device="cpu" if source_device < 0 else f"cuda:{source_device}",
        pin_memory=source_device < 0 and host_pinned,
    )
    target = torch.full(
        (1024,),
        -1.0,
        device="cpu" if target_device < 0 else f"cuda:{target_device}",
        pin_memory=target_device < 0 and host_pinned,
    )
    devices = {source_device, target_device} - {-1}
    original_streams = {
        device: torch.cuda.current_stream(device) for device in devices
    }
    original_device = torch.cuda.current_device()
    for device in devices:
        torch.cuda.synchronize(device)

    description = describe_call(
        lambda src, dst: dst.copy_(src, non_blocking=True), source, target
    )
    copies = [
        record for record in description.records() if record.kind == "copy"
    ]
    assert len(copies) == 1
    record = copies[0]
    assert record.copy_kind == copy_kind
    assert record.source_device == source_device
    assert record.target_device == target_device
    assert record.host_pinned is host_pinned
    host = source if source_device < 0 else target
    numa = host_numa_node(host.data_ptr()) if host_pinned is not None else -1
    assert record.host_numa == (numa if numa >= 0 else None)
    copy_rows = description.kind[description.signature] == 2
    assert description.columns["copy_host_numa"][copy_rows].tolist() == [numa]
    size = source.numel() * source.element_size()
    assert sum(stream.read_bytes for stream in record.streams) == size
    assert sum(stream.write_bytes for stream in record.streams) == size
    assert torch.equal(target.cpu(), torch.full((1024,), -1.0))
    assert torch.cuda.current_device() == original_device
    assert all(
        torch.cuda.current_stream(device) == stream
        for device, stream in original_streams.items()
    )
    target.copy_(source)
    assert torch.equal(target.cpu(), source.cpu())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("copy_kind", ["HtoD", "DtoH"])
def test_pageable_to_description_allocates_without_executing(copy_kind):
    source_device = "cpu" if copy_kind == "HtoD" else "cuda:0"
    target_device = "cuda:0" if copy_kind == "HtoD" else "cpu"
    source = torch.full((1024,), 7.0, device=source_device)
    target = torch.empty_like(source, device=target_device)
    outputs = []

    def transfer(source, target):
        result = source.to(device=target.device)
        outputs.append(result)
        return result

    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as trace:
        description = describe(transfer, source, target)
        torch.cuda.synchronize()
    assert not [
        event
        for event in trace.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
    ]
    copies = [
        record for record in description.records() if record.kind == "copy"
    ]
    assert len(copies) == 1
    record = copies[0]
    assert record.copy_kind == copy_kind
    assert record.host_pinned is False
    assert record.source_device == (-1 if copy_kind == "HtoD" else 0)
    assert record.target_device == (0 if copy_kind == "HtoD" else -1)
    assert sum(stream.read_bytes for stream in record.streams) == 4096
    assert sum(stream.write_bytes for stream in record.streams) == 4096
    (output,) = outputs
    assert output.device == target.device
    assert output.shape == source.shape
    assert output.dtype == source.dtype
    assert output.data_ptr() not in (source.data_ptr(), target.data_ptr())
    host = source if copy_kind == "HtoD" else output
    numa = host_numa_node(host.data_ptr())
    assert record.host_numa == (numa if numa >= 0 else None)
    copy_rows = description.kind[description.signature] == 2
    assert description.columns["copy_host_numa"][copy_rows].tolist() == [numa]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_raw_description_copy_requires_capture():
    source = torch.full((16,), 7.0)
    target = torch.full_like(source, -1.0, device="cuda:0")
    with pytest.raises(
        RuntimeError, match="requires an active CUDA stream capture"
    ):
        _describe._native().capture_copy_(target, source)
    assert torch.equal(target.cpu(), torch.full_like(source, -1.0))
