from __future__ import annotations

import gc
import queue
import weakref
from dataclasses import replace

import pytest
import torch

from fhelium import Plaintext, Preset
from fhelium.eager import Engine
from fhelium.errors import ExecutionError, ExecutionInputError
from fhelium.runtime import (
    DoubleBuffer,
    ReusableValueBuffer,
    TensorSignature,
    ValueSignature,
    ValueTreeSignature,
    pin_value_tree,
    value_tree_nbytes,
)


def test_reusable_value_buffer_preserves_addresses_and_validates_before_copy() -> (
    None
):
    prototype = {
        "tensor": torch.arange(4, dtype=torch.float64),
        "values": [
            Plaintext(
                message=torch.tensor([1.0, 2.0]),
                depth=0,
                scale=16.0,
            )
        ],
    }
    buffer = ReusableValueBuffer.like(prototype, device="cpu")
    initial = buffer.value
    tensor_pointer = initial["tensor"].data_ptr()
    plaintext_pointer = initial["values"][0].message.data_ptr()

    source = {
        "tensor": torch.full((4,), 7.0, dtype=torch.float64),
        "values": [
            Plaintext(
                message=torch.tensor([3.0, 4.0]),
                depth=0,
                scale=16.0,
            )
        ],
    }
    copied = buffer.copy_from(source)
    assert copied.done()
    actual = buffer.value
    assert actual["tensor"].data_ptr() == tensor_pointer
    assert actual["values"][0].message.data_ptr() == plaintext_pointer
    torch.testing.assert_close(actual["tensor"], source["tensor"])
    torch.testing.assert_close(
        actual["values"][0].message,
        source["values"][0].message,
    )
    assert buffer.signature == ValueTreeSignature.from_value(prototype)
    assert buffer.nbytes == value_tree_nbytes(prototype)

    wrong_depth = {
        "tensor": torch.full((4,), 99.0, dtype=torch.float64),
        "values": [
            Plaintext(
                message=torch.tensor([5.0, 6.0]),
                depth=1,
                scale=16.0,
            )
        ],
    }
    with pytest.raises(ExecutionInputError, match="value signature"):
        buffer.copy_from(wrong_depth)
    torch.testing.assert_close(buffer.value["tensor"], source["tensor"])

    buffer.close()
    with pytest.raises(ExecutionError, match="closed"):
        _ = buffer.value


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_copy_handle_keeps_pinned_source_alive_until_transfer_completes() -> (
    None
):
    prototype = torch.zeros(4096, dtype=torch.float64, device="cuda:0")
    buffer = ReusableValueBuffer.like(prototype)
    target_pointer = buffer.value.data_ptr()
    source = torch.arange(4096, dtype=torch.float64).pin_memory()
    source_reference = weakref.ref(source)
    transfer_stream = torch.cuda.Stream(device=buffer.device)

    copied = buffer.copy_from(
        source,
        stream=transfer_stream,
        non_blocking=True,
    )
    del source
    gc.collect()
    assert source_reference() is not None
    assert copied.bytes_copied == prototype.numel() * prototype.element_size()

    copied.wait_on()
    torch.cuda.current_stream(buffer.device).synchronize()
    copied.synchronize()
    gc.collect()
    assert source_reference() is None
    assert buffer.value.data_ptr() == target_pointer
    torch.testing.assert_close(
        buffer.value.cpu(),
        torch.arange(4096, dtype=torch.float64),
    )
    buffer.close()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_first_cross_stream_overwrite_waits_for_buffer_initialization() -> None:
    device = torch.device("cuda:0")
    prototype = torch.full((4096,), 1.0, device=device)
    replacement = torch.full((4096,), 7.0, device=device)
    torch.cuda.synchronize(device)
    prototype_reference = weakref.ref(prototype)
    initialization_stream = torch.cuda.Stream(device=device)
    overwrite_stream = torch.cuda.Stream(device=device)

    # Delay the asynchronous CUDA-to-CUDA clone performed by ``like``. Without
    # an initialization event, the overwrite completes on its independent
    # stream first and the delayed clone deterministically restores prototype.
    with torch.cuda.stream(initialization_stream):
        torch.cuda._sleep(100_000_000)
        buffer = ReusableValueBuffer.like(prototype)

    copied = buffer.copy_from(replacement, stream=overwrite_stream)
    assert copied.event is not None
    del prototype
    gc.collect()
    assert prototype_reference() is not None

    try:
        copied.synchronize()
        initialization_stream.synchronize()
        torch.testing.assert_close(buffer.value, replacement)
    finally:
        buffer.close()

    gc.collect()
    assert prototype_reference() is None


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_copy_handle_retains_submitted_leaf_after_source_tree_mutation() -> (
    None
):
    prototype = [torch.zeros(4096, dtype=torch.float64, device="cuda:0")]
    buffer = ReusableValueBuffer.like(prototype)
    source_tensor = torch.arange(4096, dtype=torch.float64).pin_memory()
    source_reference = weakref.ref(source_tensor)
    source_tree = [source_tensor]
    transfer_stream = torch.cuda.Stream(device=buffer.device)

    copied = buffer.copy_from(
        source_tree,
        stream=transfer_stream,
        non_blocking=True,
    )
    source_tree.clear()
    del source_tensor
    gc.collect()
    assert source_reference() is not None

    copied.synchronize()
    gc.collect()
    assert source_reference() is None
    torch.testing.assert_close(
        buffer.value[0].cpu(),
        torch.arange(4096, dtype=torch.float64),
    )
    buffer.close()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_signatures_ignore_residency_but_bind_exact_value_state() -> None:
    engine = Engine(
        Preset.slots8192_scale40_depth7,
        allow_automatic_key_generation=False,
    )
    secret_key = engine.create_secret_key()
    public_key = engine.create_public_key(secret_key)
    message = torch.linspace(-0.01, 0.01, 32, dtype=torch.float64)
    cuda_value = engine.encrypt_message(message, public_key)
    cpu_value = cuda_value.cpu()

    assert TensorSignature.from_tensor(
        cuda_value.data
    ) == TensorSignature.from_tensor(cpu_value.data)
    assert ValueSignature.from_value(cuda_value) == ValueSignature.from_value(
        cpu_value
    )

    signature = ValueTreeSignature.from_value({"input": cuda_value})
    signature.validate({"input": cpu_value})
    wrong_depth = replace(cpu_value, depth=cpu_value.depth + 1)
    with pytest.raises(ExecutionInputError, match="signature differs"):
        signature.validate({"input": wrong_depth})

    del cpu_value, cuda_value, public_key, secret_key, engine
    gc.collect()
    torch.cuda.empty_cache()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_double_buffer_copies_wait_for_earlier_readers() -> None:
    device = torch.device("cuda:0")
    requests: queue.Queue = queue.Queue()
    sources = [
        torch.full((1 << 20,), float(index)).pin_memory() for index in range(6)
    ]
    for index, source in enumerate(sources):
        requests.put((index, source))
    requests.put(None)
    results = []
    with DoubleBuffer(sources[0], device=device) as buffers:
        for (index, _), value in buffers.feed(
            requests, value=lambda request: request[1]
        ):
            # A delayed reader: the copy that next refills this buffer must
            # start after it.
            torch.cuda._sleep(20_000_000)
            results.append((index, value * 1))
        torch.cuda.synchronize(device)
    for index, result in results:
        assert torch.equal(result.cpu(), sources[index])


def test_double_buffer_keeps_key_storage_form() -> None:
    engine = Engine(Preset.slots8192_scale40_depth7, rng_seed=3)
    secret = engine.create_secret_key(device="cpu")
    expanded = engine.create_rotation_key(1, secret, device="cpu")
    compact = expanded.compact()
    for key in (expanded, compact):
        with DoubleBuffer(key, device="cpu") as buffers:
            loaded = buffers.put(key).result()
        assert loaded.data.shape == key.data.shape
        assert torch.equal(loaded.data, key.data)
        assert torch.equal(loaded.seed, key.seed)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("source_device", ["cpu", "cuda:0"])
def test_pin_value_tree_preserves_views_and_transfer_lifetime(
    source_device: str,
) -> None:
    source = (
        torch.arange(96, dtype=torch.float64, device=source_device)
        .reshape(8, 12)
        .T
    )
    tree = pin_value_tree(
        {
            "tensor": source,
            "value": Plaintext(message=source.clone(), depth=0, scale=16.0),
        }
    )
    pinned = tree["tensor"]
    assert pinned.is_pinned()
    assert tree["value"].is_pinned
    assert pinned.stride() == source.stride()
    torch.testing.assert_close(pinned, source.cpu())
    view = pinned[:, 1:]
    del tree, pinned
    gc.collect()
    assert view.is_pinned()
    torch.testing.assert_close(view, source.cpu()[:, 1:])

    staging = pin_value_tree(source)
    buffer = ReusableValueBuffer.like(source, device="cuda:0")
    copied = buffer.copy_from(staging)
    del staging
    gc.collect()
    copied.synchronize()
    torch.testing.assert_close(buffer.value.cpu(), source.cpu())
    buffer.close()
