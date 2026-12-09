"""Single-file safetensors persistence for FHElium values."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, TypeVar, cast

import torch

from fhelium.config import CkksParameters
from fhelium.errors import ParameterDigestMismatchError
from fhelium.native.artifact import (
    decode_container,
    encode_container,
    load_container,
    read_container_header,
    save_container,
)
from fhelium.values import Ciphertext, SecretKey, TensorResident
from fhelium.serialization.value import (
    VALUE_SCHEMA_VERSION,
    ValueEnvelope,
    supported_value_types,
    validate_value_description,
)

if TYPE_CHECKING:
    from fhelium.eager import Engine

FILE_FORMAT = "fhelium-value"
TENSORS_FORMAT = "fhelium-tensors"
FILE_SCHEMA_VERSION = 2
_FORMAT_METADATA_KEY = "fhelium.format"
_SCHEMA_METADATA_KEY = "fhelium.schema_version"
_MANIFEST_METADATA_KEY = "fhelium.manifest"

T = TypeVar("T", bound=TensorResident)


@dataclass(frozen=True)
class ValueFileMetadata:
    """Validated metadata inspectable without materializing tensor payloads."""

    file_schema_version: int
    value_schema_version: int
    value_type: str
    nbytes: int
    tensor_metadata: dict[str, dict[str, Any]]
    value_metadata: dict[str, Any]
    parameter_digest: str | None = None
    """Parameter digest the value file records, if any."""


def _parameter_digest(
    parameters: Engine | CkksParameters | None, value: TensorResident | None
) -> str | None:
    """Digest of ``parameters``; a Ciphertext without them uses its Engine's."""
    if parameters is None and isinstance(value, Ciphertext):
        parameters = value._engine
    if parameters is None:
        return None
    if isinstance(parameters, CkksParameters):
        return parameters.parameter_digest()
    return parameters.parameter_digest


def _encode(
    value: TensorResident,
    *,
    allow_secret: bool,
    parameters: Engine | CkksParameters | None,
    compact: bool,
) -> tuple[dict[str, torch.Tensor], dict[str, str], ValueFileMetadata]:
    """Container tensors and metadata of one value, and its file metadata."""
    if isinstance(value, SecretKey) and not allow_secret:
        raise PermissionError(
            "SecretKey persistence is disabled by default; pass "
            "allow_secret=True only when the destination has an appropriate "
            "at-rest security policy."
        )
    envelope = ValueEnvelope.from_value(
        value,
        compact=compact,
        parameter_digest=_parameter_digest(parameters, value),
    )
    logical_tensors, payload_tensors, tensor_metadata = _pack_tensors(
        envelope.tensors
    )
    nbytes = sum(
        tensor.numel() * tensor.element_size()
        for tensor in logical_tensors.values()
    )
    manifest = {
        "file_schema_version": FILE_SCHEMA_VERSION,
        "value_schema_version": envelope.schema_version,
        "value_type": envelope.value_type,
        "nbytes": nbytes,
        "tensor_metadata": tensor_metadata,
        "value_metadata": envelope.metadata,
        **(
            {}
            if envelope.parameter_digest is None
            else {"parameter_digest": envelope.parameter_digest}
        ),
    }
    metadata = _metadata_from_manifest(manifest)
    safetensors_metadata = {
        _FORMAT_METADATA_KEY: FILE_FORMAT,
        _SCHEMA_METADATA_KEY: str(FILE_SCHEMA_VERSION),
        _MANIFEST_METADATA_KEY: json.dumps(
            manifest,
            sort_keys=True,
            separators=(",", ":"),
        ),
    }
    return payload_tensors, safetensors_metadata, metadata


def save_value(
    value: TensorResident,
    path: str | os.PathLike[str] | BinaryIO,
    *,
    allow_secret: bool = False,
    overwrite: bool = False,
    parameters: Engine | CkksParameters | None = None,
) -> ValueFileMetadata:
    """Save one value to a file path or a binary file object.

    The file uses the versioned ValueEnvelope representation. A path is written atomically; a file object receives the bytes that :func:`dumps` returns, and ``overwrite`` applies to paths only. ``parameters`` records the :meth:`~fhelium.config.CkksParameters.parameter_digest` of an Engine or configuration; a Ciphertext produced by an Engine records that Engine's digest when ``parameters`` is omitted. Saving a secret key requires ``allow_secret=True``. The file stores plaintext key data; callers must protect the destination and apply any required encryption.
    """

    payload_tensors, safetensors_metadata, metadata = _encode(
        value, allow_secret=allow_secret, parameters=parameters, compact=True
    )
    if isinstance(path, (str, os.PathLike)):
        _write_safetensors(
            payload_tensors, safetensors_metadata, path, overwrite=overwrite
        )
    else:
        path.write(encode_container(payload_tensors, safetensors_metadata))
    return metadata


def dumps(
    value: TensorResident,
    *,
    allow_secret: bool = False,
    parameters: Engine | CkksParameters | None = None,
    compact: bool = True,
) -> bytes:
    """Return the bytes of the value file that :func:`save_value` writes for ``value``.

    Key-switching and public keys with a seed and secret-key ciphertexts whose $c_1$ is still the expansion of their seed store their first component and seed rows, as files do; ``compact=False`` stores their full ``data`` instead. ``parameters`` and ``allow_secret`` have the meaning of :func:`save_value`.
    """

    payload_tensors, safetensors_metadata, _ = _encode(
        value,
        allow_secret=allow_secret,
        parameters=parameters,
        compact=compact,
    )
    return encode_container(payload_tensors, safetensors_metadata)


def _write_safetensors(
    payload_tensors: dict[str, torch.Tensor],
    safetensors_metadata: dict[str, str],
    path: str | os.PathLike[str],
    *,
    overwrite: bool,
) -> None:
    """Atomically write one safetensors container, readable by its owner only."""
    destination = Path(path).expanduser()
    parent = destination.parent
    if not parent.exists():
        raise FileNotFoundError(
            f"Value file parent directory does not exist: {parent}"
        )
    if not parent.is_dir():
        raise NotADirectoryError(parent)
    if destination.exists():
        if destination.is_dir():
            raise IsADirectoryError(destination)
        if not overwrite:
            raise FileExistsError(destination)

    save_container(
        destination, payload_tensors, safetensors_metadata, overwrite=overwrite
    )


def inspect_value(
    path: str | os.PathLike[str],
) -> ValueFileMetadata:
    """Inspect one value file without materializing its tensor payloads."""

    source = _require_value_file(path)
    try:
        raw_metadata, header = read_container_header(source)
        metadata = _metadata_from_safetensors(raw_metadata)
        _validate_payload_names(set(header), metadata)
        _validate_payload_headers(header, metadata)
        return metadata
    except Exception as error:
        if isinstance(error, (TypeError, ValueError, OSError)):
            raise
        raise ValueError(f"Invalid FHElium value file: {source}") from error


def load_value(
    path: str | os.PathLike[str] | BinaryIO,
    *,
    device: torch.device | str = "cpu",
    expected_type: type[T] | None = None,
    parameters: Engine | CkksParameters | None = None,
    check_parameters: bool = True,
) -> T:
    """Load one value from a caller-selected value-file path or binary file object.

    This is a file-codec operation: the caller owns path naming, replacement,
    and lifecycle. ``ValueStore.get`` is the separate repository operation
    for logical names, generations, checksums, and catalog transactions.
    Materialization defaults to CPU unless ``device`` selects another target.
    With ``parameters``, an Engine or configuration, a file that records a
    parameter digest must record that of ``parameters``; otherwise
    :class:`~fhelium.errors.ParameterDigestMismatchError` is raised.
    ``check_parameters=False`` skips the comparison, and files without a
    digest load without it. A file object is read to its end and decoded as
    by :func:`loads`.
    """

    if not isinstance(path, (str, os.PathLike)):
        return loads(
            path.read(),
            device=device,
            expected_type=expected_type,
            parameters=parameters,
            check_parameters=check_parameters,
        )
    source = _require_value_file(path)
    target = torch.device(device)
    try:
        raw_metadata, header = read_container_header(source)
        metadata = _metadata_from_safetensors(raw_metadata)
        _check_value_metadata(
            metadata, expected_type, parameters, check_parameters
        )
        _validate_payload_names(set(header), metadata)
        _validate_payload_headers(header, metadata)
        physical, _ = load_container(source, target)
    except Exception as error:
        if isinstance(error, (TypeError, ValueError, OSError)):
            raise
        raise ValueError(f"Invalid FHElium value file: {source}") from error
    return _materialize(physical, metadata, expected_type, str(source))


def loads(
    data: bytes | bytearray | memoryview,
    *,
    device: torch.device | str = "cpu",
    expected_type: type[T] | None = None,
    parameters: Engine | CkksParameters | None = None,
    check_parameters: bool = True,
) -> T:
    """Reconstruct one value from the bytes of a value file.

    ``data`` holds the bytes that :func:`dumps` returns or a value file contains; the other arguments have the meaning of :func:`load_value`. A secret-key ciphertext stored with its seed is returned with $c_1$ regenerated from the seed.
    """

    target = torch.device(device)
    try:
        physical, raw_metadata = decode_container(data)
        metadata = _metadata_from_safetensors(raw_metadata)
        _check_value_metadata(
            metadata, expected_type, parameters, check_parameters
        )
        header = {
            name: {
                "shape": list(tensor.shape),
                "dtype": _SAFETENSORS_DTYPE_BY_TORCH.get(str(tensor.dtype)),
            }
            for name, tensor in physical.items()
        }
        _validate_payload_names(set(header), metadata)
        _validate_payload_headers(header, metadata)
    except Exception as error:
        if isinstance(error, (TypeError, ValueError, OSError)):
            raise
        raise ValueError("Invalid FHElium value bytes") from error
    physical = {name: tensor.to(target) for name, tensor in physical.items()}
    return _materialize(physical, metadata, expected_type, "bytes")


def dump_tensors(
    tensors: Mapping[str, torch.Tensor], metadata: Mapping[str, Any]
) -> bytes:
    """Return a container holding named Tensors and JSON metadata, the encoding of messages that are not single FHElium values.

    ``metadata`` must be JSON-serializable. Tensors on a device are copied to the host; complex Tensors are stored in their native dtype. :func:`load_tensors` reverses the encoding.
    """

    return encode_container(
        tensors,
        {
            _FORMAT_METADATA_KEY: TENSORS_FORMAT,
            _MANIFEST_METADATA_KEY: json.dumps(
                metadata, sort_keys=True, separators=(",", ":")
            ),
        },
    )


def load_tensors(
    data: bytes | bytearray | memoryview,
    *,
    device: torch.device | str = "cpu",
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Return the Tensors on ``device`` and the metadata of a :func:`dump_tensors` container."""

    tensors, raw_metadata = decode_container(data, device)
    if raw_metadata.get(_FORMAT_METADATA_KEY) != TENSORS_FORMAT:
        raise ValueError(
            "Data is not an FHElium tensor container: format "
            f"{raw_metadata.get(_FORMAT_METADATA_KEY)!r}"
        )
    return tensors, json.loads(raw_metadata[_MANIFEST_METADATA_KEY])


def _check_value_metadata(
    metadata: ValueFileMetadata,
    expected_type: type | None,
    parameters: Engine | CkksParameters | None,
    check_parameters: bool,
) -> None:
    if (
        expected_type is not None
        and metadata.value_type != expected_type.__name__
    ):
        raise TypeError(
            f"Value file has type {metadata.value_type}, "
            f"expected {expected_type.__name__}"
        )
    if (
        check_parameters
        and parameters is not None
        and metadata.parameter_digest is not None
    ):
        expected = _parameter_digest(parameters, None)
        if metadata.parameter_digest != expected:
            raise ParameterDigestMismatchError(
                recorded=metadata.parameter_digest, expected=cast(str, expected)
            )


def _materialize(
    physical: dict[str, torch.Tensor],
    metadata: ValueFileMetadata,
    expected_type: type[T] | None,
    source_name: str,
) -> T:
    logical = _unpack_tensors(
        physical,
        metadata.tensor_metadata,
        source_name=source_name,
    )
    actual_nbytes = sum(
        tensor.numel() * tensor.element_size() for tensor in logical.values()
    )
    if actual_nbytes != metadata.nbytes:
        raise ValueError(
            "Value file byte count mismatch: expected "
            f"{metadata.nbytes}, got {actual_nbytes}"
        )
    envelope = ValueEnvelope(
        schema_version=metadata.value_schema_version,
        value_type=metadata.value_type,
        metadata=metadata.value_metadata,
        tensors=logical,
        parameter_digest=metadata.parameter_digest,
    )
    value = envelope.to_value()
    if expected_type is not None and type(value) is not expected_type:
        raise TypeError(
            f"Value file has type {type(value).__name__}, "
            f"expected {expected_type.__name__}"
        )
    return cast(T, value)


def _require_value_file(path: str | os.PathLike[str]) -> Path:
    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"No FHElium value file at {source}")
    return source


def _metadata_from_safetensors(
    raw_metadata: dict[str, str] | None,
) -> ValueFileMetadata:
    if raw_metadata is None:
        raise ValueError("Value file is missing safetensors metadata")
    if raw_metadata.get(_FORMAT_METADATA_KEY) != FILE_FORMAT:
        raise ValueError(
            "Unsupported value file format: "
            f"{raw_metadata.get(_FORMAT_METADATA_KEY)!r}"
        )
    if raw_metadata.get(_SCHEMA_METADATA_KEY) != str(FILE_SCHEMA_VERSION):
        raise ValueError(
            "Unsupported value file schema version: "
            f"{raw_metadata.get(_SCHEMA_METADATA_KEY)!r}"
        )
    serialized_manifest = raw_metadata.get(_MANIFEST_METADATA_KEY)
    if serialized_manifest is None:
        raise ValueError("Value file is missing its embedded manifest")
    try:
        manifest = json.loads(serialized_manifest)
    except json.JSONDecodeError as error:
        raise ValueError("Value file manifest is not valid JSON") from error
    if not isinstance(manifest, dict):
        raise ValueError("Value file manifest must be a JSON object")
    return _metadata_from_manifest(manifest)


def _metadata_from_manifest(manifest: dict[str, Any]) -> ValueFileMetadata:
    required = {
        "file_schema_version",
        "value_schema_version",
        "value_type",
        "nbytes",
        "tensor_metadata",
        "value_metadata",
    }
    missing = required.difference(manifest)
    if missing:
        raise ValueError(
            f"Value file manifest is missing fields: {sorted(missing)}"
        )
    unexpected = set(manifest).difference(required, {"parameter_digest"})
    if unexpected:
        raise ValueError(
            f"Value file manifest has unexpected fields: {sorted(unexpected)}"
        )
    if (
        type(manifest["file_schema_version"]) is not int
        or manifest["file_schema_version"] != FILE_SCHEMA_VERSION
    ):
        raise ValueError(
            "Unsupported value file schema version: "
            f"{manifest['file_schema_version']!r}"
        )
    if (
        type(manifest["value_schema_version"]) is not int
        or manifest["value_schema_version"] != VALUE_SCHEMA_VERSION
    ):
        raise ValueError(
            "Unsupported value envelope schema version: "
            f"{manifest['value_schema_version']!r}"
        )
    value_type = manifest["value_type"]
    if (
        not isinstance(value_type, str)
        or value_type not in supported_value_types()
    ):
        raise ValueError(f"Unsupported value file type: {value_type!r}")
    nbytes = manifest["nbytes"]
    if type(nbytes) is not int or nbytes < 0:
        raise ValueError("Value file nbytes must be a non-negative integer")
    tensor_metadata = manifest["tensor_metadata"]
    value_metadata = manifest["value_metadata"]
    if not isinstance(tensor_metadata, dict) or not isinstance(
        value_metadata, dict
    ):
        raise ValueError("Value file metadata fields must be JSON objects")
    parameter_digest = manifest.get("parameter_digest")
    if parameter_digest is not None and not isinstance(parameter_digest, str):
        raise ValueError("Value file parameter_digest must be a string")
    _validate_tensor_metadata(tensor_metadata)
    validate_value_description(
        schema_version=manifest["value_schema_version"],
        value_type=value_type,
        metadata=value_metadata,
        tensor_names=set(tensor_metadata),
        tensor_metadata=tensor_metadata,
    )
    return ValueFileMetadata(
        file_schema_version=FILE_SCHEMA_VERSION,
        value_schema_version=VALUE_SCHEMA_VERSION,
        value_type=value_type,
        nbytes=nbytes,
        tensor_metadata=tensor_metadata,
        value_metadata=value_metadata,
        parameter_digest=parameter_digest,
    )


def _pack_tensors(
    tensors: dict[str, torch.Tensor],
) -> tuple[
    dict[str, torch.Tensor],
    dict[str, torch.Tensor],
    dict[str, dict[str, Any]],
]:
    logical = {}
    physical = {}
    metadata = {}
    for name, tensor in tensors.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Value tensor names must be non-empty strings")
        if tensor.layout != torch.strided:
            raise TypeError(
                f"Value tensor {name!r} must use dense strided storage"
            )
        snapshot = tensor.detach().to("cpu").contiguous()
        logical[name] = snapshot
        item = {
            "shape": list(snapshot.shape),
            "dtype": str(snapshot.dtype),
        }
        if snapshot.is_complex():
            real_name = f"{name}.real"
            imag_name = f"{name}.imag"
            physical[real_name] = snapshot.real.contiguous()
            physical[imag_name] = snapshot.imag.contiguous()
            item.update(
                {
                    "encoding": "complex_split",
                    "payloads": [real_name, imag_name],
                }
            )
        else:
            physical[name] = snapshot
            item.update({"encoding": "direct", "payloads": [name]})
        metadata[name] = item
    if not physical:
        raise ValueError(
            "A value file must contain at least one tensor payload"
        )
    return logical, physical, metadata


def _unpack_tensors(
    physical: dict[str, torch.Tensor],
    metadata: dict[str, dict[str, Any]],
    *,
    source_name: str,
) -> dict[str, torch.Tensor]:
    logical = {}
    expected_payloads = {
        payload for item in metadata.values() for payload in item["payloads"]
    }
    unexpected_payloads = set(physical).symmetric_difference(expected_payloads)
    if unexpected_payloads:
        raise ValueError(
            f"Value file {source_name!r} payload set does not match its "
            f"manifest: {sorted(unexpected_payloads)}"
        )
    for name, item in metadata.items():
        encoding = item["encoding"]
        payloads = item["payloads"]
        try:
            if encoding == "direct":
                tensor = physical[payloads[0]]
            elif encoding == "complex_split":
                real = physical[payloads[0]]
                imag = physical[payloads[1]]
                tensor = torch.complex(real, imag)
            else:  # validated before payload materialization
                raise ValueError(
                    f"Unsupported tensor encoding {encoding!r} in "
                    f"value file {source_name!r}"
                )
        except KeyError as error:
            raise ValueError(
                f"Value file {source_name!r} is missing tensor payload "
                f"{error.args[0]!r}"
            ) from error
        expected_shape = tuple(int(i) for i in item["shape"])
        expected_dtype = str(item["dtype"])
        if (
            tuple(tensor.shape) != expected_shape
            or str(tensor.dtype) != expected_dtype
        ):
            raise ValueError(
                f"Value file {source_name!r} tensor {name!r} metadata "
                "mismatch: expected "
                f"shape={expected_shape}, dtype={expected_dtype}; got "
                f"shape={tuple(tensor.shape)}, dtype={tensor.dtype}"
            )
        logical[name] = tensor
    return logical


def _validate_payload_names(
    payload_names: set[str],
    metadata: ValueFileMetadata,
) -> None:
    expected = {
        payload
        for item in metadata.tensor_metadata.values()
        for payload in item["payloads"]
    }
    if payload_names != expected:
        raise ValueError(
            "Value file payload set does not match its manifest: "
            f"expected={sorted(expected)}, actual={sorted(payload_names)}"
        )


_SAFETENSORS_DTYPE_BY_TORCH = {
    "torch.bool": "BOOL",
    "torch.uint8": "U8",
    "torch.uint16": "U16",
    "torch.uint32": "U32",
    "torch.uint64": "U64",
    "torch.int8": "I8",
    "torch.int16": "I16",
    "torch.int32": "I32",
    "torch.int64": "I64",
    "torch.float16": "F16",
    "torch.bfloat16": "BF16",
    "torch.float32": "F32",
    "torch.float64": "F64",
    "torch.complex64": "F32",
    "torch.complex128": "F64",
}


def _validate_payload_headers(
    header: dict[str, Any],
    metadata: ValueFileMetadata,
) -> None:
    """Compare manifest claims with the container's tensor header without loading data."""

    for logical_name, item in metadata.tensor_metadata.items():
        expected_shape = tuple(item["shape"])
        logical_dtype = item["dtype"]
        try:
            expected_dtype = _SAFETENSORS_DTYPE_BY_TORCH[logical_dtype]
        except KeyError as error:
            raise ValueError(
                f"Unsupported logical tensor dtype {logical_dtype!r} for "
                f"{logical_name!r}"
            ) from error
        for payload_name in item["payloads"]:
            actual_shape = tuple(header[payload_name]["shape"])
            actual_dtype = header[payload_name]["dtype"]
            if actual_shape != expected_shape or actual_dtype != expected_dtype:
                raise ValueError(
                    "Value file payload header does not match logical tensor "
                    f"metadata for {logical_name!r}/{payload_name!r}: "
                    f"expected shape={expected_shape}, dtype={expected_dtype}; "
                    f"actual shape={actual_shape}, dtype={actual_dtype}"
                )


def _validate_tensor_metadata(metadata: dict[str, Any]) -> None:
    if not metadata:
        raise ValueError("Value file tensor_metadata cannot be empty")
    all_payload_names = []
    for name, item in metadata.items():
        if not isinstance(name, str) or not name:
            raise ValueError(
                "Value tensor metadata names must be non-empty strings"
            )
        if not isinstance(item, dict):
            raise ValueError(
                f"Value tensor metadata for {name!r} must be an object"
            )
        required = {"shape", "dtype", "encoding", "payloads"}
        missing = required.difference(item)
        if missing:
            raise ValueError(
                f"Value tensor metadata for {name!r} is missing fields: "
                f"{sorted(missing)}"
            )
        unexpected = set(item).difference(required)
        if unexpected:
            raise ValueError(
                f"Value tensor metadata for {name!r} has unexpected fields: "
                f"{sorted(unexpected)}"
            )
        shape = item["shape"]
        if not isinstance(shape, list) or any(
            type(dimension) is not int or dimension < 0 for dimension in shape
        ):
            raise ValueError(
                f"Value tensor metadata shape for {name!r} must be a "
                "non-negative integer list"
            )
        dtype = item["dtype"]
        if not isinstance(dtype, str):
            raise ValueError(
                f"Value tensor metadata dtype for {name!r} must be a string"
            )
        if dtype not in _SAFETENSORS_DTYPE_BY_TORCH:
            raise ValueError(
                f"Unsupported logical tensor dtype {dtype!r} for {name!r}"
            )
        encoding = item["encoding"]
        if encoding not in ("direct", "complex_split"):
            raise ValueError(
                f"Unsupported tensor encoding {encoding!r} for {name!r}"
            )
        is_complex = dtype in ("torch.complex64", "torch.complex128")
        if is_complex != (encoding == "complex_split"):
            raise ValueError(
                f"Value tensor metadata for {name!r} must use "
                f"{'complex_split' if is_complex else 'direct'} encoding "
                f"for dtype {dtype}"
            )
        expected_payload_count = 2 if encoding == "complex_split" else 1
        payloads = item["payloads"]
        if (
            not isinstance(payloads, list)
            or len(payloads) != expected_payload_count
            or any(
                not isinstance(payload, str) or not payload
                for payload in payloads
            )
            or len(set(payloads)) != len(payloads)
        ):
            raise ValueError(
                f"Value tensor payload list for {name!r} is invalid"
            )
        all_payload_names.extend(payloads)
    if len(set(all_payload_names)) != len(all_payload_names):
        raise ValueError("Value tensor payload names must be globally unique")
