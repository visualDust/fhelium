"""Create compiled callables directly or as a decorator."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Literal, ParamSpec, TypeVar, overload

from ._callable import CompiledCallable
from ._specialization import CallSignature
from .mlir._pipeline import Pipeline

if TYPE_CHECKING:
    from fhelium.backend import OperationBackend
    from fhelium.eager import Engine
    from .target import Target

    from ._requirement import Requirement

_P = ParamSpec("_P")
_R = TypeVar("_R")


@overload
def compile(
    source: Callable[_P, _R],
    *,
    engine: Engine | None = None,
    backend: OperationBackend | None = None,
    pipeline: Pipeline | Callable[[CallSignature], Pipeline] | None = None,
    lowering: Pipeline | Callable[[CallSignature], Pipeline] | None = None,
    on_miss: Literal["eager", "compile", "error"] | None = None,
    material_names: Mapping[str, object] | None = None,
    cache: bool | str | os.PathLike[str] = True,
    graph: Literal["auto"] | bool = "auto",
    inline: bool = False,
    target: Target | str | None = None,
    requirement: Requirement | None = None,
) -> CompiledCallable[_P, _R]: ...


@overload
def compile(
    source: None = None,
    *,
    engine: Engine | None = None,
    backend: OperationBackend | None = None,
    pipeline: Pipeline | Callable[[CallSignature], Pipeline] | None = None,
    lowering: Pipeline | Callable[[CallSignature], Pipeline] | None = None,
    on_miss: Literal["eager", "compile", "error"] | None = None,
    material_names: Mapping[str, object] | None = None,
    cache: bool | str | os.PathLike[str] = True,
    graph: Literal["auto"] | bool = "auto",
    inline: bool = False,
    target: Target | str | None = None,
    requirement: Requirement | None = None,
) -> Callable[[Callable[_P, _R]], CompiledCallable[_P, _R]]: ...


def compile(
    source: Callable[_P, _R] | None = None,
    *,
    engine: Engine | None = None,
    backend: OperationBackend | None = None,
    pipeline: Pipeline | Callable[[CallSignature], Pipeline] | None = None,
    lowering: Pipeline | Callable[[CallSignature], Pipeline] | None = None,
    on_miss: Literal["eager", "compile", "error"] | None = None,
    material_names: Mapping[str, object] | None = None,
    cache: bool | str | os.PathLike[str] = True,
    graph: Literal["auto"] | bool = "auto",
    inline: bool = False,
    target: Target | str | None = None,
    requirement: Requirement | None = None,
) -> (
    CompiledCallable[_P, _R]
    | Callable[[Callable[_P, _R]], CompiledCallable[_P, _R]]
):
    """Return a :class:`CompiledCallable` of ``source``, or a decorator that creates one.

    ``compile(function, **options)`` wraps a function, bound method or callable object; ``@compile`` uses default options and ``@compile(**options)`` configures the decorator. The options are those of :class:`CompiledCallable`.
    """

    def wrap(function: Callable[_P, _R]) -> CompiledCallable[_P, _R]:
        return CompiledCallable(
            function,
            engine=engine,
            backend=backend,
            pipeline=pipeline,
            lowering=lowering,
            on_miss=on_miss,
            material_names=material_names,
            cache=cache,
            graph=graph,
            inline=inline,
            target=target,
            requirement=requirement,
        )

    return wrap if source is None else wrap(source)


__all__ = ["compile"]
