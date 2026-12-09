"""The linear planning policy supplied by the enclosing compilation."""

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Generator

_policy: ContextVar[Any] = ContextVar("linear_planning_policy", default=None)


@contextmanager
def planning(policy: Any) -> Generator[None, None, None]:
    """Use ``policy`` for automatic plans made in this context."""
    token = _policy.set(policy)
    try:
        yield
    finally:
        _policy.reset(token)


def choose(stages, default, engine=None, like=None):
    """Select a plan using the enclosing policy, or return ``default`` when no policy is active."""
    policy = _policy.get()
    return (
        default
        if policy is None
        else policy.select(stages, default, engine=engine, like=like)
    )
