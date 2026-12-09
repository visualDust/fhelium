"""Dependency scheduling with shared transfer rates and copy-engine queues."""

from __future__ import annotations

from typing import Any
import numpy as np
from ._collective_routes import RateKey

Flow = tuple[tuple[RateKey, ...], float, float, float, float | None]


def schedule(
    preds: list[list[int]],
    seconds: Any,
    flows: dict[int, Flow],
    rates: Any,
    groups: list[list[int]] = (),  # type: ignore[assignment]
    same: dict[int, list[int]] | None = None,
    rate_groups: list[list[int]] = (),  # type: ignore[assignment]
    ce_flows: set[int] | None = None,
) -> tuple[
    np.ndarray, np.ndarray, list[int], dict[int, tuple[float, float, int, str]]
]:
    """Start, end and waited-for predecessor of every launch scheduled by its dependencies ``preds`` (earlier indices) with link sharing.

    A launch starts when its dependencies have ended and lasts ``seconds``. A transfer in ``flows`` (``(rate keys, fixed seconds, bytes, efficiency, rate limit)``) first lasts its fixed seconds, then moves its bytes at the rate that :meth:`~fhelium.compile.cost._transfers.TransferRates.rates` gives to the transfers moving bytes at that time, multiplied by its implementation efficiency and capped by its rate limit when present, reallocated whenever one starts or finishes moving. The launches of one of ``groups`` start together when all of them are ready. ``same`` maps a launch of a group to the launches whose completion completes it; it ends with the last of them and moves no bytes of its own. The moving transfers in a ``rate_groups`` group advance at the slowest member's effective rate, as the edges of a ring collective do. ``ce_flows`` selects transfers implemented by DMA; other transfers bypass copy-engine stages and obey link and P2P-write limits. Copy-engine serial queues follow payload activation order, and a waiting transfer advances when its allocator rate becomes positive. The waited-for predecessor is the dependency that ended last.
    """
    import heapq

    ce_flows = set(flows) if ce_flows is None else ce_flows
    same = same or {}
    mirrors: dict[int, list[int]] = {}
    remaining = {mirror: len(primaries) for mirror, primaries in same.items()}
    for mirror, primaries in same.items():
        for primary in primaries:
            mirrors.setdefault(primary, []).append(mirror)
    n = len(preds)
    successors: list[list[int]] = [[] for _ in range(n)]
    pending = [len(p) for p in preds]
    for i, before in enumerate(preds):
        for p in before:
            successors[p].append(i)
    group_of: dict[int, int] = {}
    arrived = [0] * len(groups)
    for g, members in enumerate(groups):
        for i in members:
            group_of[i] = g
    starts = np.zeros(n)
    ends = np.zeros(n)
    waited = [-1] * n
    ready = np.zeros(n)
    heap: list[tuple[float, int, int]] = []  # (time, 0 end / 1 payload, i)
    active: dict[int, float] = {}  # transfer -> bytes left
    allocated: dict[int, float] = {}
    now = 0.0
    admitted: set[int] = set()
    queued: set[int] = set()
    waits: dict[int, tuple[float, float, int, str]] = {}

    def start(i: int, t: float) -> None:
        starts[i] = t
        if i in same:
            return
        if i in flows:
            heapq.heappush(heap, (t + flows[i][1], 1, i))
        else:
            heapq.heappush(heap, (t + float(seconds[i]), 0, i))

    def release(i: int, t: float) -> None:
        if i in group_of:
            g = group_of[i]
            arrived[g] += 1
            if arrived[g] < len(groups[g]):
                return
            members = groups[g]
            at = max(ready[m] for m in members)
            source = max(members, key=lambda m: ready[m])
            for m in members:
                waited[m] = waited[source]
                start(m, at)
            return
        start(i, t)

    for i in range(n):
        if not pending[i]:
            release(i, 0.0)

    def finish(i: int, t: float) -> None:
        ends[i] = t
        for m in mirrors.get(i, ()):
            remaining[m] -= 1
            if not remaining[m]:
                finish(m, t)
        for s in successors[i]:
            if t >= ready[s] or waited[s] < 0:
                ready[s], waited[s] = t, i
            pending[s] -= 1
            if not pending[s]:
                release(s, ready[s])

    def reallocate(released: int = -1) -> None:
        allocated.clear()
        if active:
            shares = rates.rates(
                {
                    (i, j): key
                    for i in active
                    for j, key in enumerate(flows[i][0])
                },
                ce_flows={
                    (i, j)
                    for i in active
                    if i in ce_flows
                    for j in range(len(flows[i][0]))
                },
            )
            for i in active:
                allocated[i] = (
                    min(shares[i, j] for j in range(len(flows[i][0])))
                    * flows[i][3]
                )
                limit = flows[i][4]
                if limit is not None:
                    allocated[i] = min(allocated[i], limit)
            for members in rate_groups:
                moving = [i for i in members if i in active]
                if moving:
                    rate = min(allocated[i] for i in moving)
                    for i in moving:
                        allocated[i] = rate
            for i in active:
                if i in admitted:
                    continue
                if allocated[i] == 0:
                    queued.add(i)
                else:
                    admitted.add(i)
                    if i in queued:
                        stages = {
                            stage
                            for key in flows[released][0]
                            for stage in rates.route_stages[key]
                        }
                        resource = next(
                            stage
                            for key in flows[i][0]
                            for stage in rates.route_stages[key]
                            if stage in stages
                        )
                        waits[i] = (float(starts[i]), now, waited[i], resource)
                        starts[i], waited[i] = now, released

    while heap or active:
        done = min(
            (
                (now + left / allocated[i], i)
                for i, left in active.items()
                if allocated[i] > 0
            ),
            default=(np.inf, -1),
        )
        if heap and heap[0][0] <= done[0]:
            t, phase, i = heapq.heappop(heap)
        else:
            t, phase, i = done[0], 2, done[1]
        for k in active:
            active[k] -= allocated[k] * (t - now)
        now = t
        if phase == 0:
            finish(i, t)
        elif phase == 1:
            if flows[i][2] > 0:
                active[i] = float(flows[i][2])
                reallocate()
            else:
                finish(i, t)
        else:
            del active[i]
            reallocate(i)
            finish(i, t)
    return starts, ends, waited, waits
