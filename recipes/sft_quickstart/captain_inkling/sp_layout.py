"""Where the training job puts a step's rows into sequence-parallel calls, and which calls it refuses for media.

The same planning the training job does for one training step, so the task can predict, before any job, the steps
the job would refuse because an image straddles two ranks' windows:

- the step's rows are split over ``dp_size`` data-parallel shards, longest first, balancing ``length ** 2``;
- each shard's rows are grouped first-fit-decreasing on their real length (padding never counts) under
  ``max_tokens_per_mb``, and groups are split until every shard has as many as the one with the most;
- each group is one packed call; a call with images is searched for a window width and a row order that keep every
  image's pads inside one window, and refused when none does.
"""

from __future__ import annotations

from collections.abc import Sequence

# The job's layout search budget per call, in rows placed, shared by every window width it tries.
ROW_ORDER_SEARCH_STEPS = 50_000

Spans = tuple[tuple[int, int], ...]


def assign_row_lpt(costs: Sequence[int], num_shards: int) -> list[list[int]]:
    """Rows per data-parallel shard: longest-processing-time first, the first ``n % num_shards`` shards one row
    longer, ties to the lower shard, rows ascending in each shard."""
    n = len(costs)
    order = sorted(range(n), key=lambda index: -costs[index])
    caps = [n // num_shards + (1 if shard < n % num_shards else 0) for shard in range(num_shards)]
    assignment: list[list[int]] = [[] for _ in range(num_shards)]
    loads = [0] * num_shards
    for index in order:
        shard = min(
            (shard for shard in range(num_shards) if len(assignment[shard]) < caps[shard]),
            key=lambda shard: (loads[shard], shard),
        )
        assignment[shard].append(index)
        loads[shard] += costs[index]
    return [sorted(rows) for rows in assignment]


def token_budget_groups(lengths: Sequence[int], max_tokens_per_mb: int) -> list[list[int]]:
    """First-fit-decreasing groups of rows within ``max_tokens_per_mb`` tokens; groups and rows ascending."""
    groups: list[list[int]] = []
    loads: list[int] = []
    for row in sorted(range(len(lengths)), key=lambda index: lengths[index], reverse=True):
        for group, load in enumerate(loads):
            if load + lengths[row] <= max_tokens_per_mb:
                groups[group].append(row)
                loads[group] += lengths[row]
                break
        else:
            groups.append([row])
            loads.append(lengths[row])
    return sorted(sorted(group) for group in groups)


def split_groups_to_count(groups: Sequence[Sequence[int]], lengths: Sequence[int], count: int) -> list[list[int]]:
    """Split the groups until there are ``count``: the group with the most tokens gives up its longest row."""
    result = [list(group) for group in groups]
    while len(result) < count:
        splittable = [index for index, group in enumerate(result) if len(group) > 1]
        if not splittable:
            break
        source = max(splittable, key=lambda index: sum(lengths[row] for row in result[index]))
        longest = max(result[source], key=lambda row: lengths[row])
        result[source].remove(longest)
        result.append([longest])
    return sorted(sorted(group) for group in result)


class _SearchSteps:
    def __init__(self, limit: int):
        self.left = limit

    def take(self) -> bool:
        self.left -= 1
        return self.left >= 0


def straddle_free_layout(
    lengths: Sequence[int], spans: Sequence[Spans], sp_size: int, max_tokens_per_mb: int
) -> tuple[list[int], int] | None:
    """The narrowest window, and an order of the rows at it, that packs no span across a window; else None.

    Windows run from ``ceil(sum(lengths) / sp_size)`` (or the longest span, if longer) up to
    ``max(that least, max_tokens_per_mb // sp_size)``.
    """
    least = -(-sum(lengths) // sp_size)
    longest = max((end - start for row in spans for start, end in row), default=0)
    widest = max(least, max_tokens_per_mb // sp_size)
    steps = _SearchSteps(ROW_ORDER_SEARCH_STEPS)
    for window in range(max(least, longest), widest + 1):
        order = straddle_free_order(lengths, spans, window, steps)
        if order is not None:
            return order, window
        if steps.left <= 0:
            break
    return None


def straddle_free_order(
    lengths: Sequence[int], spans: Sequence[Spans], window: int, steps: _SearchSteps | None = None
) -> list[int] | None:
    """Positions ``0..len(lengths)-1`` in an order that packs no span across a multiple of ``window``; else None.

    Depth-first in the given order (so the given order comes back when it fits); rows alike in length and spans are
    tried once per position, and a set of remaining rows that failed once is not tried again.
    """
    if any(end - start > window for row in spans for start, end in row):
        return None
    if steps is None:
        steps = _SearchSteps(ROW_ORDER_SEARCH_STEPS)

    def fits(offset: int, position: int) -> bool:
        return all((offset + start) // window == (offset + end - 1) // window for start, end in spans[position])

    def key(position: int) -> tuple[int, Spans]:
        return lengths[position], spans[position]

    failed: set = set()

    def place(offset: int, remaining: tuple[int, ...]) -> list[int] | None:
        if not remaining:
            return []
        state = tuple(sorted(key(position) for position in remaining))
        if state in failed:
            return None
        tried = set()
        for index, position in enumerate(remaining):
            if not steps.take():
                return None
            if key(position) in tried or not fits(offset, position):
                continue
            tried.add(key(position))
            rest = place(offset + lengths[position], remaining[:index] + remaining[index + 1 :])
            if rest is not None:
                return [position, *rest]
        failed.add(state)
        return None

    return place(0, tuple(range(len(lengths))))


def step_calls(lengths: Sequence[int], dp_size: int, max_tokens_per_mb: int) -> list[list[int]]:
    """The step's packed calls, each a list of the step's row positions in the order the job packs them first."""
    if dp_size > 1 and len(lengths) >= dp_size:
        shards = assign_row_lpt([length * length for length in lengths], dp_size)
    else:
        shards = [list(range(len(lengths)))]
    shard_groups = []
    for rows in shards:
        shard_lengths = [lengths[row] for row in rows]
        shard_groups.append(token_budget_groups(shard_lengths, max_tokens_per_mb) if rows else [])
    count = max((len(groups) for groups in shard_groups), default=1)
    calls = []
    for rows, groups in zip(shards, shard_groups):
        shard_lengths = [lengths[row] for row in rows]
        for group in split_groups_to_count(groups, shard_lengths, count):
            calls.append([rows[position] for position in group])
    return calls


def refused_calls(
    lengths: Sequence[int], spans: Sequence[Spans], *, sp_size: int, dp_size: int, max_tokens_per_mb: int
) -> list[list[int]]:
    """The step's calls (row positions) that hold images and have no window width and row order that fits them.

    ``lengths`` are the rows' real token counts and ``spans`` each row's image pads ``[start, end)`` from its first
    token.
    """
    if sp_size <= 1:
        return []
    refused = []
    for call in step_calls(lengths, dp_size, max_tokens_per_mb):
        call_spans = [tuple(sorted(spans[row])) for row in call]
        if not any(call_spans):
            continue
        if straddle_free_layout([lengths[row] for row in call], call_spans, sp_size, max_tokens_per_mb) is None:
            refused.append(call)
    return refused
