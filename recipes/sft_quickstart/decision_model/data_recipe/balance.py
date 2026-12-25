# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Label balance with exact counts, and the label-prior assertion to run after every cap, filter, or dedupe.

Match the label prior of where the model will run (your evaluation or your
traffic), not the source's. Balance labels within any feature that could
predict the label by accident (source, length band, generator family, domain).
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable
from collections.abc import Sequence
from typing import Any

Row = dict[str, Any]


class PriorError(AssertionError):
    pass


def answer_label(row: Row) -> str:
    return str(row["answer"])


def label_shares(rows: Sequence[Row], label: Callable[[Row], str] = answer_label) -> dict[str, float]:
    counts = Counter(label(row) for row in rows)
    return {key: counts[key] / len(rows) for key in sorted(counts)} if rows else {}


def assert_label_prior(
    rows: Sequence[Row], prior: dict[str, float], *, label: Callable[[Row], str] = answer_label, tol: float = 0.01, where: str = ""
) -> dict[str, float]:
    """Raise :class:`PriorError` unless every label's share is within ``tol`` of ``prior``; returns the shares."""
    shares = label_shares(rows, label)
    unknown = sorted(set(shares) - set(prior))
    off = {k: (shares.get(k, 0.0), p) for k, p in prior.items() if abs(shares.get(k, 0.0) - p) > tol}
    if unknown or off or not rows:
        raise PriorError(f"{where or 'rows'}: label shares {shares} do not match the prior {prior} (labels not in the prior: {unknown})")
    return shares


def balance_to_prior(
    rows: Sequence[Row], prior: dict[str, float], *, label: Callable[[Row], str] = answer_label, cap: int | None = None,
    seed: int = 0, where: str = "",
) -> list[Row]:
    """The largest subset (at most ``cap`` rows) whose label shares match ``prior``, shuffled, then asserted.

    Each label is sampled at random, never from the front of the file, so a
    source sorted by label can't skew the result.
    """
    if abs(sum(prior.values()) - 1.0) > 1e-6 or any(p <= 0 for p in prior.values()):
        raise ValueError(f"prior must be positive shares summing to 1, got {prior}")
    rng = random.Random(seed)
    by_label: dict[str, list[Row]] = {key: [] for key in prior}
    for row in rows:
        if label(row) in by_label:
            by_label[label(row)].append(row)
    total = min(int(len(xs) / prior[key]) for key, xs in by_label.items())
    if cap is not None:
        total = min(total, cap)
    out: list[Row] = []
    for key, xs in by_label.items():
        rng.shuffle(xs)
        out += xs[: round(total * prior[key])]
    rng.shuffle(out)
    tol = max(0.01, 1.0 / max(len(out), 1))
    assert_label_prior(out, prior, label=label, tol=tol, where=where or "balance_to_prior")
    return out


def balance_within(
    rows: Sequence[Row], feature: Callable[[Row], Any], prior: dict[str, float], *, label: Callable[[Row], str] = answer_label,
    seed: int = 0,
) -> list[Row]:
    """Apply :func:`balance_to_prior` inside every value of ``feature``, so the feature can't predict the label."""
    groups: dict[Any, list[Row]] = {}
    for row in rows:
        groups.setdefault(feature(row), []).append(row)
    out: list[Row] = []
    for value in sorted(groups, key=str):
        try:
            out += balance_to_prior(groups[value], prior, label=label, seed=seed, where=f"feature={value!r}")
        except PriorError:
            continue  # a group that lacks one of the labels can't be balanced, so it's left out
    random.Random(seed).shuffle(out)
    return out
