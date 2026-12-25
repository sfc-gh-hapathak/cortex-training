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

"""Distractors (wrong options) for program-labelled items.

The most useful distractors are a real model's own wrong answers: a wrong
output the model actually produced is a mistake it is likely to make again.
Mechanical perturbations (an off-by-one number, a swapped name) are cheap and
safe to label, but usually too easy. :func:`pick_distractors` takes the
model's wrong outputs first and fills the rest from a fallback builder.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Sequence


def near_miss_numbers(gold: int, k: int, rng: random.Random, *, spread: int = 3) -> list[int]:
    """``k`` distinct integers near ``gold`` (off by 1 to ``spread``, or a factor-of-ten slip), never ``gold``."""
    candidates = {gold + d for d in range(-spread, spread + 1) if d} | {gold * 10, gold // 10 if gold >= 10 else gold + 10}
    candidates.discard(gold)
    pool = sorted(candidates)
    rng.shuffle(pool)
    if len(pool) < k:
        raise ValueError(f"only {len(pool)} near misses for {gold}; lower k or raise spread")
    return pool[:k]


def swap_one(gold: Sequence[str], vocabulary: Sequence[str], k: int, rng: random.Random) -> list[tuple[str, ...]]:
    """``k`` distinct sequences that differ from ``gold`` in exactly one position, drawn from ``vocabulary``."""
    out: set[tuple[str, ...]] = set()
    attempts = 0
    while len(out) < k and attempts < 100 * k:
        attempts += 1
        i = rng.randrange(len(gold))
        choice = rng.choice([v for v in vocabulary if v != gold[i]])
        out.add(tuple(gold[:i]) + (choice,) + tuple(gold[i + 1 :]))
    if len(out) < k:
        raise ValueError(f"could not build {k} one-edit distractors")
    return sorted(out)


def own_wrong_outputs(outputs: Iterable[str], is_correct: Callable[[str], bool]) -> list[str]:
    """The distinct outputs a model produced that a program says are wrong, most frequent first.

    ``outputs`` are a model's answers to the item (for example several samples,
    or the answers of a few models); ``is_correct`` is the program check (run
    the code, compare the number, execute the query).
    """
    counts: dict[str, int] = {}
    for output in outputs:
        text = str(output).strip()
        if text and not is_correct(text):
            counts[text] = counts.get(text, 0) + 1
    return [text for text, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))]


def pick_distractors(gold: str, model_wrong: Sequence[str], fallback: Sequence[str], k: int) -> tuple[list[str], list[str]]:
    """``(distractors, sources)``: up to ``k`` of the model's own wrong outputs, then fallback ones, never ``gold``.

    ``sources[i]`` is ``"model_wrong"`` or ``"fallback"``; record it in the row
    so distractor quality can be audited by source.
    """
    chosen, sources = [], []
    for pool, name in ((model_wrong, "model_wrong"), (fallback, "fallback")):
        for text in pool:
            if len(chosen) == k:
                break
            if text != gold and text not in chosen:
                chosen.append(text)
                sources.append(name)
    if len(chosen) < k:
        raise ValueError(f"only {len(chosen)} distinct distractors for {k} wanted")
    return chosen, sources
