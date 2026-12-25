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

"""Example program-labelled generators: multi-step arithmetic, truth-teller chains, and object tracking.

Each computes its own label, so every row is correct by construction. They are
deliberately small. Copy one to write a generator for your own skill, and make
the items hard enough that your model gets at least 15% of them wrong (see
``difficulty.py``): a generator the model already solves teaches little.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from recipes.sft_quickstart.decision_model.data_recipe.synth.distractors import near_miss_numbers

NAMES = ("Avery", "Blake", "Casey", "Devon", "Emery", "Finley", "Harper", "Jordan", "Kai", "Logan", "Morgan", "Quinn")
ITEMS = ("red ball", "blue ball", "green ball", "yellow ball", "white ball", "black ball", "orange ball")
OPERATIONS = ("add", "subtract", "multiply")


@dataclass(frozen=True)
class ArithmeticChain:
    """Apply ``steps`` operations to a start number; pick the result among near-miss numbers."""

    steps: int = 4
    n_options: int = 4
    name: str = "arithmetic_chain"
    rule_version: str = "arithmetic_chain/1"

    @staticmethod
    def evaluate(start: int, ops: list[tuple[str, int]]) -> int:
        value = start
        for op, x in ops:
            value = value + x if op == "add" else value - x if op == "subtract" else value * x
        return value

    def generate(self, rng: random.Random, index: int) -> dict[str, Any]:
        start = rng.randint(2, 20)
        ops = [(op, rng.randint(2, 9) if op != "multiply" else rng.randint(2, 4)) for op in rng.choices(OPERATIONS, k=self.steps)]
        gold = self.evaluate(start, ops)
        words = {"add": "Add {x}.", "subtract": "Subtract {x}.", "multiply": "Multiply by {x}."}
        state = f"Start with {start}. " + " ".join(words[op].format(x=x) for op, x in ops)
        options = [str(gold)] + [str(n) for n in near_miss_numbers(gold, self.n_options - 1, rng)]
        rng.shuffle(options)
        return {"state": state, "question": "What number do you end with?", "options": options, "answer": str(gold)}

    def selftest(self) -> None:
        assert self.evaluate(3, [("add", 4), ("multiply", 2), ("subtract", 5)]) == 9
        assert self.evaluate(10, [("subtract", 12)]) == -2


@dataclass(frozen=True)
class TruthTellerChain:
    """Each person says whether the previous one tells the truth; does the last one tell the truth?"""

    people: int = 5
    name: str = "truth_teller_chain"
    rule_version: str = "truth_teller_chain/1"

    @staticmethod
    def evaluate(first_truthful: bool, says_truthful: list[bool]) -> bool:
        truthful = first_truthful
        for claim in says_truthful:
            # A person who says "the previous one tells the truth" is truthful exactly when that is so.
            truthful = claim == truthful
        return truthful

    def generate(self, rng: random.Random, index: int) -> dict[str, Any]:
        names = rng.sample(NAMES, self.people)
        first = rng.random() < 0.5
        claims = [rng.random() < 0.5 for _ in range(self.people - 1)]
        lines = [f"{names[0]} {'tells the truth' if first else 'lies'}."]
        lines += [f"{names[i + 1]} says {names[i]} {'tells the truth' if c else 'lies'}." for i, c in enumerate(claims)]
        answer = "yes" if self.evaluate(first, claims) else "no"
        return {"state": " ".join(lines), "question": f"Does {names[-1]} tell the truth?",
                "options": [{"key": "yes", "text": ""}, {"key": "no", "text": ""}], "answer": answer}

    def selftest(self) -> None:
        assert self.evaluate(True, [True, False]) is False
        assert self.evaluate(False, [False]) is True


@dataclass(frozen=True)
class ObjectTracking:
    """People start with one item each and swap in pairs; which item does one person end with?"""

    people: int = 4
    swaps: int = 4
    name: str = "object_tracking"
    rule_version: str = "object_tracking/1"

    @staticmethod
    def evaluate(holding: dict[str, str], swaps: list[tuple[str, str]]) -> dict[str, str]:
        holding = dict(holding)
        for a, b in swaps:
            holding[a], holding[b] = holding[b], holding[a]
        return holding

    def generate(self, rng: random.Random, index: int) -> dict[str, Any]:
        names = rng.sample(NAMES, self.people)
        items = rng.sample(ITEMS, self.people)
        start = dict(zip(names, items))
        swaps = [tuple(rng.sample(names, 2)) for _ in range(self.swaps)]
        end = self.evaluate(start, swaps)
        target = rng.choice(names)
        state = " ".join(f"{n} has the {i}." for n, i in start.items()) + " Then " + ", then ".join(
            f"{a} and {b} swap" for a, b in swaps) + "."
        options = list(items)
        rng.shuffle(options)
        return {"state": state, "question": f"Which item does {target} have at the end?", "options": options, "answer": end[target]}

    def selftest(self) -> None:
        end = self.evaluate({"A": "x", "B": "y", "C": "z"}, [("A", "B"), ("B", "C")])
        assert end == {"A": "y", "B": "z", "C": "x"}
