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

"""Simulated scores for the quickstart: two made-up "runs" over a frozen set, in score.py's output format.

No model is involved. Run A is right on about 70% of rows and run B on about
80%, with a different rate per format, so ``difficulty.py`` and ``gap.py`` have
something to show. Use real ``score.py`` output for real decisions.
"""

from __future__ import annotations

import random
from typing import Any

import chz
from recipes.sft_quickstart.decision_model.data_recipe.rows import read_jsonl
from recipes.sft_quickstart.decision_model.data_recipe.rows import write_jsonl
from recipes.sft_quickstart.decision_model.task import decision_row


def simulate(rows: list[dict[str, Any]], accuracy: dict[str, float], seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    out = []
    for index, row in enumerate(rows):
        rendered = decision_row(row, index)
        gold = rendered["gold"]
        right = rng.random() < accuracy.get(row["format"], 0.75)
        pred = gold if right else rng.choice([k for k in rendered["keys"] if k != gold])
        logprobs = {k: (-0.1 if k == pred else -3.0) for k in rendered["keys"]}
        out.append({"id": row["id"], "group": row.get("family_id"), "gold": gold, "keys": rendered["keys"],
                    "logprobs": logprobs, "pred": pred})
    return out


@chz.chz
class Config:
    rows: str
    out_a: str
    out_b: str


def main(config: Config) -> None:
    rows = read_jsonl(config.rows)
    formats = sorted({r["format"] for r in rows})
    # Run A is weak on the first format; run B is better everywhere.
    acc_a = {f: (0.55 if i == 0 else 0.9) for i, f in enumerate(formats)}
    acc_b = {f: min(0.97, a + 0.1) for f, a in acc_a.items()}
    write_jsonl(config.out_a, simulate(rows, acc_a, seed=1))
    write_jsonl(config.out_b, simulate(rows, acc_b, seed=2))


if __name__ == "__main__":
    chz.nested_entrypoint(main)
