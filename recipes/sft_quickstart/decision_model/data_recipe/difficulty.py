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

"""Difficulty filter: keep what the student gets wrong, plus as many rows it gets right.

Score the candidate rows with the model you are training (``score.py``), then:

- Per format, the share the model gets wrong must reach ``min_wrong`` (15% by
  default). A format below it is dropped and reported: it is too easy to teach
  much, so generate harder items for it instead.
- In a format that passes, every wrong row is kept, plus as many right rows
  of the same label, and then every label is cut to the smallest label's
  count. A model's errors often lean to one label, and this keeps that lean
  from becoming the label prior. When some label has no wrong rows (common
  when the labels are option texts), the format instead keeps all wrong rows
  plus as many right rows, chosen to keep the format's label shares.

Rows selected because the model disagrees with their label also collect label
noise: spot-check a sample before you train on them.

::

    python -m recipes.sft_quickstart.decision_model.data_recipe.difficulty \
      rows=candidates.jsonl preds=candidates.preds.jsonl out=hard.jsonl
"""

from __future__ import annotations

import json
import logging
import random
from collections import Counter
from collections.abc import Sequence
from typing import Any

import chz
from recipes.sft_quickstart.decision_model.data_recipe.rows import read_jsonl
from recipes.sft_quickstart.decision_model.data_recipe.rows import write_jsonl

logger = logging.getLogger(__name__)

Row = dict[str, Any]


def filter_by_difficulty(rows: Sequence[Row], preds: Sequence[Row], *, min_wrong: float = 0.15, seed: int = 0) -> tuple[list[Row], dict[str, Any]]:
    """``(kept rows, per-format report)``. Rows without a prediction are left out and counted."""
    correct = {str(p["id"]): p["pred"] == p["gold"] for p in preds}
    by_format: dict[str, list[Row]] = {}
    unscored = 0
    for row in rows:
        if str(row["id"]) not in correct:
            unscored += 1
            continue
        by_format.setdefault(str(row.get("format") or "all"), []).append(row)
    rng = random.Random(seed)
    kept: list[Row] = []
    report: dict[str, Any] = {"unscored": unscored, "formats": {}}
    for fmt, xs in sorted(by_format.items()):
        wrong = [r for r in xs if not correct[str(r["id"])]]
        right = [r for r in xs if correct[str(r["id"])]]
        rate = len(wrong) / len(xs)
        entry: dict[str, Any] = {"rows": len(xs), "wrong_rate": rate, "passed": rate >= min_wrong}
        if rate >= min_wrong:
            picked, mode = equal_by_label(wrong, right, rng)
            if picked is None:
                chosen = choose_right(xs, wrong, right, rng)
                picked, mode = wrong + chosen, "label_shares"
            kept += picked
            entry.update(kept=len(picked), kept_wrong=sum(not correct[str(r["id"])] for r in picked),
                         label_mode=mode, labels=dict(Counter(str(r["answer"]) for r in picked)))
        report["formats"][fmt] = entry
    rng.shuffle(kept)
    report["kept"] = len(kept)
    report["dropped_formats"] = sorted(f for f, e in report["formats"].items() if not e["passed"])
    return kept, report


def equal_by_label(wrong: Sequence[Row], right: Sequence[Row], rng: random.Random) -> tuple[list[Row] | None, str]:
    """Per label, its wrong rows plus as many right ones, then every label cut to the smallest label's count.

    Returns ``(None, ...)`` when some label that occurs has no wrong rows, since
    the cut would then remove everything.
    """
    labels = sorted({str(r["answer"]) for r in [*wrong, *right]})
    per_label: dict[str, list[Row]] = {}
    for label in labels:
        w = [r for r in wrong if str(r["answer"]) == label]
        if not w:
            return None, "label_shares"
        r = [x for x in right if str(x["answer"]) == label]
        rng.shuffle(r)
        per_label[label] = w + r[: len(w)]
    m = min(len(xs) for xs in per_label.values())
    # Keep wrong rows first when cutting a label down.
    return [r for xs in per_label.values() for r in xs[:m]], "equal_by_label"


def choose_right(all_rows: Sequence[Row], wrong: Sequence[Row], right: Sequence[Row], rng: random.Random) -> list[Row]:
    """``len(wrong)`` right rows, chosen so wrong + right keep the label shares of ``all_rows`` where possible."""
    n = min(len(wrong), len(right))
    total = len(wrong) + n
    shares = Counter(str(r["answer"]) for r in all_rows)
    have = Counter(str(r["answer"]) for r in wrong)
    pools: dict[str, list[Row]] = {}
    for row in right:
        pools.setdefault(str(row["answer"]), []).append(row)
    for pool in pools.values():
        rng.shuffle(pool)
    chosen: list[Row] = []
    for label, count in shares.most_common():
        want = max(0, round(total * count / len(all_rows)) - have[label])
        take = pools.get(label, [])[: min(want, n - len(chosen))]
        chosen += take
        pools[label] = pools.get(label, [])[len(take) :]
    rest = [r for pool in pools.values() for r in pool]
    rng.shuffle(rest)
    return chosen + rest[: n - len(chosen)]


@chz.chz
class Config:
    # Candidate decision rows, with format and answer.
    rows: str
    # score.py's per-row output for the same rows (score.py rows= takes them after prepare.py val_fraction=1).
    preds: str
    out: str
    min_wrong: float = 0.15
    seed: int = 0


def main(config: Config) -> dict[str, Any]:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    kept, report = filter_by_difficulty(read_jsonl(config.rows), read_jsonl(config.preds), min_wrong=config.min_wrong, seed=config.seed)
    write_jsonl(config.out, kept)
    logger.info("%s", json.dumps(report))
    return report


if __name__ == "__main__":
    chz.nested_entrypoint(main)
