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

"""Gap analysis (optional): where run B beats run A, per benchmark and per area, with paired intervals.

Inputs are two ``score.py`` scores files on the same rows, plus a rows file
that maps each row id to its benchmark. Each benchmark gets the paired
difference of accuracy (``B - A``) with a group bootstrap interval. Its
contribution to the overall gap is ``weight * difference`` in points, where the
weights are yours (an index's benchmark weights, or traffic shares) and
default to equal. Benchmarks are ranked by contribution, with the cumulative
share of the positive gap, and rolled up by area, so you can see which few
benchmarks account for most of the gap and spend data work there.

The intervals are a group bootstrap (whole groups resampled, both runs
together). Fold-based paired intervals, another common method, give somewhat
different widths, so name the method when you report them.

::

    python -m recipes.sft_quickstart.decision_model.data_recipe.gap \
      a=runs/ours/preds.jsonl b=runs/reference/preds.jsonl rows=val_meta.jsonl out=gap.md
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import chz
from recipes.sft_quickstart.decision_model.data_recipe.rows import read_jsonl
from recipes.sft_quickstart.decision_model.metrics import paired_bootstrap

logger = logging.getLogger(__name__)


def gap_table(a: Sequence[dict[str, Any]], b: Sequence[dict[str, Any]], benchmark_of: dict[str, str], *,
              weights: dict[str, dict[str, Any]] | None = None, n_boot: int = 1000, seed: int = 0) -> dict[str, Any]:
    """Per-benchmark paired differences (``b - a``), contributions in points, ranking, and area roll-up."""
    weights = weights or {}
    benchmarks = sorted({benchmark_of[str(r["id"])] for r in a if str(r["id"]) in benchmark_of})
    default_weight = 1 / len(benchmarks) if benchmarks else 0.0
    rows = []
    for name in benchmarks:
        a_rows = [r for r in a if benchmark_of.get(str(r["id"])) == name]
        b_rows = [r for r in b if benchmark_of.get(str(r["id"])) == name]
        # paired_bootstrap(x, y) is metric(x) - metric(y), so pass b first for b - a.
        diff = paired_bootstrap(b_rows, a_rows, n_boot=n_boot, seed=seed)
        meta = weights.get(name, {})
        weight = float(meta.get("weight", default_weight))
        rows.append({
            "benchmark": name, "area": meta.get("area", "unassigned"), "weight": weight, "n": diff["n"],
            "diff": diff["diff"], "ci95": diff["ci95"], "significant": diff["ci95"][0] > 0 or diff["ci95"][1] < 0,
            "contribution": 100 * weight * diff["diff"],
        })
    rows.sort(key=lambda r: -r["contribution"])
    positive = sum(r["contribution"] for r in rows if r["contribution"] > 0)
    running = 0.0
    for row in rows:
        running += max(row["contribution"], 0.0)
        row["cumulative_share"] = running / positive if positive else 0.0
    areas: dict[str, float] = {}
    for row in rows:
        areas[row["area"]] = areas.get(row["area"], 0.0) + row["contribution"]
    return {"ci_method": "paired group bootstrap, 95%", "metric": "accuracy",
            "total_points": sum(r["contribution"] for r in rows), "positive_points": positive, "benchmarks": rows,
            "areas": dict(sorted(areas.items(), key=lambda item: -item[1]))}


def markdown(table: dict[str, Any]) -> str:
    lines = [f"Total gap (B - A): {table['total_points']:+.2f} points; positive part {table['positive_points']:.2f}. "
             f"Metric: {table['metric']}; intervals: {table['ci_method']}.", "",
             "| # | benchmark | area | weight | n | B - A | 95% CI | points | cumulative |", "|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(table["benchmarks"], 1):
        lo, hi = r["ci95"]
        lines.append(f"| {i} | {r['benchmark']} | {r['area']} | {r['weight']:.4f} | {r['n']} | {100 * r['diff']:+.1f} | "
                     f"[{100 * lo:+.1f}, {100 * hi:+.1f}] | {r['contribution']:+.2f} | {r['cumulative_share']:.0%} |")
    lines += ["", "| area | points |", "|---|---|"] + [f"| {k} | {v:+.2f} |" for k, v in table["areas"].items()]
    return "\n".join(lines) + "\n"


@chz.chz
class Config:
    # Two score.py scores files on the same rows; the table is B - A.
    a: str
    b: str
    # Any JSONL with each row's id and its benchmark (the field named by `benchmark_field`).
    rows: str
    benchmark_field: str = "benchmark"
    # Optional JSON {benchmark: {"weight": w, "area": name}}.
    weights: str | None = None
    out: str | None = None
    n_boot: int = 1000


def main(config: Config) -> dict[str, Any]:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    benchmark_of = {str(r["id"]): str(r[config.benchmark_field]) for r in read_jsonl(config.rows) if config.benchmark_field in r}
    weights = json.loads(Path(config.weights).expanduser().read_text()) if config.weights else None
    table = gap_table(read_jsonl(config.a), read_jsonl(config.b), benchmark_of, weights=weights, n_boot=config.n_boot)
    text = markdown(table)
    if config.out:
        Path(config.out).expanduser().write_text(text)
    logger.info("%s", text)
    return table


if __name__ == "__main__":
    chz.nested_entrypoint(main)
