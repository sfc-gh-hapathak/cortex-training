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

"""Label decision rows with a panel of open-weight judges; writes one JSON line of votes per row.

::

    python -m recipes.sft_quickstart.decision_model.data_recipe.judge.run \
      rows=candidates.jsonl out=votes.jsonl generator_models=Qwen/Qwen3-30B-A3B max_gpu_hours=20

The judges' endpoints start when the run starts (the scarce one first) and are
cancelled when it ends, fails, or runs out of budget. Rows already in ``out``
are skipped, so rerunning the command resumes. ``dry_run=true`` prints the plan
(judges, order, GPUs) without starting anything.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import chz
from recipes.sft_quickstart.decision_model.data_recipe.judge.panel import DEFAULT_PANEL
from recipes.sft_quickstart.decision_model.data_recipe.judge.panel import READOUT
from recipes.sft_quickstart.decision_model.data_recipe.judge.panel import check_no_self_judging
from recipes.sft_quickstart.decision_model.data_recipe.judge.panel import judge_conversation
from recipes.sft_quickstart.decision_model.data_recipe.judge.panel import run_panel
from recipes.sft_quickstart.decision_model.data_recipe.rows import read_jsonl
from recipes.sft_quickstart.decision_model.data_recipe.serving import Budget
from recipes.sft_quickstart.decision_model.data_recipe.serving import EndpointSpec
from recipes.sft_quickstart.decision_model.data_recipe.serving import check_models
from recipes.sft_quickstart.decision_model.data_recipe.serving import endpoint_gpus
from recipes.sft_quickstart.decision_model.data_recipe.serving import endpoints
from recipes.sft_quickstart.decision_model.data_recipe.serving import generate

logger = logging.getLogger(__name__)


@chz.chz
class Config:
    rows: str
    out: str
    # A JSON list of EndpointSpec fields; omit for the default panel (openai/gpt-oss-120b, zai-org/GLM-5.3-Flash,
    # Qwen/Qwen4-35B-A3B).
    judges_file: str | None = None
    # Models that wrote the rows (comma-separated). No judge may come from their families.
    generator_models: str = ""
    rule: str = "unanimous"
    early_stop: bool = True
    block: int = 500
    max_gpu_hours: float | None = None
    max_tokens_budget: int | None = None
    connection: str | None = None
    config: str | None = None
    dry_run: bool = False


def load_judges(path: str | None) -> list[EndpointSpec]:
    if not path:
        return list(DEFAULT_PANEL)
    return [EndpointSpec(**entry) for entry in json.loads(Path(path).expanduser().read_text())]


def plan(judges: Sequence[EndpointSpec]) -> list[dict[str, Any]]:
    return [{"name": j.name, "model": j.model, "context": j.context, "hardware": j.hardware, "scarce": j.scarce,
             "gpus": endpoint_gpus(j.body())} for j in sorted(judges, key=lambda j: not j.scarce)]


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            ids.add(json.loads(line)["id"])
        except (json.JSONDecodeError, KeyError):
            continue  # a torn last line from an interrupted run
    return ids


def main(config: Config) -> dict[str, Any]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    judges = load_judges(config.judges_file)
    check_models(judges)
    check_no_self_judging(judges, [m.strip() for m in config.generator_models.split(",") if m.strip()])
    if config.dry_run:
        report = {"plan": plan(judges)}
        logger.info("%s", json.dumps(report))
        return report

    out = Path(config.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    finished = done_ids(out)
    todo = [r for r in read_jsonl(config.rows) if str(r["id"]) not in finished]
    logger.info("%d rows to judge (%d already in %s)", len(todo), len(finished), out)
    if not todo:
        return {"judged": 0}

    from recipes.utils import build_renderer
    from recipes.utils import make_client

    client = make_client(config.config, config.connection)
    budget = Budget(max_gpu_hours=config.max_gpu_hours, max_tokens=config.max_tokens_budget)
    renderers = {j.name: build_renderer(j.model, renderer_name=j.renderer_name, enable_thinking=j.reasoning)[1] for j in judges}
    counts = {"judged": 0, "labelled": 0, "early_stopped": 0, "reruns": 0}
    with endpoints(client, judges, budget=budget) as jobs:

        def ask(judge: EndpointSpec, rows, max_tokens: int) -> dict[str, str]:
            completions = generate(client, jobs[judge.name], renderers[judge.name],
                                   [judge_conversation(r, judge) for r in rows], max_tokens=max_tokens,
                                   reasoning=judge.reasoning, budget=budget)
            return {str(r["id"]): c.text for r, c in zip(rows, completions)}

        for start in range(0, len(todo), config.block):
            budget.check()
            block = todo[start : start + config.block]
            result = run_panel(block, judges, ask, rule=config.rule, early_stop=config.early_stop)
            with out.open("a", encoding="utf-8") as handle:
                for row in block:
                    i = str(row["id"])
                    record = {"id": i, "votes": result.votes[i], "label": result.labels[i], "early_stopped": i in result.early_stopped,
                              "readout": READOUT}
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            counts["judged"] += len(block)
            counts["labelled"] += sum(v is not None for v in result.labels.values())
            counts["early_stopped"] += len(result.early_stopped)
            counts["reruns"] += result.reruns
            logger.info("%d/%d rows; %s; %.2f GPU-hours", counts["judged"], len(todo), counts, budget.gpu_hours())
    # Early stopping lowers the unanimous share against a full panel, so report the two side by side.
    counts["early_stopped_share"] = counts["early_stopped"] / max(counts["judged"], 1)
    counts["readout"] = READOUT
    counts["gpu_hours"] = round(budget.gpu_hours(), 3)
    counts["tokens"] = budget.tokens
    logger.info("%s", json.dumps(counts))
    return counts


if __name__ == "__main__":
    chz.nested_entrypoint(main)
