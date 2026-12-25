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

"""Open-weight LLM generation and rewriting on a Cortex Training sampling endpoint.

Two uses:

- :func:`generate_texts`: free-form generation from prompts (new states,
  questions, or candidate answers to verify with a program).
- :func:`rewrite_states`: rewrite a program-labelled row's state into natural
  text. The label was computed from the original, so a rewrite can silently
  change what the right answer is. Every rewritten row carries
  ``rewritten_by`` and a ``rule_version``, and ``manifest.freeze`` refuses it
  until that ``rule_version`` passes an anchor gate (``anchor.py``).

Truncated completions are dropped, never kept, and a reasoning model's
``max_tokens`` must cover its thinking as well as its answer.

::

    python -m recipes.sft_quickstart.decision_model.data_recipe.synth.llm \
      prompts=prompts.jsonl out=generations.jsonl max_tokens=8192 reasoning=true
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import chz
from recipes.sft_quickstart.decision_model.data_recipe.rows import read_jsonl
from recipes.sft_quickstart.decision_model.data_recipe.rows import write_jsonl
from recipes.sft_quickstart.decision_model.data_recipe.serving import Budget
from recipes.sft_quickstart.decision_model.data_recipe.serving import Completion
from recipes.sft_quickstart.decision_model.data_recipe.serving import EndpointSpec
from recipes.sft_quickstart.decision_model.data_recipe.serving import endpoints
from recipes.sft_quickstart.decision_model.data_recipe.serving import generate

logger = logging.getLogger(__name__)

DEFAULT_GENERATOR = EndpointSpec(name="generator", model="Qwen/Qwen3-30B-A3B", max_tokens=2048)

REWRITE_PROMPT = (
    "Rewrite the facts below as a short, natural passage. Keep every fact exactly: the same people, objects, places, "
    "numbers, and the order of events. Do not add facts, witnesses, or a summary at the end, and do not state the "
    "answer to any question about them. Reply with the passage only.\n\nFacts:\n{state}"
)

# conversations -> completions: the endpoint call (serving.generate), or a fake in tests.
GenerateFn = Callable[[Sequence[list[dict[str, str]]]], list[Completion]]


def rewrite_states(
    rows: Sequence[dict[str, Any]], complete: GenerateFn, *, model: str, rule_version: str,
    must_keep: Callable[[dict[str, Any]], Sequence[str]] | None = None, prompt: str = REWRITE_PROMPT,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Rewritten copies of ``rows`` and the count dropped per reason.

    ``must_keep(row)`` lists strings the rewrite must still contain (names,
    numbers): a mechanical post-check that catches the commonest corruptions
    before the anchor gate does.
    """
    completions = complete([[{"role": "user", "content": prompt.format(state=row.get("state") or "")}] for row in rows])
    kept, dropped = [], {"truncated": 0, "empty": 0, "lost_fact": 0}
    for row, completion in zip(rows, completions):
        if completion.truncated:
            dropped["truncated"] += 1
            continue
        if not completion.answer.strip():
            dropped["empty"] += 1
            continue
        if must_keep and any(fact not in completion.answer for fact in must_keep(row)):
            dropped["lost_fact"] += 1
            continue
        kept.append({**row, "state": completion.answer.strip(), "original_state": row.get("state"), "rewritten_by": model,
                     "gen_model": model, "rule_version": rule_version, "id": f"{row['id']}:rw"})
    return kept, dropped


@chz.chz
class Config:
    # JSONL with {"id", "prompt"} or {"id", "messages"}.
    prompts: str
    out: str
    model: str = DEFAULT_GENERATOR.model
    context: str = "standard"
    hardware: str = "h200"
    # Reasoning models think before answering: max_tokens covers both, and a completion without an answer is dropped.
    reasoning: bool = False
    max_tokens: int = 2048
    temperature: float = 0.8
    top_p: float = 0.95
    renderer_name: str | None = None
    max_gpu_hours: float | None = None
    connection: str | None = None
    config: str | None = None


def generate_texts(config: Config) -> dict[str, Any]:
    from recipes.utils import build_renderer
    from recipes.utils import make_client

    rows = read_jsonl(config.prompts)
    conversations = [r.get("messages") or [{"role": "user", "content": r["prompt"]}] for r in rows]
    spec = EndpointSpec(name="generator", model=config.model, context=config.context, hardware=config.hardware,
                        reasoning=config.reasoning, max_tokens=config.max_tokens, renderer_name=config.renderer_name)
    _, renderer, _ = build_renderer(spec.model, renderer_name=spec.renderer_name, enable_thinking=spec.reasoning)
    client = make_client(config.config, config.connection)
    budget = Budget(max_gpu_hours=config.max_gpu_hours)
    with endpoints(client, [spec], budget=budget) as jobs:
        completions = generate(client, jobs["generator"], renderer, conversations, max_tokens=config.max_tokens,
                               temperature=config.temperature, top_p=config.top_p, reasoning=config.reasoning, budget=budget)
    out = [{"id": r["id"], "model": config.model, "text": c.answer} for r, c in zip(rows, completions) if not c.truncated and c.answer]
    write_jsonl(Path(config.out), out)
    report = {"prompts": len(rows), "written": len(out), "dropped_truncated_or_empty": len(rows) - len(out),
              "gpu_hours": round(budget.gpu_hours(), 3)}
    logger.info("%s", json.dumps(report))
    return report


def main(config: Config) -> dict[str, Any]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return generate_texts(config)


if __name__ == "__main__":
    chz.nested_entrypoint(main)
