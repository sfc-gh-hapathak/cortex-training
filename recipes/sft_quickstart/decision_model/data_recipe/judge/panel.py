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

"""A panel of open-weight judges voting on decision rows.

Each judge sees the row with its options in a shuffled order (seeded by row id
and judge name), at temperature 0, and votes for one option. The panel's label
is the unanimous vote (the default) or the majority. With ``early_stop``, the
third and later judges only vote where the first two agree, which is all the
unanimous rule needs. A vote that can't be parsed is rerun once with a larger
``max_tokens`` (usually a reasoning judge that ran out of room), then counted
as no vote. Reruns happen only for a judge whose unparsed share is above
``rerun_threshold`` (3%), so a judge that is simply bad at the format isn't
paid for twice.

Two rules keep the labels honest: no judge may share a model family with the
model that generated the rows, and every judge prompt should be validated on an
anchor set before the panel's labels are used (``anchor.py``).
"""

from __future__ import annotations

import hashlib
import random
import re
from collections.abc import Callable
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from recipes.sft_quickstart.decision_model.data_recipe.serving import EndpointSpec
from recipes.sft_quickstart.decision_model.data_recipe.serving import final_text
from recipes.sft_quickstart.decision_model.data_recipe.serving import has_final
from recipes.sft_quickstart.decision_model.task import DEFAULT_SYSTEM_PROMPT
from recipes.sft_quickstart.decision_model.task import arrange_options
from recipes.sft_quickstart.decision_model.task import parse_options
from recipes.sft_quickstart.decision_model.task import render_user

Row = dict[str, Any]
RULES = ("unanimous", "majority")

# The default panel: three permissively licensed open-weight models from different families (licences from each
# model's official repository: gpt-oss-120b Apache-2.0, GLM-5.3-Flash MIT, Qwen4-35B-A3B Apache-2.0). gpt-oss-120b is
# served at the long context only, and capacity for it is the scarcest, so it starts first. The two reasoning judges
# use their low-effort renderers with a small budget; their short answers parse without the final-answer marker.
DEFAULT_PANEL = (
    EndpointSpec(name="gpt-oss", model="openai/gpt-oss-120b", context="long", scarce=True, renderer_name="gpt_oss_low_reasoning",
                 reasoning=True, require_final=False, max_tokens=256),
    EndpointSpec(name="glm", model="zai-org/GLM-5.3-Flash", renderer_name="glm5_3_low_reasoning", reasoning=True,
                 require_final=False, max_tokens=256),
    EndpointSpec(name="qwen", model="Qwen/Qwen4-35B-A3B", renderer_name="qwen4_disable_thinking", max_tokens=16),
)
READOUT = "greedy generation (temperature 0), options shuffled per (row id, judge)"


class SelfJudgingError(ValueError):
    pass


def check_no_self_judging(judges: Sequence[EndpointSpec], generator_models: Sequence[str]) -> None:
    """Raise when a judge shares a model family with a model that generated the rows being judged."""
    families = {(m.split("/", 1)[0]).lower(): m for m in generator_models if m}
    clash = [(j.name, families[j.model_family]) for j in judges if j.model_family in families]
    if clash:
        raise SelfJudgingError(f"judges from the generator's model family: {clash}; pick judges from other families")


def judge_view(row: Row, judge: str) -> tuple[str, list[str], dict[str, str]]:
    """``(user prompt, keys, key -> option source)`` for one judge, with the options in that judge's order.

    The row's answer never reaches the prompt. ``judge`` is the shuffle seed
    name (a judge's ``shuffle_as``, or its name).
    """
    options, explicit = parse_options(row["options"], str(row.get("id")))
    seed = int(hashlib.sha256(f"{row['id']}|{judge}".encode()).hexdigest()[:16], 16)
    keyed, _ = arrange_options(options, options[0].source, explicit=explicit, key_style="letters", rng=random.Random(seed))
    user = render_user(row.get("state"), row["question"], keyed, show_text=True)
    return user, [str(o.key) for o in keyed], {str(o.key): o.source for o in keyed}


def parse_key(completion: str, keys: Sequence[str], *, require_final: bool = False) -> str | None:
    """The option key a completion chose, or None.

    Reads only the answer after any reasoning. An exact key wins, then a
    unique case-insensitive match, then the last whole-word key mention.
    ``require_final`` returns None for a reasoning completion that never
    reached its answer, instead of a key it mentioned while thinking.
    """
    if require_final and not has_final(completion):
        return None
    text = final_text(completion).strip("`*\"'. ")
    if text in keys:
        return text
    folded = [k for k in keys if k.lower() == text.lower()]
    if len(folded) == 1:
        return folded[0]
    best, position = None, -1
    for key in sorted(keys, key=len, reverse=True):
        for match in re.finditer(r"(?<![\w-])" + re.escape(key) + r"(?![\w-])", text):
            if match.start() > position:
                best, position = key, match.start()
    return best


def panel_label(votes: Sequence[str | None], rule: str = "unanimous") -> str | None:
    """The panel's label from its votes (option sources), or None when the rule isn't met."""
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, got {rule!r}")
    if not votes or (rule == "unanimous" and any(v is None for v in votes)):
        return None
    if rule == "unanimous":
        return votes[0] if all(v == votes[0] for v in votes) else None
    counts: dict[str, int] = {}
    for vote in votes:
        if vote is not None:
            counts[vote] = counts.get(vote, 0) + 1
    top = max(counts.items(), key=lambda item: item[1], default=(None, 0))
    return top[0] if top[1] * 2 > len(votes) else None


# A function that asks one judge about many rows: (judge, rows, max_tokens) -> {row id: raw completion}.
AskFn = Callable[[EndpointSpec, Sequence[Row], int], dict[str, str]]


@dataclass
class PanelResult:
    votes: dict[str, dict[str, str | None]]
    labels: dict[str, str | None]
    early_stopped: set[str]
    reruns: int


def run_panel(rows: Sequence[Row], judges: Sequence[EndpointSpec], ask: AskFn, *, rule: str = "unanimous",
              early_stop: bool = True, rerun_factor: int = 2, max_rerun_tokens: int = 16384,
              rerun_threshold: float = 0.03) -> PanelResult:
    """Collect every judge's vote on ``rows`` and the panel label of each row.

    Votes are option sources (the input's key or option text), so they don't
    depend on each judge's option order.
    """
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, got {rule!r}")
    ids = [str(r["id"]) for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate row ids; votes are keyed by id")
    votes: dict[str, dict[str, str | None]] = {str(r["id"]): {} for r in rows}
    staged = early_stop and rule == "unanimous" and len(judges) >= 3
    reruns = 0

    def collect(judge: EndpointSpec, todo: Sequence[Row]) -> None:
        nonlocal reruns
        views = {str(r["id"]): judge_view(r, judge.shuffle_as or judge.name) for r in todo}
        raw = ask(judge, todo, judge.max_tokens)
        parsed = {i: parse_key(raw.get(i, ""), views[i][1], require_final=judge.needs_final) for i in views}
        unparsed = [r for r in todo if parsed[str(r["id"])] is None]
        if unparsed and len(unparsed) / len(todo) > rerun_threshold:
            reruns += len(unparsed)
            raw = ask(judge, unparsed, min(judge.max_tokens * rerun_factor, max_rerun_tokens))
            for r in unparsed:
                i = str(r["id"])
                parsed[i] = parse_key(raw.get(i, ""), views[i][1], require_final=judge.needs_final)
        for i, key in parsed.items():
            votes[i][judge.name] = views[i][2].get(key) if key else None

    first = judges[:2] if staged else judges
    for judge in first:
        collect(judge, rows)
    early: set[str] = set()
    if staged:
        a, b = judges[0].name, judges[1].name
        agreed = [r for r in rows if votes[str(r["id"])][a] is not None and votes[str(r["id"])][a] == votes[str(r["id"])][b]]
        early = {str(r["id"]) for r in rows} - {str(r["id"]) for r in agreed}
        for judge in judges[2:]:
            if agreed:
                collect(judge, agreed)
            for i in early:
                votes[i][judge.name] = None
    labels = {i: (None if i in early else panel_label([v.get(j.name) for j in judges], rule)) for i, v in votes.items()}
    return PanelResult(votes=votes, labels=labels, early_stopped=early, reruns=reruns)


def judge_conversation(row: Row, judge: EndpointSpec, system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> list[dict[str, str]]:
    user, _, _ = judge_view(row, judge.shuffle_as or judge.name)
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": user}]
