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

"""A toy source adapter: support tickets framed as a routing question and a yes/no billing question.

It shows the adapter contract on ``toy_source.jsonl`` (36 made-up tickets in
threads of three). Copy it to write an adapter for your own source.
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TEAMS = ["Billing", "Technical support", "Sales"]
HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class ToyTicketsAdapter:
    path: str = str(HERE / "toy_source.jsonl")

    def normalise(self) -> Iterator[dict[str, Any]]:
        for line in Path(self.path).read_text(encoding="utf-8").splitlines():
            raw = json.loads(line)
            # Tickets in one thread are near-duplicates, so the thread is the family.
            yield {"id": raw["id"], "family_id": raw["thread"], "state": raw["text"], "gold": raw["team"], "raw": raw}

    def frame(self, record: dict[str, Any], rng: random.Random) -> Iterator[dict[str, Any]]:
        options = list(TEAMS)
        rng.shuffle(options)
        yield {"id": f"{record['id']}:routing", "format": "routing", "state": record["state"],
               "question": "Which team should handle this ticket?", "options": options, "answer": record["gold"],
               "label_assigned_by": "dataset", "rule_version": "toy_tickets/1"}
        yield {"id": f"{record['id']}:is_billing", "format": "is_billing", "state": record["state"],
               "question": "Is this a billing request?", "options": [{"key": "yes", "text": ""}, {"key": "no", "text": ""}],
               "answer": "yes" if record["gold"] == "Billing" else "no", "label_assigned_by": "dataset",
               "rule_version": "toy_tickets/1"}

    def selftest(self) -> None:
        rows = list(self.frame({"id": "t", "family_id": "f", "state": "s", "gold": "Billing"}, random.Random(0)))
        assert [r["answer"] for r in rows] == ["Billing", "yes"]
