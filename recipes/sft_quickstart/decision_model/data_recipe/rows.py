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

"""The provenance every data-recipe row carries, and the keys used to dedupe and join rows.

Rows are decision rows in the format ``prepare.py`` reads (``state``,
``question``, ``options``, ``answer``), plus ``id``, ``family_id``, ``format``,
and the provenance fields below. ``family_id`` groups rows that must stay in
one split (the same document, database, session, or generated instance).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from recipes.sft_quickstart.decision_model.task import content_key

# Who assigned each label:
#   dataset   the source's own human annotation
#   program   computed by code, or true by construction
#   pipeline  assumed, such as a sampled negative
#   judge     a judge panel's decision
LABEL_SOURCES = ("dataset", "program", "pipeline", "judge")

PROVENANCE_FIELDS = (
    "source",
    "licence",
    "gen_model",
    "judge_models",
    "label_assigned_by",
    "rule_version",
    "family_id",
)


def check_row(row: dict[str, Any], where: str = "") -> None:
    """Raise when a row lacks an id, a family, a format, or a known ``label_assigned_by``."""
    name = where or str(row.get("id"))
    for field in ("id", "family_id", "format"):
        if not row.get(field):
            raise ValueError(f"{name}: missing {field}")
    if row.get("label_assigned_by") not in LABEL_SOURCES:
        raise ValueError(f"{name}: label_assigned_by must be one of {LABEL_SOURCES}, got {row.get('label_assigned_by')!r}")


def row_key(row: dict[str, Any]) -> str:
    """A stable hash of what the row renders to (state, question, options, answer), ignoring ids and option order."""
    return hashlib.blake2b(json.dumps(content_key(row), ensure_ascii=False).encode(), digest_size=8).hexdigest()


def row_text(row: dict[str, Any]) -> str:
    """Every piece of text a row shows the model, for canary and contamination checks."""
    options = row.get("options") or []
    parts = [str(row.get("state") or ""), str(row.get("question") or "")]
    for option in options:
        parts.append(option if isinstance(option, str) else f"{option.get('key', '')} {option.get('text', '')}")
    return "\n".join(parts)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).expanduser().open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count
