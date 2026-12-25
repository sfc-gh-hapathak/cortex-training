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

"""The intake gate, licence and generator policy, drop lists, and canary strings.

Nothing from a source is used until its card passes the gate. Drop lists and
canary strings are files you supply: this module ships the mechanism, never
the lists.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Any

from recipes.sft_quickstart.decision_model.data_recipe.rows import row_key
from recipes.sft_quickstart.decision_model.data_recipe.rows import row_text

# A licence that forbids commercial use or redistribution fails the gate.
RESTRICTED_LICENCE = re.compile(r"(?i)\bNC\b|non-?commercial|research[- ]only|no[- ]redistribution|no[- ]derivatives")

# Licences that allow commercial use, modification, and redistribution of a model's outputs. A model generator is
# allowed when its licence (from the model catalog's model.json, or from GeneratorPolicy.licences) is one of these.
PERMISSIVE_LICENCES = ("apache 2.0", "apache-2.0", "mit", "bsd-2-clause", "bsd-3-clause", "cc0-1.0", "cc-by-4.0")
# Generators that are not models.
NON_MODEL_GENERATORS = ("human", "program", "none", "rule-based")


def model_licence(model: str, licences: dict[str, str] | None = None) -> str | None:
    """A model's licence name: from ``licences`` if listed there, else from its model-catalog entry, else None."""
    if licences and model in licences:
        return licences[model]
    from recipes.utils import load_catalog_model

    try:
        return (load_catalog_model(model)[1].get("license") or {}).get("name")
    except FileNotFoundError:
        return None


class IntakeError(ValueError):
    pass


@dataclass(frozen=True)
class SourceCard:
    """What you know about a source before using it."""

    name: str
    licence: str
    # The model (exact model ID) or process that wrote every synthetic field; "human" for annotated data.
    generators: tuple[str, ...]
    # Only a training split may be used.
    split: str = "train"
    # Whether the source carries a do-not-train canary.
    has_canary: bool = False
    # Whether the source, or its parent, is one of your evaluation benchmarks.
    is_eval_benchmark: bool = False
    # A third-party copy must be checked against the official release (rows, splits, fields).
    mirror_of: str | None = None
    mirror_verified: bool = False
    share_alike: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SourceCard:
        values = dict(data)
        values["generators"] = tuple(values.get("generators") or ())
        return cls(**values)


@dataclass(frozen=True)
class GeneratorPolicy:
    """Which generators may have written a source's synthetic fields.

    ``human``, ``program``, ``none`` and ``rule-based`` are always allowed. A
    model is named by its exact model ID and allowed only when its licence is
    in ``permissive``. Licences come from the model catalog; add models outside
    it with ``licences={model_id: licence_name}``, from the model's official
    licence. Anything else, including "unknown", is refused: the policy is
    deny-by-default. ``deny`` patterns refuse a model even when its licence
    would pass.
    """

    permissive: tuple[str, ...] = PERMISSIVE_LICENCES
    licences: dict[str, str] = field(default_factory=dict)
    deny: tuple[str, ...] = ()

    def allows(self, generator: str) -> bool:
        name = generator.strip()
        if "unknown" in name.lower() or any(re.search(p, name) for p in self.deny):
            return False
        if name.lower() in NON_MODEL_GENERATORS:
            return True
        licence = model_licence(name, self.licences)
        return licence is not None and licence.strip().lower() in {p.lower() for p in self.permissive}


def intake_gate(card: SourceCard, policy: GeneratorPolicy | None = None) -> dict[str, Any]:
    """The card's checks; raises :class:`IntakeError` listing every failure."""
    policy = policy or GeneratorPolicy()
    failures = []
    if not card.licence.strip():
        failures.append("no licence")
    elif RESTRICTED_LICENCE.search(card.licence):
        failures.append(f"licence {card.licence!r} restricts commercial use or redistribution")
    if not card.generators:
        failures.append("no generators recorded (use 'human' for annotated data)")
    failures += [f"generator {g!r} is not allowed by the policy" for g in card.generators if not policy.allows(g)]
    if card.split != "train":
        failures.append(f"split {card.split!r}: only a training split may be used")
    if card.has_canary:
        failures.append("the source carries a do-not-train canary")
    if card.is_eval_benchmark:
        failures.append("the source is (or derives from) an evaluation benchmark")
    if card.mirror_of and not card.mirror_verified:
        failures.append(f"mirror of {card.mirror_of!r} not verified against the official release")
    if failures:
        raise IntakeError(f"{card.name}: intake failed: " + "; ".join(failures))
    return {"source": card.name, "passed": True, "share_alike": card.share_alike}


@dataclass(frozen=True)
class DropList:
    """Row keys to remove (one per line), for example rows from a generator a licence review excluded."""

    name: str
    keys: frozenset[str]
    sha256: str

    @classmethod
    def load(cls, path: str | Path) -> DropList:
        data = Path(path).expanduser().read_bytes()
        keys = frozenset(line.strip() for line in data.decode("utf-8").splitlines() if line.strip() and not line.startswith("#"))
        return cls(name=Path(path).name, keys=keys, sha256=hashlib.sha256(data).hexdigest())


def apply_drop_lists(
    rows: Iterable[dict[str, Any]], drop_lists: Sequence[DropList], key: Callable[[dict[str, Any]], str] = row_key
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Rows whose id or content key is on no list, and how many each list removed.

    A list entry matches a row's ``id`` or its :func:`rows.row_key`, so a list
    can be written either way.
    """
    kept, dropped = [], {d.name: 0 for d in drop_lists}
    for row in rows:
        hit = next((d for d in drop_lists if str(row.get("id")) in d.keys or key(row) in d.keys), None)
        if hit:
            dropped[hit.name] += 1
        else:
            kept.append(row)
    return kept, dropped


def load_canaries(path: str | Path) -> tuple[str, ...]:
    """Canary strings, one per line (for example the do-not-train markers your evaluation sets publish)."""
    lines = Path(path).expanduser().read_text(encoding="utf-8").splitlines()
    return tuple(line.strip() for line in lines if line.strip() and not line.startswith("#"))


def drop_canaries(rows: Iterable[dict[str, Any]], canaries: Sequence[str]) -> tuple[list[dict[str, Any]], int]:
    """Rows whose text contains none of ``canaries`` (case-insensitive), and how many were dropped."""
    lowered = [c.lower() for c in canaries]
    kept, dropped = [], 0
    for row in rows:
        text = row_text(row).lower()
        if any(c in text for c in lowered):
            dropped += 1
        else:
            kept.append(row)
    return kept, dropped

