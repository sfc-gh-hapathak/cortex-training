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

"""The anchor gate: measure a labeller against human or program labels before trusting it at scale.

Use it before scaling any label a model assigns or could change: a judge
panel's labels, or an LLM rewrite of program-labelled rows into natural text.

1. Collect an anchor set of at least 300 rows of the same task whose gold label
   comes from humans or a program.
2. Split it into dev and test (by ``family_id``), once, with a fixed seed.
3. Pre-register the metric and threshold before the test split is read.
4. Tune prompts and rules on dev only, as often as you like.
5. Read test once. A second read is refused: a test split that failed is
   spent, so fix the labeller and validate again on fresh rows.

The ledger file records all of this, and :func:`require_passed` lets later
stages refuse rows from a labeller (``rule_version``) without a passing gate.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Sequence
from datetime import datetime
from datetime import timezone
from pathlib import Path
from typing import Any

MIN_ANCHOR_ROWS = 300
METRICS = ("agreement", "precision")


class AnchorError(RuntimeError):
    pass


def split_anchor(rows: Sequence[dict[str, Any]], *, seed: int = 0, dev_fraction: float = 0.5) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """``(dev, test)`` by ``family_id``. Raises when fewer than 300 rows, or a row's gold isn't from humans or a program."""
    if len(rows) < MIN_ANCHOR_ROWS:
        raise AnchorError(f"an anchor set needs at least {MIN_ANCHOR_ROWS} rows, got {len(rows)}")
    bad = [r.get("id") for r in rows if r.get("label_assigned_by") not in ("dataset", "program")]
    if bad:
        raise AnchorError(f"anchor gold must come from humans (dataset) or a program; {len(bad)} rows don't, e.g. {bad[:3]}")
    families = sorted({str(r.get("family_id") or r["id"]) for r in rows})
    random.Random(seed).shuffle(families)
    dev_families = set(families[: round(len(families) * dev_fraction)])
    dev = [r for r in rows if str(r.get("family_id") or r["id"]) in dev_families]
    test = [r for r in rows if str(r.get("family_id") or r["id"]) not in dev_families]
    return dev, test


def score(gold: dict[str, str], predicted: dict[str, str | None], *, metric: str, positive: str | None = None) -> dict[str, Any]:
    """``agreement``: the share of rows where the labeller's label equals gold. ``precision``: of the rows the labeller
    labelled ``positive``, the share that are ``positive`` in gold.

    A row the labeller failed on (no label, unparsed, or a generator that got
    stuck or truncated) counts as a failed item: wrong for ``agreement``, and
    reported as ``failed`` for both.
    """
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")
    ids = sorted(gold)
    failed = sum(predicted.get(i) is None for i in ids)
    if metric == "agreement":
        value = sum(predicted.get(i) == gold[i] for i in ids) / len(ids)
        return {"metric": metric, "value": value, "n": len(ids), "failed": failed}
    if positive is None:
        raise ValueError("precision needs positive=")
    flagged = [i for i in ids if predicted.get(i) == positive]
    value = sum(gold[i] == positive for i in flagged) / len(flagged) if flagged else 0.0
    return {"metric": metric, "value": value, "n": len(flagged), "coverage": len(flagged) / len(ids), "failed": failed}


def _ids_hash(rows: Sequence[dict[str, Any]]) -> str:
    return hashlib.sha256("\n".join(sorted(str(r["id"]) for r in rows)).encode()).hexdigest()


class AnchorLedger:
    """One labeller's gate, in one JSON file."""

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser()

    def _read(self) -> dict[str, Any]:
        return json.loads(self.path.read_text()) if self.path.exists() else {}

    def _write(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1))
        tmp.replace(self.path)

    def preregister(self, *, rule_version: str, metric: str, threshold: float, dev: Sequence[dict[str, Any]],
                    test: Sequence[dict[str, Any]], positive: str | None = None, note: str = "") -> dict[str, Any]:
        """Record the labeller, metric, threshold and the exact test ids before the test split is read."""
        if self._read():
            raise AnchorError(f"{self.path} already holds a registration; a new labeller version needs a new ledger")
        if metric not in METRICS or not 0 < threshold <= 1:
            raise ValueError(f"metric must be one of {METRICS} and threshold in (0, 1], got {metric!r}, {threshold}")
        data = {
            "rule_version": rule_version, "metric": metric, "threshold": threshold, "positive": positive, "note": note,
            "dev_rows": len(dev), "test_rows": len(test), "test_ids_sha256": _ids_hash(test),
            "registered_utc": datetime.now(timezone.utc).isoformat(), "test_read": False,
        }
        self._write(data)
        return data

    def evaluate_dev(self, dev: Sequence[dict[str, Any]], predicted: dict[str, str | None]) -> dict[str, Any]:
        """The registered metric on dev; read it as often as you like."""
        reg = self._registration()
        return score({str(r["id"]): str(r["answer"]) for r in dev}, predicted, metric=reg["metric"], positive=reg["positive"])

    def evaluate_test(self, test: Sequence[dict[str, Any]], predicted: dict[str, str | None]) -> dict[str, Any]:
        """The one read of the test split: scores it, records pass or fail, and refuses any later read."""
        reg = self._registration()
        if reg["test_read"]:
            raise AnchorError(f"the test split of {reg['rule_version']} was already read; validate a fixed labeller on fresh rows")
        if _ids_hash(test) != reg["test_ids_sha256"]:
            raise AnchorError("these are not the test rows registered for this ledger")
        result = score({str(r["id"]): str(r["answer"]) for r in test}, predicted, metric=reg["metric"], positive=reg["positive"])
        reg.update(test_read=True, test_result=result, passed=result["value"] >= reg["threshold"],
                   read_utc=datetime.now(timezone.utc).isoformat())
        self._write(reg)
        return reg

    def _registration(self) -> dict[str, Any]:
        reg = self._read()
        if not reg:
            raise AnchorError(f"{self.path}: preregister the metric and threshold first")
        return reg


def require_passed(rows: Sequence[dict[str, Any]], ledgers: Sequence[str | Path]) -> None:
    """Raise unless every judged or model-rewritten row's ``rule_version`` has a passing ledger.

    Rows are covered when ``label_assigned_by`` is ``judge`` or when they carry
    ``rewritten_by`` (an LLM changed text that the label depends on).
    """
    passed = {}
    for path in ledgers:
        reg = AnchorLedger(path)._read()
        if reg:
            passed[reg["rule_version"]] = bool(reg.get("passed"))
    needing = {str(r.get("rule_version")) for r in rows if r.get("label_assigned_by") == "judge" or r.get("rewritten_by")}
    failing = sorted(v for v in needing if not passed.get(v))
    if failing:
        raise AnchorError(f"no passing anchor gate for rule_version {failing}; run anchor.py on a human- or program-labelled set first")
