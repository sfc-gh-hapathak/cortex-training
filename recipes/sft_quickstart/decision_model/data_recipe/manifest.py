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

"""Freeze a dataset: the rows, a manifest that describes them, and a READY file written last.

A frozen file is never overwritten. To change a dataset, freeze a new version
under a new name, so a job reading the old one is never surprised.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from recipes.sft_quickstart.decision_model.data_recipe.anchor import require_passed
from recipes.sft_quickstart.decision_model.data_recipe.rows import check_row
from recipes.sft_quickstart.decision_model.data_recipe.rows import write_jsonl


class FrozenError(FileExistsError):
    pass


def _shares(counts: Counter, top: int = 20) -> dict[str, Any]:
    """Label shares, or for a format with many distinct answers (numbers, free text) the count and the top few."""
    total = sum(counts.values())
    if len(counts) <= top:
        return {label: count / total for label, count in sorted(counts.items())}
    return {"distinct_labels": len(counts), "top": {label: count / total for label, count in counts.most_common(5)}}


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Counts a reviewer needs: rows and families, label shares per format, and who assigned the labels."""
    by_format: dict[str, Counter] = {}
    for row in rows:
        by_format.setdefault(str(row.get("format")), Counter())[str(row.get("answer"))] += 1
    return {
        "rows": len(rows),
        "families": len({row.get("family_id") for row in rows}),
        "label_shares_by_format": {fmt: _shares(counts) for fmt, counts in sorted(by_format.items())},
        "label_assigned_by": dict(sorted(Counter(str(row.get("label_assigned_by")) for row in rows).items())),
        "gen_models": dict(sorted(Counter(str(row.get("gen_model") or "none") for row in rows).items())),
        "sources": dict(sorted(Counter(str(row.get("source")) for row in rows).items())),
    }


def freeze(
    rows: Sequence[dict[str, Any]], out_dir: str | Path, name: str, *, config: dict[str, Any] | None = None,
    stats: dict[str, Any] | None = None, drop_lists: dict[str, str] | None = None,
    anchor_ledgers: Sequence[str | Path] = (),
) -> dict[str, Any]:
    """Write ``name.jsonl``, ``name.manifest.json`` and then ``READY.json`` under ``out_dir``; returns the manifest.

    Raises :class:`FrozenError` when ``name.jsonl`` already exists,
    ``ValueError`` when a row lacks its id, family, format, or label source, and
    ``anchor.AnchorError`` when judged or model-rewritten rows have no passing
    anchor gate among ``anchor_ledgers``.
    """
    out = Path(out_dir).expanduser()
    data_path = out / f"{name}.jsonl"
    if data_path.exists():
        raise FrozenError(f"{data_path} is already frozen; freeze a new version under a new name")
    for row in rows:
        check_row(row)
    require_passed(rows, anchor_ledgers)
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{name}: duplicate row ids")
    write_jsonl(data_path, rows)
    data_path.chmod(0o444)  # read-only: a frozen file is never edited in place
    manifest = {
        "name": name,
        "file": data_path.name,
        "sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        **summarize(rows),
        "drop_lists": drop_lists or {},
        "stage_stats": stats or {},
        "config": config or {},
        "anchor_ledgers": [str(Path(p).name) for p in anchor_ledgers],
    }
    (out / f"{name}.manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False, default=str))
    ready = out / "READY.json.tmp"
    ready.write_text(json.dumps({"file": data_path.name, "sha256": manifest["sha256"], "rows": len(rows)}, indent=1))
    os.replace(ready, out / "READY.json")
    return manifest


def verify_frozen(out_dir: str | Path) -> dict[str, Any]:
    """Check that the file named in ``READY.json`` still has the recorded hash; returns the READY record."""
    out = Path(out_dir).expanduser()
    ready = json.loads((out / "READY.json").read_text())
    actual = hashlib.sha256((out / ready["file"]).read_bytes()).hexdigest()
    if actual != ready["sha256"]:
        raise ValueError(f"{ready['file']} changed after it was frozen")
    return ready
