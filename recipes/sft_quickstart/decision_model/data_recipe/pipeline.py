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

"""The transform pipeline: turn one source into frozen decision rows through fixed, checked stages.

::

    0 intake gate -> 1 normalise -> 2 frame -> 3 verify -> 4 balance -> 5 dedupe
      -> 6 decontaminate (+ canaries, drop lists) -> 7 hold out by family -> 8 freeze

A source supplies an adapter with ``normalise()`` (raw items to records with
``id`` and ``family_id``) and ``frame(record, rng)`` (records to decision
rows). Everything else is shared. The label prior is re-asserted after every
stage that removes rows. Difficulty filtering needs a model and runs
separately (``difficulty.py``), on the frozen rows.
"""

from __future__ import annotations

import importlib
import json
import logging
import random
from collections import Counter
from collections.abc import Iterable
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Any
from typing import Protocol

import chz
from recipes.sft_quickstart.decision_model.data_recipe.anchor import require_passed
from recipes.sft_quickstart.decision_model.data_recipe.balance import balance_to_prior
from recipes.sft_quickstart.decision_model.data_recipe.decontam import EvalIndex
from recipes.sft_quickstart.decision_model.data_recipe.decontam import decontaminate
from recipes.sft_quickstart.decision_model.data_recipe.intake import DropList
from recipes.sft_quickstart.decision_model.data_recipe.intake import GeneratorPolicy
from recipes.sft_quickstart.decision_model.data_recipe.intake import SourceCard
from recipes.sft_quickstart.decision_model.data_recipe.intake import apply_drop_lists
from recipes.sft_quickstart.decision_model.data_recipe.intake import drop_canaries
from recipes.sft_quickstart.decision_model.data_recipe.intake import intake_gate
from recipes.sft_quickstart.decision_model.data_recipe.intake import load_canaries
from recipes.sft_quickstart.decision_model.data_recipe.manifest import freeze
from recipes.sft_quickstart.decision_model.data_recipe.rows import check_row
from recipes.sft_quickstart.decision_model.data_recipe.rows import read_jsonl
from recipes.sft_quickstart.decision_model.data_recipe.rows import write_jsonl
from recipes.sft_quickstart.decision_model.task import decision_row
from recipes.sft_quickstart.decision_model.task import dedupe_rows

logger = logging.getLogger(__name__)

Row = dict[str, Any]


class Adapter(Protocol):
    def normalise(self) -> Iterable[Row]:
        """Raw source items as records with at least ``id`` and ``family_id``; keep the raw fields."""
        ...

    def frame(self, record: Row, rng: random.Random) -> Iterable[Row]:
        """Decision rows for one record, each with ``format`` and ``label_assigned_by``."""
        ...

    # Optional: selftest() -> None, a unit check of a program labeller, run before verify.


@dataclass(frozen=True)
class PipelineConfig:
    name: str
    out_dir: str
    seed: int = 0
    # Per format, the label shares to match (those of your evaluation or traffic), for example {"yes_no": {"yes": 0.4, "no": 0.6}}.
    prior: dict[str, dict[str, float]] = field(default_factory=dict)
    # Per format, the most rows to keep.
    cap: dict[str, int] = field(default_factory=dict)
    # Share of families written to NAME.holdout.jsonl instead of the frozen file.
    holdout_fraction: float = 0.0
    # Rows written to NAME.spotcheck.json for a by-hand check of the labels.
    spot_check: int = 30
    ngram_threshold: float = 0.5


def _by_format(rows: Sequence[Row]) -> dict[str, list[Row]]:
    groups: dict[str, list[Row]] = {}
    for row in rows:
        groups.setdefault(str(row["format"]), []).append(row)
    return groups


def balance_formats(rows: Sequence[Row], config: PipelineConfig, where: str) -> list[Row]:
    """Balance each format to its prior (or cap it), asserting the prior after the cut."""
    out: list[Row] = []
    for fmt, xs in sorted(_by_format(rows).items()):
        if fmt in config.prior:
            out += balance_to_prior(xs, config.prior[fmt], cap=config.cap.get(fmt), seed=config.seed, where=f"{where}:{fmt}")
        else:
            xs = list(xs)
            random.Random(config.seed).shuffle(xs)
            out += xs[: config.cap.get(fmt, len(xs))]
    return out


def spot_check_sample(rows: Sequence[Row], n: int, seed: int) -> list[Row]:
    """``n`` rows to check by hand, an equal share per ``distractor_source`` when rows record one.

    One bad distractor type (an edit that often leaves the option correct)
    hides inside an aggregate sample, so each type gets its own share.
    """
    rng = random.Random(f"{seed}:spot")
    by_source: dict[str, list[Row]] = {}
    for row in rows:
        by_source.setdefault(str(row.get("distractor_source")), []).append(row)
    per = max(1, n // len(by_source)) if by_source else 0
    return [r for _, xs in sorted(by_source.items()) for r in rng.sample(xs, min(per, len(xs)))]


def frame_rows(card: SourceCard, adapter: Adapter, seed: int) -> tuple[list[Row], dict[str, Any]]:
    records = list(adapter.normalise())
    for record in records:
        if not record.get("id") or not record.get("family_id"):
            raise ValueError(f"normalise contract: every record needs id and family_id, got {sorted(record)}")
    rng = random.Random(f"{seed}:frame")
    rows = []
    for record in records:
        for row in adapter.frame(record, rng):
            row.setdefault("family_id", record["family_id"])
            row.setdefault("source", card.name)
            row.setdefault("licence", card.licence)
            check_row(row)
            decision_row(row, len(rows))  # validates the question, options, and answer as prepare.py will
            rows.append(row)
    stats = {"records": len(records), "families": len({r["family_id"] for r in records}), "rows": len(rows),
             "formats": dict(Counter(r["format"] for r in rows))}
    return rows, stats


def run_pipeline(
    card: SourceCard, adapter: Adapter, config: PipelineConfig, *, policy: GeneratorPolicy | None = None,
    eval_index: EvalIndex | None = None, drop_lists: Sequence[DropList] = (), canaries: Sequence[str] = (),
    anchor_ledgers: Sequence[str | Path] = (),
) -> dict[str, Any]:
    """Run every stage and freeze the result; returns the manifest. Any failed check raises before anything is frozen."""
    stats: dict[str, Any] = {"0_intake": intake_gate(card, policy)}
    rows, stats["1_2_normalise_frame"] = frame_rows(card, adapter, config.seed)

    selftest = getattr(adapter, "selftest", None)
    if callable(selftest):
        selftest()
    require_passed(rows, anchor_ledgers)
    out = Path(config.out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    spot = spot_check_sample(rows, config.spot_check, config.seed)
    (out / f"{config.name}.spotcheck.json").write_text(json.dumps(spot, indent=1, ensure_ascii=False))
    stats["3_verify"] = {"label_assigned_by": dict(Counter(r["label_assigned_by"] for r in rows)), "spot_check_rows": len(spot)}

    rows = balance_formats(rows, config, "balance")
    stats["4_balance"] = {"rows": len(rows)}

    rows, duplicates, conflicts = dedupe_rows(rows)
    rows = balance_formats(rows, config, "after dedupe")
    stats["5_dedupe"] = {"dropped": duplicates, "conflicting_ids": conflicts[:50], "rows": len(rows)}

    decon: dict[str, Any] = {}
    if eval_index is not None:
        rows, decon["eval"] = decontaminate(rows, eval_index, ngram_threshold=config.ngram_threshold)
    rows, decon["canary"] = drop_canaries(rows, canaries)
    rows, decon["drop_lists"] = apply_drop_lists(rows, drop_lists)
    rows = balance_formats(rows, config, "after decontam")
    stats["6_decontam"] = {**decon, "rows": len(rows)}

    families = sorted({str(r["family_id"]) for r in rows})
    held_families = set(random.Random(f"{config.seed}:holdout").sample(families, int(len(families) * config.holdout_fraction)))
    held = [r for r in rows if str(r["family_id"]) in held_families]
    rows = [r for r in rows if str(r["family_id"]) not in held_families]
    rows = balance_formats(rows, config, "after holdout")
    if held:
        write_jsonl(out / f"{config.name}.holdout.jsonl", held)
    stats["7_holdout"] = {"families": len(held_families), "rows": len(held)}

    return freeze(rows, out, config.name, config={**config.__dict__, "card": card.__dict__}, stats=stats,
                  drop_lists={d.name: d.sha256 for d in drop_lists}, anchor_ledgers=anchor_ledgers)


def load_spec(path: str | Path) -> dict[str, Any]:
    """A pipeline spec (JSON), with every relative file path resolved against the spec's own folder."""
    path = Path(path).expanduser().resolve()
    spec = json.loads(path.read_text())

    def here(p: str) -> Path:
        q = Path(p).expanduser()
        return q if q.is_absolute() else path.parent / q

    card = spec.get("card") or json.loads(here(spec["card_file"]).read_text())
    module_name, _, attr = spec["adapter"].partition(":")
    adapter = getattr(importlib.import_module(module_name), attr)(**spec.get("adapter_args", {}))
    texts: list[str] = []
    for entry in spec.get("eval_files", []):
        for row in read_jsonl(here(entry["path"])):
            texts += [str(row[f]) for f in entry["fields"] if row.get(f)]
    instructions = here(spec["eval_instructions_file"]).read_text().splitlines() if spec.get("eval_instructions_file") else []
    return {
        "card": SourceCard.from_dict(card),
        "adapter": adapter,
        "config": PipelineConfig(**{k: spec[k] for k in ("name", "out_dir", "seed", "prior", "cap", "holdout_fraction",
                                                         "spot_check", "ngram_threshold") if k in spec}),
        "eval_index": EvalIndex.build(texts, instructions=instructions) if texts or instructions else None,
        "drop_lists": [DropList.load(here(p)) for p in spec.get("drop_lists", [])],
        "canaries": load_canaries(here(spec["canaries_file"])) if spec.get("canaries_file") else (),
        "anchor_ledgers": [here(p) for p in spec.get("anchor_ledgers", [])],
    }


@chz.chz
class Config:
    # A pipeline spec (JSON): name, out_dir, card or card_file, adapter ("module:Class"), and the optional
    # adapter_args, prior, cap, holdout_fraction, eval_files, eval_instructions_file, canaries_file, drop_lists, anchor_ledgers.
    spec: str


def main(config: Config) -> dict[str, Any]:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    loaded = load_spec(config.spec)
    manifest = run_pipeline(loaded.pop("card"), loaded.pop("adapter"), loaded.pop("config"), **loaded)
    logger.info("%s", json.dumps({k: manifest[k] for k in ("name", "rows", "families", "label_shares_by_format", "stage_stats")}, default=str))
    return manifest


if __name__ == "__main__":
    chz.nested_entrypoint(main)
