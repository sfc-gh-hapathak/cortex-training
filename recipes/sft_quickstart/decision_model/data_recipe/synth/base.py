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

"""The generator interface for program-labelled skills, and the runner that turns generators into a frozen set.

A generator makes one decision row from a seeded random source. Its label is
computed by its own code (``label_assigned_by="program"``), so it needs no
judge, only a unit self-test. The runner draws rows, drops duplicates, balances
each generator's labels, asserts the prior, and freezes the set with a manifest.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any
from typing import Protocol

from recipes.sft_quickstart.decision_model.data_recipe.balance import balance_to_prior
from recipes.sft_quickstart.decision_model.data_recipe.manifest import freeze
from recipes.sft_quickstart.decision_model.task import content_key

Row = dict[str, Any]


class Generator(Protocol):
    # Unique name; also the row format and the start of every family_id.
    name: str
    # Bump when the generator's logic changes, so rows from different versions can be told apart.
    rule_version: str

    def generate(self, rng: random.Random, index: int) -> Row:
        """One decision row: question, options, answer, and optionally state. Provenance is added by the runner."""
        ...

    def selftest(self) -> None:
        """Raise if the labeller computes a wrong answer on known cases."""
        ...


def generate_rows(generator: Generator, n: int, *, seed: int = 0, max_attempts: int = 20) -> tuple[list[Row], dict[str, int]]:
    """``n`` distinct rows from one generator, each with its provenance, and the duplicates it skipped."""
    rng = random.Random(f"{seed}:{generator.name}")
    rows: list[Row] = []
    seen: set[tuple[Any, ...]] = set()
    duplicates = 0
    attempts = 0
    while len(rows) < n and attempts < n * max_attempts:
        index = attempts
        attempts += 1
        row = dict(generator.generate(rng, index))
        row.update(
            id=f"{generator.name}-{seed}-{index}",
            family_id=row.get("family_id") or f"{generator.name}-{seed}-{index}",
            format=generator.name,
            source=f"synth:{generator.name}",
            licence="generated",
            gen_model=row.get("gen_model"),
            label_assigned_by="program",
            rule_version=generator.rule_version,
        )
        key = content_key(row, index)
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        rows.append(row)
    return rows, {"generated": len(rows), "duplicates_skipped": duplicates}


def run_generators(
    generators: Sequence[Generator], *, n_per_generator: int, out_dir: str, name: str, seed: int = 0,
    priors: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Self-test, generate, balance, and freeze; returns the manifest.

    ``priors`` maps a generator name to the label shares to balance it to;
    generators without one keep their natural label mix.
    """
    rows: list[Row] = []
    stats: dict[str, Any] = {}
    for generator in generators:
        generator.selftest()
        made, stats[generator.name] = generate_rows(generator, n_per_generator, seed=seed)
        prior = (priors or {}).get(generator.name)
        if prior:
            made = balance_to_prior(made, prior, seed=seed, where=generator.name)
            stats[generator.name]["after_balance"] = len(made)
        rows += made
    config = {"generators": {g.name: g.rule_version for g in generators}, "n_per_generator": n_per_generator, "seed": seed,
              "priors": priors or {}}
    return freeze(rows, out_dir, name, config=config, stats=stats)
