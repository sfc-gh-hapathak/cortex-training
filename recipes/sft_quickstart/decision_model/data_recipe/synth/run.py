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

"""Generate, dedupe, balance, and freeze rows from program-labelled generators.

::

    python -m recipes.sft_quickstart.decision_model.data_recipe.synth.run \
      out_dir=/tmp/decision-data-recipe/synth name=synth_v1 n=200

``generators=`` picks from the examples (``arithmetic_chain``,
``truth_teller_chain``, ``object_tracking``); write your own against
``synth.base.Generator`` and call ``run_generators`` from Python.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import chz
from recipes.sft_quickstart.decision_model.data_recipe.synth.base import run_generators
from recipes.sft_quickstart.decision_model.data_recipe.synth.generators import ArithmeticChain
from recipes.sft_quickstart.decision_model.data_recipe.synth.generators import ObjectTracking
from recipes.sft_quickstart.decision_model.data_recipe.synth.generators import TruthTellerChain

logger = logging.getLogger(__name__)

EXAMPLES = {g.name: g for g in (ArithmeticChain(), TruthTellerChain(), ObjectTracking())}


@chz.chz
class Config:
    out_dir: str
    name: str
    n: int = 200
    generators: str = "arithmetic_chain,truth_teller_chain,object_tracking"
    seed: int = 0
    # Balance the yes/no generator to 50/50.
    balance_yes_no: bool = True


def main(config: Config) -> dict[str, Any]:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    chosen = [EXAMPLES[name.strip()] for name in config.generators.split(",") if name.strip()]
    priors = {"truth_teller_chain": {"yes": 0.5, "no": 0.5}} if config.balance_yes_no else None
    manifest = run_generators(chosen, n_per_generator=config.n, out_dir=config.out_dir, name=config.name, seed=config.seed, priors=priors)
    logger.info("%s", json.dumps({k: manifest[k] for k in ("name", "rows", "label_shares_by_format", "stage_stats")}))
    return manifest


if __name__ == "__main__":
    chz.nested_entrypoint(main)
