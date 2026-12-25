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

"""Open-weight models on Cortex Training sampling endpoints: start, budget, generate, and always cancel.

:func:`endpoints` starts the endpoints a step needs, the scarce one first,
yields their job ids, and cancels every endpoint it started when the step ends
or fails, so none sits idle. :class:`Budget` stops a step that runs past its
GPU-hour or token allowance, counted from when each endpoint is created (time
spent pending counts too). Only open-weight models with a permissive licence
(see ``intake.GeneratorPolicy``) can be started.
"""

from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import Iterator
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from recipes.sft_quickstart.decision_model.data_recipe.intake import GeneratorPolicy

logger = logging.getLogger(__name__)

# End-of-reasoning markers: text after the last one is the answer.
FINAL_MARKERS = ("</think>", "<|channel|>final<|message|>", "assistantfinal")
SPECIAL_TOKENS = ("<|return|>", "<|end|>", "<|im_end|>", "<|endoftext|>")


class BudgetExceeded(RuntimeError):
    pass


@dataclass(frozen=True)
class EndpointSpec:
    """One model to serve. ``model``, ``context``, ``hardware`` and ``lora`` pick the catalog inference file."""

    name: str
    model: str
    context: str = "standard"
    hardware: str = "h200"
    lora: bool = False
    job_config: str | None = None
    max_seq_len: int | None = None
    # Start this one first and wait until it's placed before starting the rest (capacity for it is scarce).
    scarce: bool = False
    renderer_name: str | None = None
    # Reasoning models spend tokens thinking before they answer: budget max_tokens for the thinking too.
    reasoning: bool = False
    max_tokens: int = 16
    # Count a vote only if the completion reached its final answer; defaults to ``reasoning``. Turn it off for a
    # low-effort reasoning renderer whose short answers you have checked parse correctly without the marker.
    require_final: bool | None = None
    # Seed this judge's option shuffle as another judge's name, so two judges (say a base model and its fine-tune) see
    # the same order and their difference isn't shuffle noise.
    shuffle_as: str | None = None
    # The model family, for the no-self-judging check; by default the organization part of the model name.
    family: str | None = None

    @property
    def needs_final(self) -> bool:
        return self.reasoning if self.require_final is None else self.require_final

    @property
    def model_family(self) -> str:
        return (self.family or self.model.split("/", 1)[0]).lower()

    def body(self) -> dict[str, Any]:
        from recipes.inference.endpoint import inference_endpoint_body

        body, _ = inference_endpoint_body(
            model=self.model, context=self.context, hardware=self.hardware, lora=self.lora,
            job_config=self.job_config, max_seq_len=self.max_seq_len,
        )
        return body


def endpoint_gpus(body: dict[str, Any]) -> int:
    return sum(int((sub.get("inference_config") or {}).get("n_gpus") or 0) for sub in body.get("sub_job_configs") or ())


class Budget:
    """A GPU-hour and token allowance for one step. ``check()`` raises :class:`BudgetExceeded` once either is spent."""

    def __init__(self, *, max_gpu_hours: float | None = None, max_tokens: int | None = None, clock=time.monotonic):
        self.max_gpu_hours, self.max_tokens, self.clock = max_gpu_hours, max_tokens, clock
        self.tokens = 0
        self._running: dict[str, tuple[int, float]] = {}
        self._spent_gpu_hours = 0.0

    def start(self, job_id: str, gpus: int) -> None:
        self._running[job_id] = (gpus, self.clock())

    def stop(self, job_id: str) -> None:
        gpus, since = self._running.pop(job_id, (0, self.clock()))
        self._spent_gpu_hours += gpus * (self.clock() - since) / 3600

    def gpu_hours(self) -> float:
        now = self.clock()
        return self._spent_gpu_hours + sum(g * (now - t) / 3600 for g, t in self._running.values())

    def charge(self, tokens: int) -> None:
        self.tokens += tokens

    def check(self) -> None:
        if self.max_gpu_hours is not None and self.gpu_hours() > self.max_gpu_hours:
            raise BudgetExceeded(f"{self.gpu_hours():.2f} GPU-hours spent of {self.max_gpu_hours}")
        if self.max_tokens is not None and self.tokens > self.max_tokens:
            raise BudgetExceeded(f"{self.tokens} tokens spent of {self.max_tokens}")


def check_models(specs: Sequence[EndpointSpec], policy: GeneratorPolicy | None = None) -> None:
    """Raise unless every model is an open-weight model whose licence the policy allows."""
    policy = policy or GeneratorPolicy()
    refused = [s.model for s in specs if not policy.allows(s.model)]
    if refused:
        raise ValueError(f"models not allowed by the licence policy (permissively licensed open-weight models only): {refused}")


@contextlib.contextmanager
def endpoints(client: Any, specs: Sequence[EndpointSpec], *, budget: Budget | None = None,
              policy: GeneratorPolicy | None = None) -> Iterator[dict[str, str]]:
    """Start ``specs`` (scarce ones first, each placed before the rest start), yield ``{name: job_id}``, cancel all on exit."""
    check_models(specs, policy)
    ordered = sorted(specs, key=lambda s: not s.scarce)
    started: dict[str, str] = {}
    gpus: dict[str, int] = {}

    def start(spec: EndpointSpec) -> str:
        body = spec.body()
        job_id = client.create_job_from_body(body)["job_id"]
        started[spec.name] = job_id
        gpus[job_id] = endpoint_gpus(body)
        if budget:
            budget.start(job_id, gpus[job_id])  # from creation: pending time counts, which errs on the safe side
        logger.info("started %s (%s) as job %s", spec.name, spec.model, job_id)
        return job_id

    try:
        for spec in [s for s in ordered if s.scarce]:
            client.wait_for_job(start(spec))
        rest = [start(s) for s in ordered if not s.scarce]
        for job_id in rest:
            client.wait_for_job(job_id)
        yield dict(started)
    finally:
        for name, job_id in started.items():
            if budget:
                budget.stop(job_id)
            try:
                client.cancel_job(job_id)
                logger.info("cancelled %s (job %s)", name, job_id)
            except Exception:  # noqa: BLE001 - cancel the others even if one fails
                logger.exception("failed to cancel %s (job %s); cancel it by hand", name, job_id)


def final_text(completion: str) -> str:
    """The answer part of a completion: the text after the last end-of-reasoning marker, without special tokens."""
    text = completion
    for marker in FINAL_MARKERS:
        if marker in text:
            text = text.rsplit(marker, 1)[1]
            break
    for token in SPECIAL_TOKENS:
        text = text.replace(token, "")
    return text.strip()


def has_final(completion: str) -> bool:
    """Whether a reasoning completion reached its answer, instead of stopping at ``max_tokens`` mid-thought."""
    return any(marker in completion for marker in FINAL_MARKERS)


@dataclass(frozen=True)
class Completion:
    text: str
    answer: str
    truncated: bool
    tokens: int


def generate(client: Any, job_id: str, renderer: Any, conversations: Sequence[list[dict[str, str]]], *, max_tokens: int,
             temperature: float = 0.0, top_p: float = 1.0, reasoning: bool = False, budget: Budget | None = None,
             batch: int = 64) -> list[Completion]:
    """One completion per conversation. A reasoning completion without a final answer is marked ``truncated``."""
    from recipes.inference.prompts import completion_text
    from recipes.utils import generate_results
    from recipes.utils import stop_params_for

    prompts = [[int(t) for t in renderer.build_generation_prompt(list(c)).to_ints()] for c in conversations]
    params = {"max_tokens": max_tokens, "temperature": temperature, "top_p": top_p,
              **stop_params_for(renderer.get_stop_sequences())}
    out: list[Completion] = []
    for start in range(0, len(prompts), batch):
        if budget:
            budget.check()
        chunk = prompts[start : start + batch]
        for prompt, result in zip(chunk, generate_results(client, job_id, chunk, params, batch)):
            text = completion_text(result)
            n_out = len(result.get("token_ids") or ()) if isinstance(result, dict) else 0
            length_stop = isinstance(result, dict) and result.get("finish_reason") == "length"
            truncated = length_stop or (reasoning and not has_final(text))
            if budget:
                budget.charge(len(prompt) + n_out)
            out.append(Completion(text=text, answer=final_text(text), truncated=truncated, tokens=len(prompt) + n_out))
    return out
