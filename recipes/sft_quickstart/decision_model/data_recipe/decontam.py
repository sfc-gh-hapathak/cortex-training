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

"""Decontamination against your own evaluation files: exact matches, long-text n-gram overlap, and copied instructions.

Build an :class:`EvalIndex` from the texts of every evaluation set you will
report on (states, questions, and option texts), then drop training rows that
match. The index holds hashes only. No evaluation data ships with this recipe.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

WORD = re.compile(r"\w+")


def normalize(text: str) -> str:
    return " ".join(str(text).lower().split())


def _hash(text: str) -> bytes:
    return hashlib.blake2b(text.encode(), digest_size=8).digest()


def ngrams(text: str, n: int) -> set[bytes]:
    words = WORD.findall(str(text).lower())
    return {_hash(" ".join(words[i : i + n])) for i in range(max(0, len(words) - n + 1))}


@dataclass
class EvalIndex:
    """Hashes of evaluation texts: whole strings (normalized) and word n-grams of the long ones."""

    exact: set[bytes]
    grams: set[bytes]
    instructions: tuple[str, ...] = ()
    n: int = 13
    min_exact_chars: int = 20

    @classmethod
    def build(
        cls, texts: Iterable[str], *, instructions: Sequence[str] = (), n: int = 13, min_exact_chars: int = 20
    ) -> EvalIndex:
        """``texts``: every evaluation string to protect. ``instructions``: evaluation prompt or label-definition
        text that training rows must never copy (matched as a normalized substring)."""
        exact, grams = set(), set()
        for text in texts:
            norm = normalize(text)
            if len(norm) >= min_exact_chars:
                exact.add(_hash(norm))
            grams |= ngrams(norm, n)
        return cls(exact, grams, tuple(normalize(i) for i in instructions if normalize(i)), n, min_exact_chars)

    def reason(self, texts: Sequence[str], *, ngram_threshold: float = 0.5, min_words: int = 50) -> str | None:
        """Why these row texts match the evaluation, or None.

        ``exact``: a text equals an evaluation text. ``ngram``: a long text
        (``min_words`` or more) shares at least ``ngram_threshold`` of its
        n-grams with the evaluation. ``instruction``: a text contains copied
        evaluation instruction text.
        """
        for text in texts:
            norm = normalize(text)
            if len(norm) >= self.min_exact_chars and _hash(norm) in self.exact:
                return "exact"
            if any(instruction in norm for instruction in self.instructions):
                return "instruction"
            if len(WORD.findall(norm)) >= min_words:
                grams = ngrams(norm, self.n)
                if grams and len(grams & self.grams) / len(grams) >= ngram_threshold:
                    return "ngram"
        return None


def row_texts(row: dict[str, Any]) -> list[str]:
    texts = [str(row.get("state") or ""), str(row.get("question") or "")]
    for option in row.get("options") or []:
        texts.append(option if isinstance(option, str) else str(option.get("text") or ""))
    return [t for t in texts if t.strip()]


def decontaminate(
    rows: Iterable[dict[str, Any]], index: EvalIndex, *, ngram_threshold: float = 0.5, min_words: int = 50
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Rows that match nothing in ``index``, and the count dropped for each reason."""
    kept, dropped = [], {"exact": 0, "instruction": 0, "ngram": 0}
    for row in rows:
        why = index.reason(row_texts(row), ngram_threshold=ngram_threshold, min_words=min_words)
        if why:
            dropped[why] += 1
        else:
            kept.append(row)
    return kept, dropped
