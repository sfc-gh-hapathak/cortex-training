"""Tests for ``recipes.inkling_chat``, the Inkling 2 chat codec the recipes share: its ids and tiles, the parts
Geometry3K uses. The ids are checked on the tiny tokenizer in tests/inkling_tokenizer.py, which carries Inkling 2
Small's vendored chat template (tests/fixtures/chat_templates/inkling-2-small.jinja)."""

from __future__ import annotations

import io
import math

import pytest

pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

from recipes import inkling_chat as ic  # noqa: E402
from tests.inkling_tokenizer import vendored_inkling_tokenizer  # noqa: E402

PAD = "<|unused_200054|>"
SIZES = [(1, 1), (39, 41), (40, 40), (41, 39), (80, 81), (640, 480)]


@pytest.fixture(scope="module")
def tok():
    return vendored_inkling_tokenizer()


def _png(width: int, height: int, colour=(10, 20, 30)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), colour).save(buffer, format="PNG")
    return buffer.getvalue()


def test_ids(tok):
    assert (ic.IMAGE_MARKER_ID, ic.IMAGE_PAD_ID, ic.EOS_ID, ic.TILE) == (200005, 200054, 200006, 40)
    assert tok.convert_tokens_to_ids(["<|content_image|>", PAD, "<|content_model_end_sampling|>"]) == [
        ic.IMAGE_MARKER_ID,
        ic.IMAGE_PAD_ID,
        ic.EOS_ID,
    ]


@pytest.mark.parametrize("width,height", SIZES)
def test_tiles(width, height):
    assert ic.tiles(_png(width, height)) == math.ceil(height / 40) * math.ceil(width / 40)
