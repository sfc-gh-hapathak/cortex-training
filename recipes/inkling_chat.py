# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Inkling 2's chat codec, shared by the recipes: its token ids and the image token count.

Inkling 2 expands an image the way Hugging Face's ``Inkling2Processor`` does: the marker ``<|content_image|>`` then
one ``<|unused_200054|>`` per 40x40 tile.
"""

from __future__ import annotations

import math
import struct

IMAGE_MARKER_ID = 200005  # <|content_image|>
IMAGE_PAD_ID = 200054  # <|unused_200054|>
EOS_ID = 200006  # <|content_model_end_sampling|>
TILE = 40

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _png_size(png: bytes) -> tuple[int, int]:
    """``(width, height)`` from the PNG's IHDR chunk."""
    if len(png) < 24 or png[:8] != _PNG_SIGNATURE or png[12:16] != b"IHDR":
        raise ValueError("not a PNG image")
    width, height = struct.unpack(">II", png[16:24])
    return width, height


def tiles(png: bytes) -> int:
    """The image's 40x40 tile count, ``ceil(H/40) * ceil(W/40)``: its number of image tokens."""
    width, height = _png_size(png)
    return math.ceil(height / TILE) * math.ceil(width / TILE)
