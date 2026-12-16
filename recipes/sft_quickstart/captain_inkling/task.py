"""CaPtain robot-agent SFT data on Inkling 2 Small, for the shared SFT runner.

The rows are CaPtain's JSONL (``sft/data/FORMAT.md`` in a CaPtain checkout): chat turns with camera images and
tool calls, and packed visual-QA rows. Unlike the Qwen example (``../captain/``), which runs CaPtain's own
``RolloutSFTDataset``, this adapter renders each row with Inkling 2's chat template (``recipes/inkling_chat.py``)
and applies FORMAT.md's supervision rules to Inkling's assistant spans:

- each image is the marker ``<|content_image|>`` then ``ceil(H/40) * ceil(W/40)`` pads ``<|unused_200054|>`` (H, W
  the image's own size), and its file's bytes travel in the batch, in order of appearance, for the training job to
  preprocess;
- an assistant turn is supervised from its role token ``<|message_model|>`` through its
  ``<|content_model_end_sampling|>``; ``meta.supervise_turns``, ``meta.turn_index`` and the per-row loss weight
  (``meta.loss_weight``, then ``qa_loss_weight`` for QA sources, then 1.0) pick the turns and weight them as
  CaPtain's trainer does.

A row is refused (``RowRefused``, naming it by its ``id`` or ``row <i>``) when it puts an image in an assistant
message, lists ``images`` that are not its image parts' own paths, or encodes past the job's ``max_seq_len``: no row
is truncated or substituted. ``preflight`` also refuses a step whose packed sequence-parallel call no window width and
row order the job tries keeps each image whole in one window (``sp_layout.refused_calls``), naming the call's rows.
"""

from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from types import ModuleType
from typing import Any

import datasets
from jinja2 import TemplateError
from recipes import inkling_chat
from recipes.sft_quickstart.captain.task import ConstantNormalizedCrossEntropy
from recipes.sft_quickstart.captain.task import encoded_image
from recipes.sft_quickstart.captain.task import import_captain_sft
from recipes.sft_quickstart.captain_inkling import sp_layout
from recipes.sft_quickstart.runner import CausalCrossEntropy
from recipes.utils import RowMedia
from recipes.utils import TrainSequence
from recipes.utils import next_token_loss_mask

logger = logging.getLogger(__name__)

# The job's micro-batch token budget when its training config has no ``mb_spec.max_tokens_per_mb``.
DEFAULT_MAX_TOKENS_PER_MB = 10240

# meta.source values that take qa_loss_weight (FORMAT.md, "Per-row loss weight").
QA_SOURCES = ("qapack", "auxqa", "general")


# What a malformed row raises while it is rendered: bad values, unreadable images, missing keys (no messages), wrong
# types (an image part without a path) and template errors (an unknown role, tool arguments that are not an object).
_ROW_ERRORS = (ValueError, OSError, KeyError, TypeError, AttributeError, TemplateError)


class RowRefused(ValueError):
    """A row the training job would refuse; the message starts with the row's name."""


def load_rows(path: str | Path) -> list[dict]:
    """The JSONL file's rows, one per non-blank line."""
    rows = []
    with Path(path).expanduser().open() as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def row_name(row: dict, index: int) -> str:
    """The row's ``id``, or ``row <index>`` (0-based) when it has none."""
    row_id = row.get("id") if isinstance(row, dict) else None
    return str(row_id) if row_id not in (None, "") else f"row {index}"


def _image_parts(messages: list[dict]) -> list[dict]:
    return [
        part
        for message in messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if inkling_chat.is_image_part(part)
    ]


def assistant_spans(ids: list[int]) -> list[tuple[int, int]]:
    """``[start, end)`` of each assistant turn: its first ``<|message_model|>`` through its ``<|content_model_end_sampling|>``."""
    spans = []
    position = 0
    while position < len(ids):
        if ids[position] == inkling_chat.MESSAGE_MODEL_ID:
            try:
                end = ids.index(inkling_chat.EOS_ID, position)
            except ValueError:
                raise ValueError("an assistant turn has no <|content_model_end_sampling|>") from None
            spans.append((position, end + 1))
            position = end + 1
        else:
            position += 1
    return spans


def supervised_spans(spans: list[tuple[int, int]], meta: dict) -> list[tuple[int, int]]:
    """FORMAT.md's turn selection: ``supervise_turns``, else the last turn when ``turn_index`` is set, else all."""
    if meta.get("supervise_turns") is not None:
        want = sorted({int(turn) for turn in meta["supervise_turns"]})
        if not want or want[0] < 0 or want[-1] >= len(spans):
            raise ValueError(f"supervise_turns {want} vs {len(spans)} assistant turns")
        return [spans[turn] for turn in want]
    if meta.get("turn_index") is not None and spans:
        return spans[-1:]
    return spans


def row_weight(meta: dict, qa_loss_weight: float) -> float:
    """``meta.loss_weight`` if set, else ``qa_loss_weight`` for a QA source, else 1.0."""
    if meta.get("loss_weight") is not None:
        return float(meta["loss_weight"])
    if meta.get("source") in QA_SOURCES:
        return float(qa_loss_weight)
    return 1.0


def image_runs(ids: list[int]) -> list[tuple[int, int]]:
    """``[start, end)`` of each image's pads."""
    runs = []
    position = 0
    while position < len(ids):
        if ids[position] == inkling_chat.IMAGE_PAD_ID and position > 0 and ids[position - 1] == inkling_chat.IMAGE_MARKER_ID:
            end = position
            while end < len(ids) and ids[end] == inkling_chat.IMAGE_PAD_ID:
                end += 1
            runs.append((position, end))
            position = end
        else:
            position += 1
    return runs


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


@dataclass
class CaptainInklingTask:
    data: str
    # Image paths in the rows are relative to this directory; None reads them as given.
    image_root: str | None
    # Inkling 2's tokenizer and chat template: a model id or a directory.
    tokenizer_path: str
    qa_loss_weight: float = 0.5
    # The template's thinking effort, the same for every row.
    reasoning_effort: str = "none"
    # CaPtain's constant normalizer C; None trains on each step's token-weighted mean.
    loss_tokens_per_step: float | None = None
    # The job's sequence-parallel size, data-parallel size (n_gpus // sp_size) and micro-batch token budget
    # (``mb_spec.max_tokens_per_mb``): they decide how a step's rows pack into calls and the window widths the job
    # tries to keep each image in one window.
    sp_size: int = 1
    dp_size: int = 1
    max_tokens_per_mb: int = DEFAULT_MAX_TOKENS_PER_MB
    # A CaPtain checkout, for its text-hint mask (mask_text_hints > 0); not needed otherwise.
    captain_repo: str | None = None
    mask_text_hints: float = 0.0
    mask_seed: int = 0
    name: str = "captain-inkling"
    _rows: list[dict] | None = field(default=None, init=False, repr=False)
    _tokenizer: Any = field(default=None, init=False, repr=False)
    _captain: ModuleType | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.loss_tokens_per_step is not None:
            ConstantNormalizedCrossEntropy(self.loss_tokens_per_step)
        if self.sp_size < 1:
            raise ValueError(f"sp_size must be at least 1, got {self.sp_size}")
        if self.dp_size < 1:
            raise ValueError(f"dp_size must be at least 1, got {self.dp_size}")
        if self.max_tokens_per_mb < 1:
            raise ValueError(f"max_tokens_per_mb must be at least 1, got {self.max_tokens_per_mb}")
        if self.mask_text_hints > 0 and not self.captain_repo:
            raise ValueError("mask_text_hints > 0 uses CaPtain's mask: set captain_repo=")

    def tokenizer(self) -> Any:
        """Inkling 2's tokenizer; the runner pads with its pad id."""
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_path)
        return self._tokenizer

    def step_loss(self) -> Any:
        """CaPtain's constant normalizer when set, else the runner's default."""
        if self.loss_tokens_per_step is None:
            return CausalCrossEntropy()
        return ConstantNormalizedCrossEntropy(self.loss_tokens_per_step)

    def rows(self) -> list[dict]:
        if self._rows is None:
            self._rows = load_rows(self.data)
        return self._rows

    def load_dataset(self, *, n_train: int) -> datasets.Dataset:
        """Row indices in file order, repeated for as many epochs as ``n_train`` rows take."""
        n_rows = len(self.rows())
        return datasets.Dataset.from_dict({"index": [index % n_rows for index in range(n_train)]})

    def row(self, index: int) -> dict:
        """Row ``index`` as it trains, after CaPtain's text-hint mask when ``mask_text_hints`` is set."""
        row = self.rows()[index]
        if self.mask_text_hints > 0:
            if self._captain is None:
                self._captain = import_captain_sft(self.captain_repo)
            row, _ = self._captain.maybe_mask_row(
                row, self.mask_text_hints, random.Random(self.mask_seed * 1_000_003 + index)
            )
        return row

    def image_paths(self, row: dict) -> list[Path]:
        """The row's image files in order of appearance: ``images``, else the image parts' own paths."""
        own = [part.get("image") for part in _image_parts(row["messages"])]
        paths = row.get("images")
        if paths is None:
            paths = own
        elif isinstance(paths, list) and len(paths) == len(own):
            for image, (listed, path) in enumerate(zip(paths, own)):
                if isinstance(path, str) and path and listed != path:
                    raise ValueError(f"images[{image}] is {listed!r} but image part {image} is {path!r}")
        root = Path(self.image_root).expanduser() if self.image_root else None
        out = []
        for image, path in enumerate(paths):
            if not isinstance(path, str) or not path:
                raise ValueError(f"image {image} has no file path")
            path = Path(path)
            out.append(path if root is None or path.is_absolute() else root / path)
        return out

    def encode(self, index: int, *, max_seq_len: int) -> TrainSequence:
        """Row ``index`` as a sequence, or ``RowRefused`` naming it."""
        row = self.rows()[index]
        name = row_name(row, index)
        # Outside the row's error handling: a tokenizer that does not load fails with its own error, not as a row.
        tokenizer = self.tokenizer()
        try:
            return self._encode(self.row(index), tokenizer, max_seq_len=max_seq_len)
        except _ROW_ERRORS as error:
            reason = str(error) if type(error) is ValueError else f"{type(error).__name__}: {error}"
            raise RowRefused(f"{name}: {reason}") from None

    def _encode(self, row: dict, tokenizer: Any, *, max_seq_len: int) -> TrainSequence:
        from PIL import Image

        messages = row["messages"]
        parts = _image_parts(messages)
        paths = self.image_paths(row)
        if len(paths) != len(parts):
            raise ValueError(f"lists {len(paths)} images but its messages have {len(parts)} image parts")
        tiles = []
        for path in paths:
            with Image.open(path) as image:
                width, height = image.size
            tiles.append(inkling_chat.tile_count(width, height))
        ids = inkling_chat.training_ids_with_tiles(
            messages,
            tokenizer,
            tiles,
            tools=row.get("tools") or None,
            reasoning_effort=self.reasoning_effort,
        )
        if len(ids) > max_seq_len:
            raise ValueError(f"encodes to {len(ids)} tokens, more than the job's max_seq_len={max_seq_len}")
        n_assistant = sum(1 for message in messages if message.get("role") == "assistant")
        spans = assistant_spans(ids)
        if len(spans) != n_assistant:
            raise ValueError(f"renders {len(spans)} assistant spans for {n_assistant} assistant messages")
        meta = row.get("meta") or {}
        weight = row_weight(meta, self.qa_loss_weight)
        token_weights = [0.0] * len(ids)
        for start, end in supervised_spans(spans, meta):
            token_weights[start:end] = [weight] * (end - start)
        loss_mask = next_token_loss_mask(token_weights)
        if not any(loss_mask):
            raise ValueError("has no supervised next-token targets")
        media = None
        if paths:
            media = RowMedia(
                kind="image",
                token_id=inkling_chat.IMAGE_PAD_ID,
                items=tuple(encoded_image(path) for path in paths),
            )
        return TrainSequence(input_ids=ids, loss_mask=loss_mask, media=media)

    def preflight(self, *, n_train: int, max_seq_len: int, train_batch_size: int = 1) -> None:
        """Before any job: encode every distinct row the first ``n_train`` rows use, then lay out every distinct step
        of ``train_batch_size`` rows as the job packs it; raise listing the refused rows, else the refused steps."""
        if train_batch_size < self.dp_size:
            raise ValueError(
                f"train_batch_size={train_batch_size} is less than the job's data-parallel size n_gpus // sp_size = "
                f"{self.dp_size}: the job refuses every step; set train_batch_size to at least {self.dp_size}"
            )
        n_rows = min(n_train, len(self.rows()))
        # Load the tokenizer once, before the rows: one that does not load fails here with its own error.
        self.tokenizer()
        failures = []
        # Only each row's length and image spans are kept, not its ids or image bytes.
        layouts: dict[int, tuple[int, tuple[tuple[int, int], ...]]] = {}
        for index in range(n_rows):
            try:
                ids = self.encode(index, max_seq_len=max_seq_len).input_ids
            except RowRefused as error:
                failures.append(str(error))
            else:
                layouts[index] = (len(ids), tuple(image_runs(ids)))
            if (index + 1) % 1000 == 0:
                logger.info("preflight: %d of %d rows encoded", index + 1, n_rows)
        if failures:
            raise RowRefused(f"{len(failures)} of {n_rows} rows would be refused:\n" + "\n".join(failures[:20]))
        steps = self.step_rows(n_train=n_train, train_batch_size=train_batch_size)
        refused = []
        for step, indices in steps:
            lengths = [layouts[index][0] for index in indices]
            spans = [layouts[index][1] for index in indices]
            for call in self.refused_step_calls(lengths, spans):
                names = ", ".join(row_name(self.rows()[indices[position]], indices[position]) for position in call)
                reason = self.straddle_reason(
                    [lengths[position] for position in call], [spans[position] for position in call]
                )
                refused.append(f"step {step} ({names}): {reason}")
        if refused:
            raise RowRefused(
                f"{_plural(len(refused), 'call')} in {_plural(len(steps), 'distinct step')} would be refused:\n"
                + "\n".join(refused[:20])
            )
        logger.info(
            "preflight: all %d rows encode within max_seq_len=%d and %s lay out at sp_size=%d, dp_size=%d, "
            "max_tokens_per_mb=%d",
            n_rows,
            max_seq_len,
            _plural(len(steps), "distinct step"),
            self.sp_size,
            self.dp_size,
            self.max_tokens_per_mb,
        )

    def step_rows(self, *, n_train: int, train_batch_size: int) -> list[tuple[int, list[int]]]:
        """``(step, row indices)`` of each distinct step the runner feeds: file order, repeated, whole steps only."""
        n_rows = len(self.rows())
        steps = []
        seen = set()
        for step in range(n_train // train_batch_size):
            indices = [(step * train_batch_size + offset) % n_rows for offset in range(train_batch_size)]
            if tuple(indices) in seen:
                if (step * train_batch_size) % n_rows == 0:
                    break
                continue
            seen.add(tuple(indices))
            steps.append((step, indices))
        return steps

    def refused_step_calls(self, lengths: list[int], spans: list[tuple[tuple[int, int], ...]]) -> list[list[int]]:
        """The step's packed calls (positions in the step) the job would refuse for an image across windows.

        ``lengths`` are the rows' own token counts (the job packs real tokens, so padding never counts) and ``spans``
        each row's image pads ``[start, end)``.
        """
        return sp_layout.refused_calls(
            lengths, spans, sp_size=self.sp_size, dp_size=self.dp_size, max_tokens_per_mb=self.max_tokens_per_mb
        )

    def straddle_reason(self, lengths: list[int], spans: list[tuple[tuple[int, int], ...]]) -> str:
        """Why a call of rows with these lengths and spans is refused, and what would lay it out."""
        reason = (
            f"no sequence-parallel window width up to max(ceil({sum(lengths)} / sp_size), max_tokens_per_mb // "
            f"sp_size) and no order of its {_plural(len(lengths), 'packed row')} keeps each image's pads in one window "
            f"(sp_size={self.sp_size}, dp_size={self.dp_size}, max_tokens_per_mb={self.max_tokens_per_mb})"
        )
        # A larger budget widens the windows, but it only helps when a window narrower than the whole call fits
        # these rows (it can also pack more rows into the call): name that budget only then.
        total = sum(lengths)
        wide = None
        if total > 1:
            wide = sp_layout.straddle_free_layout(lengths, spans, self.sp_size, self.sp_size * (total - 1))
        if wide is not None and wide[1] > self.max_tokens_per_mb // self.sp_size:
            return (
                f"{reason}; a window of {wide[1]} tokens fits these rows (mb_spec.max_tokens_per_mb >= "
                f"{self.sp_size * wide[1]}, which can also pack more rows into a call), or lower sp_size or change "
                "the rows"
            )
        return f"{reason}; lower sp_size or change the rows"

    def build_sequence(self, row: dict, renderer: Any, *, max_seq_len: int) -> TrainSequence:
        del renderer  # Rendered with the task's own tokenizer (the runner passes None).
        return self.encode(int(row["index"]), max_seq_len=max_seq_len)

    def sample_prompt(self) -> str | None:
        return None
