# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""CaPtain's SFT rows on Inkling 2 Small: ids, image pads and media, the loss mask, the job, and refused rows.

Rows render with Inkling 2 Small's vendored chat template (tests/fixtures/chat_templates/inkling-2-small.jinja, the
one the other Inkling tests use) and a reduced copy of its tokenizer in tests/fixtures/inkling-2-small-tokenizer (from
thinkingmachines/Inkling-2-Small-MXFP8): the real special tokens and ids, and only the vocabulary these rows use, so
they encode to the real ids. Its make_tokenizer.py writes it from the real tokenizer, with the real
tokenizer's ids for these rows in expected_ids.json; set INKLING_TOKENIZER_PATH to the real tokenizer's directory to
check them against it here too.
"""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path

import pytest

for _module in ("chz", "datasets", "jinja2", "PIL", "transformers"):
    pytest.importorskip(_module)
import torch  # noqa: E402

from recipes import inkling_chat  # noqa: E402
from recipes.sft_quickstart.captain_inkling import sp_layout  # noqa: E402
from recipes.sft_quickstart.captain_inkling import task as inkling_task  # noqa: E402
from recipes.sft_quickstart.captain_inkling import train as inkling_train  # noqa: E402
from recipes.sft_quickstart.captain_inkling.task import CaptainInklingTask  # noqa: E402
from recipes.sft_quickstart.captain_inkling.task import RowRefused  # noqa: E402
from recipes.sft_quickstart.runner import CausalCrossEntropy  # noqa: E402
from recipes.sft_quickstart.runner import collate_sequences  # noqa: E402
from recipes.sft_quickstart.runner import job_body  # noqa: E402
from tests.inkling_tokenizer import INKLING_TEMPLATE  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"
TOKENIZER = FIXTURES / "inkling-2-small-tokenizer"
MODEL, END, PAD, MARKER = 200001, 200006, 200054, 200005
INKLING_TOKENIZER_ENV = "INKLING_TOKENIZER_PATH"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "python",
            "description": "Run a cell.",
            "parameters": {"type": "object", "properties": {"input": {"type": "string"}}},
        },
    }
]


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    # The fixture has no template of its own: it takes the vendored one the other Inkling tests use.
    assert tokenizer.chat_template is None
    tokenizer.chat_template = INKLING_TEMPLATE.read_text()
    return tokenizer


def _image(root: Path, name: str, size: tuple[int, int], fmt: str) -> bytes:
    from PIL import Image

    path = root / "images" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (10, 120, 200)).save(path, format=fmt)
    return path.read_bytes()


def _agent_row(**meta) -> dict:
    return {
        "id": "ep#req-002",
        "images": ["images/head.png", "images/wrist.jpg"],
        "tools": TOOLS,
        "messages": [
            {"role": "system", "content": "You control a robot."},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": "images/head.png"},
                    {"type": "text", "text": "Read TASK.md."},
                ],
            },
            {
                "role": "assistant",
                "content": "Looking.",
                "reasoning_content": "The cup is left.",
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "python", "arguments": {"input": "look()"}}}
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": [{"type": "image", "image": "images/wrist.jpg"}, {"type": "text", "text": "Cell 1 done"}],
            },
            {"role": "assistant", "content": "Done."},
        ],
        "meta": meta,
    }


def _qa_row(row_id="qa#0", **meta) -> dict:
    return {
        "id": row_id,
        "messages": [
            {"role": "user", "content": "Q1?"},
            {"role": "assistant", "content": "A1."},
            {"role": "user", "content": "Q2?"},
            {"role": "assistant", "content": "A2."},
        ],
        "meta": {"source": "qapack", **meta},
    }


def _task(tmp_path, tokenizer, rows, **settings) -> CaptainInklingTask:
    data = tmp_path / "rows.jsonl"
    data.write_text("".join(json.dumps(row) + "\n" for row in rows))
    task = CaptainInklingTask(data=str(data), image_root=str(tmp_path), tokenizer_path=str(TOKENIZER), **settings)
    task._tokenizer = tokenizer
    return task


@pytest.fixture
def images(tmp_path):
    # head.png is 100 wide, 50 high: 2 x 3 tiles; wrist.jpg is 81 wide, 40 high: 1 x 3 tiles.
    return [_image(tmp_path, "head.png", (100, 50), "PNG"), _image(tmp_path, "wrist.jpg", (81, 40), "JPEG")]


def _expected_ids(tokenizer, row, tiles, reasoning_effort="none") -> list[int]:
    text = tokenizer.apply_chat_template(
        row["messages"], tools=row.get("tools"), tokenize=False, reasoning_effort=reasoning_effort
    )
    ids = tokenizer.encode(text, add_special_tokens=False)
    out, seen = [], 0
    for position, token in enumerate(ids):
        if token == PAD and ids[position - 1] == MARKER:
            out.extend([PAD] * tiles[seen])
            seen += 1
        else:
            out.append(token)
    assert seen == len(tiles)
    return out


def _spans(ids):
    starts = [i for i, token in enumerate(ids) if token == MODEL and (i == 0 or ids[i - 1] in (END, 200010))]
    spans, position = [], 0
    for start in starts:
        if start < position:
            continue
        end = ids.index(END, start) + 1
        spans.append((start, end))
        position = end
    return spans


def _template_ids(tokenizer, row, reasoning_effort) -> list[int]:
    text = tokenizer.apply_chat_template(
        row["messages"], tools=row.get("tools"), tokenize=False, reasoning_effort=reasoning_effort
    )
    return tokenizer.encode(text, add_special_tokens=False)


class TestTokenizerFixture:
    def test_it_is_small(self):
        assert sum(path.stat().st_size for path in TOKENIZER.iterdir() if path.is_file()) < 100_000

    def test_special_tokens_have_inkling_2s_ids(self, tokenizer):
        assert tokenizer.pad_token_id == 199999
        assert tokenizer.eos_token_id == END == inkling_chat.EOS_ID
        assert tokenizer.convert_tokens_to_ids(
            ["<|message_model|>", "<|content_image|>", "<|unused_200054|>", "<|message_user|>", "<|end_message|>"]
        ) == [MODEL, MARKER, PAD, 200000, 200010]
        assert (MODEL, MARKER, PAD) == (inkling_chat.MESSAGE_MODEL_ID, inkling_chat.IMAGE_MARKER_ID, inkling_chat.IMAGE_PAD_ID)

    @pytest.mark.parametrize("effort", ["none", "high"])
    @pytest.mark.parametrize("name", ["agent", "qa"])
    def test_test_rows_encode_to_the_real_tokenizers_ids(self, tokenizer, name, effort):
        expected = json.loads((TOKENIZER / "expected_ids.json").read_text())[f"{name}/{effort}"]
        row = _agent_row() if name == "agent" else _qa_row()
        assert _template_ids(tokenizer, row, effort) == expected

    @pytest.mark.parametrize("effort", ["none", "high"])
    @pytest.mark.parametrize("name", ["agent", "qa"])
    def test_expected_ids_are_the_real_tokenizers(self, name, effort):
        path = os.environ.get(INKLING_TOKENIZER_ENV)
        if not path:
            pytest.skip(f"{INKLING_TOKENIZER_ENV} is not set to the Inkling 2 Small tokenizer's directory")
        from transformers import AutoTokenizer

        real = AutoTokenizer.from_pretrained(path)
        expected = json.loads((TOKENIZER / "expected_ids.json").read_text())[f"{name}/{effort}"]
        row = _agent_row() if name == "agent" else _qa_row()
        assert _template_ids(real, row, effort) == expected


class TestRows:
    def test_ids_are_the_template_with_one_pad_per_tile_png_and_jpeg(self, tmp_path, tokenizer, images):
        row = _agent_row()
        sequence = _task(tmp_path, tokenizer, [row]).encode(0, max_seq_len=65536)
        assert sequence.input_ids == _expected_ids(tokenizer, row, [6, 3])
        # The real tokenizer's ids, with the two images' pads expanded.
        real = json.loads((TOKENIZER / "expected_ids.json").read_text())["agent/none"]
        marker = [i for i, token in enumerate(real) if token == MARKER]
        assert len(marker) == 2 and all(real[i + 1] == PAD for i in marker)
        expanded = real[: marker[0] + 1] + [PAD] * 6 + real[marker[0] + 2 : marker[1] + 1] + [PAD] * 3 + real[marker[1] + 2 :]
        assert sequence.input_ids == expanded
        runs = inkling_task.image_runs(sequence.input_ids)
        assert [end - start for start, end in runs] == [
            math.ceil(50 / 40) * math.ceil(100 / 40),
            math.ceil(40 / 40) * math.ceil(81 / 40),
        ]
        assert all(sequence.input_ids[start - 1] == MARKER for start, _ in runs)
        assert sequence.input_ids.count(PAD) == 9

    def test_images_travel_as_their_file_bytes_in_order(self, tmp_path, tokenizer, images):
        sequence = _task(tmp_path, tokenizer, [_agent_row()]).encode(0, max_seq_len=65536)
        assert sequence.media.kind == "image" and sequence.media.token_id == PAD
        assert sequence.media.items == tuple(images)
        assert sequence.media.preprocessing == "server"

    def test_token_types_are_one_exactly_on_the_pads_and_padding_is_unsupervised(self, tmp_path, tokenizer, images):
        task = _task(tmp_path, tokenizer, [_agent_row(), _qa_row()])
        sequences = [task.encode(0, max_seq_len=65536), task.encode(1, max_seq_len=65536)]
        kwargs, context = collate_sequences(sequences, pad_token_id=tokenizer.pad_token_id, max_seq_len=65536)
        ids = kwargs["input_ids"]
        assert torch.equal(kwargs["mm_token_type_ids"], (ids == PAD).long())
        assert int(kwargs["mm_token_type_ids"].sum()) == 9
        assert kwargs["image_row_ids"].tolist() == [0, 0]
        assert [bytes(item.numpy().tobytes()) for item in kwargs["image_bytes"]] == images
        short = len(sequences[1].input_ids)
        assert ids[1, short:].eq(tokenizer.pad_token_id).all()
        assert context["loss_mask"][1, short - 1 :].eq(0).all()

    def test_one_thinking_effort_for_every_row(self, tmp_path, tokenizer, images):
        rows = [_agent_row(), _qa_row()]
        task = _task(tmp_path, tokenizer, rows, reasoning_effort="high")
        assert task.encode(1, max_seq_len=65536).input_ids == _expected_ids(tokenizer, rows[1], [], "high")
        assert task.encode(0, max_seq_len=65536).input_ids == _expected_ids(tokenizer, rows[0], [6, 3], "high")
        assert task.encode(1, max_seq_len=65536).input_ids != _qa_task_ids(tmp_path, tokenizer, rows[1])

    def test_image_paths_fall_back_to_the_parts(self, tmp_path, tokenizer, images):
        row = _agent_row()
        del row["images"]
        assert _task(tmp_path, tokenizer, [row]).encode(0, max_seq_len=65536).media.items == tuple(images)

    def test_a_text_row_has_no_media(self, tmp_path, tokenizer):
        assert _task(tmp_path, tokenizer, [_qa_row()]).encode(0, max_seq_len=65536).media is None


def _qa_task_ids(tmp_path, tokenizer, row):
    return _expected_ids(tokenizer, row, [])


def _fitting_window(ids, sp_size, max_tokens_per_mb=inkling_task.DEFAULT_MAX_TOKENS_PER_MB):
    """The narrowest window the job takes for a call that holds this row alone, or None when it refuses the call."""
    if sp_size <= 1:
        return len(ids)
    layout = sp_layout.straddle_free_layout(
        [len(ids)], [tuple(inkling_task.image_runs(ids))], sp_size, max_tokens_per_mb
    )
    return None if layout is None else layout[1]


def _weights(sequence) -> list[float]:
    """The per-token weights the loss mask shifts: weights[i + 1] = loss_mask[i]."""
    return [0.0] + sequence.loss_mask[:-1]


class TestLossMask:
    def _encode(self, tmp_path, tokenizer, row, **settings):
        sequence = _task(tmp_path, tokenizer, [row], **settings).encode(0, max_seq_len=65536)
        return sequence, _spans(sequence.input_ids)

    def test_every_turn_from_its_role_token_through_its_end_shifted(self, tmp_path, tokenizer, images):
        sequence, spans = self._encode(tmp_path, tokenizer, _agent_row())
        assert len(spans) == 2
        expected = [0.0] * len(sequence.input_ids)
        for start, end in spans:
            expected[start:end] = [1.0] * (end - start)
            assert sequence.input_ids[start] == MODEL and sequence.input_ids[end - 1] == END
        assert sequence.loss_mask == expected[1:] + [0.0]
        assert sequence.loss_mask[-1] == 0.0

    def test_turn_index_supervises_only_the_last_turn(self, tmp_path, tokenizer, images):
        sequence, spans = self._encode(tmp_path, tokenizer, _agent_row(turn_index=1))
        weights = _weights(sequence)
        (first_start, first_end), (last_start, last_end) = spans
        assert set(weights[first_start:first_end]) == {0.0}
        assert set(weights[last_start:last_end]) == {1.0}
        assert sum(weights) == last_end - last_start

    def test_supervise_turns_picks_exactly_those_turns(self, tmp_path, tokenizer):
        sequence, spans = self._encode(tmp_path, tokenizer, _qa_row(supervise_turns=[0], turn_index=1, loss_weight=1.0))
        weights = _weights(sequence)
        assert set(weights[spans[0][0] : spans[0][1]]) == {1.0}
        assert set(weights[spans[1][0] : spans[1][1]]) == {0.0}

    def test_qa_rows_take_qa_loss_weight(self, tmp_path, tokenizer):
        sequence, spans = self._encode(tmp_path, tokenizer, _qa_row(), qa_loss_weight=0.25)
        weights = _weights(sequence)
        assert {weights[i] for start, end in spans for i in range(start, end)} == {0.25}
        assert sum(weights) == pytest.approx(0.25 * sum(end - start for start, end in spans))

    def test_loss_weight_comes_before_qa_loss_weight(self, tmp_path, tokenizer, images):
        qa, spans = self._encode(tmp_path, tokenizer, _qa_row(loss_weight=2.0), qa_loss_weight=0.25)
        assert {_weights(qa)[i] for start, end in spans for i in range(start, end)} == {2.0}
        agent, spans = self._encode(tmp_path, tokenizer, _agent_row(source="agent"), qa_loss_weight=0.25)
        assert {_weights(agent)[i] for start, end in spans for i in range(start, end)} == {1.0}

    def test_bad_supervise_turns_are_refused(self, tmp_path, tokenizer):
        with pytest.raises(RowRefused, match=r"^qa#0: supervise_turns \[2\] vs 2"):
            self._encode(tmp_path, tokenizer, _qa_row(supervise_turns=[2]))

    def test_a_constant_normalizer_is_the_captain_loss(self, tmp_path, tokenizer):
        assert isinstance(_task(tmp_path, tokenizer, [_qa_row()]).step_loss(), CausalCrossEntropy)
        loss = _task(tmp_path, tokenizer, [_qa_row()], loss_tokens_per_step=100.0).step_loss()
        assert loss.processing()["loss_fn"] == "weighted_cross_entropy"


class TestRefusals:
    def test_an_image_in_an_assistant_message_is_refused_by_name(self, tmp_path, tokenizer, images):
        row = _agent_row()
        row["messages"][2]["content"] = [{"type": "image", "image": "images/head.png"}]
        row["images"] = ["images/head.png", "images/head.png", "images/wrist.jpg"]
        task = _task(tmp_path, tokenizer, [row])
        with pytest.raises(RowRefused, match=r"^ep#req-002: .*assistant"):
            task.encode(0, max_seq_len=65536)

    def test_a_row_longer_than_the_context_is_refused(self, tmp_path, tokenizer, images):
        task = _task(tmp_path, tokenizer, [_agent_row()])
        n = len(task.encode(0, max_seq_len=65536).input_ids)
        task.encode(0, max_seq_len=n)
        with pytest.raises(RowRefused, match=rf"^ep#req-002: encodes to {n} tokens.*max_seq_len={n - 1}"):
            task.encode(0, max_seq_len=n - 1)

    def test_a_row_no_window_width_fits_is_refused_by_name(self, tmp_path, tokenizer, images):
        ids = _task(tmp_path, tokenizer, [_agent_row()]).encode(0, max_seq_len=65536).input_ids
        # The sp sizes whose narrowest window cuts an image (a budget of one token tries only that width).
        cutting = next(sp for sp in range(2, len(ids)) if _fitting_window(ids, sp, 1) is None)
        clean = next(sp for sp in range(2, len(ids)) if _fitting_window(ids, sp, 1) is not None)
        _task(tmp_path, tokenizer, [_agent_row()], sp_size=clean, max_tokens_per_mb=1).preflight(
            n_train=1, max_seq_len=65536
        )
        task = _task(tmp_path, tokenizer, [_agent_row()], sp_size=cutting, max_tokens_per_mb=1)
        # encode leaves the window rule to the step: only preflight knows which rows share a call.
        task.encode(0, max_seq_len=65536)
        with pytest.raises(RowRefused) as error:
            task.preflight(n_train=1, max_seq_len=65536)
        lines = str(error.value).splitlines()
        assert lines[0] == "1 call in 1 distinct step would be refused:"
        assert lines[1].startswith("step 0 (ep#req-002): no sequence-parallel window width up to max(ceil(")
        assert f"(sp_size={cutting}, dp_size=1, max_tokens_per_mb=1); a window of " in lines[1]
        width = _fitting_window(ids, cutting)
        assert f"a window of {width} tokens fits these rows (mb_spec.max_tokens_per_mb >= {cutting * width}" in lines[1]
        # The default budget lets the job widen the windows until the images fit.
        _task(tmp_path, tokenizer, [_agent_row()], sp_size=cutting).preflight(n_train=1, max_seq_len=65536)

    def test_the_advice_names_a_budget_only_when_a_wider_window_would_fit(self, tmp_path, tokenizer):
        task = _task(tmp_path, tokenizer, [_qa_row()], sp_size=2, max_tokens_per_mb=4)
        # Six tokens, pads at 2-5: windows of 3 and 4 cut them, 5 holds them, and 5 is past 4 // 2.
        assert "a window of 5 tokens fits these rows (mb_spec.max_tokens_per_mb >= 10," in task.straddle_reason(
            [6], [((2, 5),)]
        )
        # Four tokens, pads at 1-4: only a window holding the whole call fits, so no budget is named.
        reason = task.straddle_reason([4], [((1, 4),)])
        assert "max_tokens_per_mb >=" not in reason and reason.endswith("; lower sp_size or change the rows")
        assert "of its 1 packed row keeps" in reason
        assert "of its 2 packed rows keeps" in task.straddle_reason([2, 4], [(), ((1, 4),)])

    def test_preflight_refuses_fewer_rows_a_step_than_data_parallel_shards(self, tmp_path, tokenizer):
        task = _task(tmp_path, tokenizer, [_qa_row()], sp_size=8, dp_size=4)
        with pytest.raises(ValueError, match=r"train_batch_size=2 is less than .* n_gpus // sp_size = 4: the job"):
            task.preflight(n_train=8, max_seq_len=65536, train_batch_size=2)
        task.preflight(n_train=8, max_seq_len=65536, train_batch_size=4)

    def test_preflight_lays_out_steps_from_each_rows_own_length_and_spans(self, tmp_path, tokenizer, images, monkeypatch):
        rows = [_qa_row(), _agent_row()]
        task = _task(tmp_path, tokenizer, rows, sp_size=8)
        ids = [task.encode(index, max_seq_len=65536).input_ids for index in range(2)]
        seen = []

        def refused_calls(lengths, spans, **settings):
            seen.append((lengths, spans, settings))
            return []

        monkeypatch.setattr(inkling_task.sp_layout, "refused_calls", refused_calls)
        task.preflight(n_train=2, max_seq_len=65536, train_batch_size=2)
        # No padding: the QA row's length is its own, not the agent row's; only lengths and spans reach the layout.
        ((lengths, spans, settings),) = seen
        assert lengths == [len(ids[0]), len(ids[1])]
        assert spans == [(), tuple(inkling_task.image_runs(ids[1]))]
        assert settings == {"sp_size": 8, "dp_size": 1, "max_tokens_per_mb": 10240}

    def test_one_row_per_call_is_the_per_row_rule(self, tmp_path, tokenizer, images):
        ids = _task(tmp_path, tokenizer, [_agent_row()]).encode(0, max_seq_len=65536).input_ids
        spans = [tuple(inkling_task.image_runs(ids))]
        for budget in (1, len(ids), inkling_task.DEFAULT_MAX_TOKENS_PER_MB):
            for sp in range(2, 40):
                task = _task(tmp_path, tokenizer, [_agent_row()], sp_size=sp, max_tokens_per_mb=budget)
                per_row = _fitting_window(ids, sp, budget) is None
                assert bool(task.refused_step_calls([len(ids)], spans)) == per_row, (budget, sp)

    def test_rows_that_fit_alone_can_be_refused_packed(self):
        # Rows of 2, 3 and 8 tokens pack into one call of 13 under a budget of 15. Alone, each fits (the 8-token
        # row's image at 4-6 sits in a window of 2), but packed at sp_size 4 the only width is ceil(13 / 4) = 4, and
        # no order of the three keeps all three images inside windows of 4.
        lengths, spans = [2, 3, 8], [((0, 2),), ((0, 3),), ((4, 6),)]
        for length, row_spans in zip(lengths, spans):
            assert sp_layout.straddle_free_layout([length], [row_spans], 4, 15) is not None
        assert sp_layout.step_calls(lengths, 1, 15) == [[0, 1, 2]]
        assert sp_layout.refused_calls(lengths, spans, sp_size=4, dp_size=1, max_tokens_per_mb=15) == [[0, 1, 2]]
        # Under a budget of 12 they do not all pack together, and each call fits.
        assert sp_layout.refused_calls(lengths, spans, sp_size=4, dp_size=1, max_tokens_per_mb=12) == []

    def test_a_row_refused_alone_can_fit_packed(self):
        # Alone, the 4-token row's pads at 1-4 need a window of 3 that cuts them; packed after the 2-token row at
        # sp_size 2 under a budget of 6, the call's window of 3 holds them at 3-6.
        lengths, spans = [2, 4], [((1, 2),), ((1, 4),)]
        assert sp_layout.straddle_free_layout([4], [((1, 4),)], 2, 6) is None
        assert sp_layout.refused_calls(lengths, spans, sp_size=2, dp_size=1, max_tokens_per_mb=6) == []
        assert sp_layout.straddle_free_layout(lengths, spans, 2, 6) == ([0, 1], 3)
        # The search tries other orders: given the long row first, it finds the short row first.
        assert sp_layout.straddle_free_layout(lengths[::-1], spans[::-1], 2, 6) == ([1, 0], 3)
        # One data-parallel shard per row puts each row in its own call, where the long row is refused.
        assert sp_layout.refused_calls(lengths, spans, sp_size=2, dp_size=2, max_tokens_per_mb=6) == [[1]]

    def test_the_job_groups_and_splits_rows_as_it_plans_calls(self):
        assert sp_layout.token_budget_groups([5, 3, 4, 2], 7) == [[0, 3], [1, 2]]
        assert sp_layout.token_budget_groups([8, 1], 7) == [[0], [1]]
        # Balanced on length squared: 9 and 1 on one shard, 5 and 5 on the other.
        assert sp_layout.assign_row_lpt([81, 25, 25, 1], 2) == [[0, 3], [1, 2]]
        assert sp_layout.split_groups_to_count([[0, 1, 2]], [3, 5, 1], 2) == [[0, 2], [1]]
        # The other shard needs two calls, so this one splits its group to two.
        assert sp_layout.step_calls([9, 6, 1, 1], 2, 9) == [[0], [3], [1], [2]]

    def test_preflight_lays_out_each_step_in_feed_order(self, tmp_path, tokenizer):
        task = _task(tmp_path, tokenizer, [_qa_row(row_id=f"qa#{i}") for i in range(3)])
        # Steps of 2 over 3 rows: (0, 1), (2, 0), (1, 2), then the cycle repeats.
        assert task.step_rows(n_train=20, train_batch_size=2) == [(0, [0, 1]), (1, [2, 0]), (2, [1, 2])]
        assert task.step_rows(n_train=3, train_batch_size=2) == [(0, [0, 1])]

    def test_a_short_row_that_crosses_at_the_narrowest_window_fits_a_wider_one(self):
        # Sixteen tokens over sp_size 8: windows of 2 cut the pads at 1 and 2, a window of 3 keeps them whole.
        ids = [MARKER, PAD, PAD] + [1] * 13
        assert _fitting_window(ids, 8) == 3
        assert _fitting_window(ids, 8, max_tokens_per_mb=10240) == 3
        # A budget of 16 tokens stops at 16 // 8 = 2 tokens a window: no width fits.
        assert _fitting_window(ids, 8, max_tokens_per_mb=16) is None
        assert _fitting_window(ids, 8, max_tokens_per_mb=24) == 3

    def test_window_widths_start_at_the_longest_image(self):
        # Pads at 1 to 4 are longer than ceil(8 / 4) = 2: the job starts at 4, and stops at the wider of 2 and the
        # budget's max_tokens_per_mb // sp_size, so a budget under 16 tries no width and 16 tries only 4, which cuts.
        ids = [MARKER, PAD, PAD, PAD, PAD, 1, 1, 1]
        assert _fitting_window(ids, 4, 1) is None
        assert _fitting_window(ids, 4, 16) is None
        assert _fitting_window(ids, 4, 20) == 5
        assert _fitting_window(ids, 4, 40) == 5

    def test_a_row_without_images_always_fits(self, tmp_path, tokenizer):
        assert _fitting_window([1, 2, 3, 4, 5], 8, max_tokens_per_mb=1) == 1
        _task(tmp_path, tokenizer, [_qa_row()], sp_size=8, max_tokens_per_mb=1).preflight(n_train=1, max_seq_len=65536)

    def test_fitting_window_by_hand(self):
        # Six tokens in two windows of three: pads at 2 and 3 cross the boundary, pads at 3 and 4 do not.
        ids = [1, MARKER, PAD, PAD, 3, 4]
        assert _fitting_window(ids, 2, max_tokens_per_mb=6) is None
        assert _fitting_window(ids, 2) == 4
        assert _fitting_window(ids, 1, max_tokens_per_mb=1) == 6
        assert _fitting_window([1, 2, MARKER, PAD, PAD, 3], 2, max_tokens_per_mb=6) == 3

    @pytest.mark.parametrize("setting", ["max_tokens_per_mb", "dp_size", "sp_size"])
    def test_sizes_must_be_positive(self, tmp_path, tokenizer, setting):
        with pytest.raises(ValueError, match=f"{setting} must be at least 1"):
            _task(tmp_path, tokenizer, [_qa_row()], **{setting: 0})

    def test_images_must_be_the_parts_own_paths_in_order(self, tmp_path, tokenizer, images):
        swapped = _agent_row()
        swapped["images"] = ["images/wrist.jpg", "images/head.png"]
        with pytest.raises(
            RowRefused, match=r"^ep#req-002: images\[0\] is 'images/wrist.jpg' but image part 0 is 'images/head.png'$"
        ):
            _task(tmp_path, tokenizer, [swapped]).encode(0, max_seq_len=65536)

    def test_preflight_names_every_refused_row(self, tmp_path, tokenizer, images):
        bad = _agent_row()
        bad["messages"][4]["content"] = [{"type": "image", "image": "images/head.png"}]
        bad["images"] = ["images/head.png", "images/wrist.jpg", "images/head.png"]
        unnamed = _qa_row(row_id=None)
        task = _task(tmp_path, tokenizer, [_qa_row(), bad, unnamed])
        with pytest.raises(RowRefused) as error:
            task.preflight(n_train=10, max_seq_len=30)
        lines = str(error.value).splitlines()
        assert lines[0] == "3 of 3 rows would be refused:"
        assert lines[1].startswith("qa#0: encodes to")
        assert lines[2].startswith("ep#req-002: message 4: an image in an assistant message")
        assert lines[3].startswith("row 2: encodes to")

    def test_an_unknown_role_is_refused_by_name(self, tmp_path, tokenizer):
        row = _qa_row()
        row["messages"].insert(1, {"role": "function", "content": "result"})
        with pytest.raises(RowRefused, match=r"^qa#0: TemplateError: Unknown message role: function$"):
            _task(tmp_path, tokenizer, [row]).encode(0, max_seq_len=65536)

    def test_other_malformed_rows_are_refused_by_name(self, tmp_path, tokenizer, images):
        no_messages = {"id": "empty#0", "meta": {}}
        pathless = _qa_row(row_id="pathless#0")
        pathless["messages"][0]["content"] = [{"type": "image"}, {"type": "text", "text": "Q1?"}]
        arguments = _agent_row()
        arguments["id"] = "args#0"
        arguments["messages"][2]["tool_calls"][0]["function"]["arguments"] = "[1, 2]"
        task = _task(tmp_path, tokenizer, [no_messages, pathless, arguments, ["not", "a", "row"]])
        with pytest.raises(RowRefused) as error:
            task.preflight(n_train=4, max_seq_len=65536)
        lines = str(error.value).splitlines()
        assert lines[0] == "4 of 4 rows would be refused:"
        assert lines[1].startswith("empty#0: KeyError: ")
        assert lines[2] == "pathless#0: image 0 has no file path"
        assert lines[3] == "args#0: TemplateError: tool call arguments must be an object"
        assert lines[4].startswith("row 3: TypeError: ")

    def test_a_tokenizer_that_does_not_load_fails_once_with_its_own_error(self, tmp_path, monkeypatch):
        data = tmp_path / "rows.jsonl"
        data.write_text("".join(json.dumps(_qa_row(row_id=f"qa#{i}")) + "\n" for i in range(3)))
        task = CaptainInklingTask(data=str(data), image_root=None, tokenizer_path=str(tmp_path / "no-tokenizer"))
        calls = []

        def from_pretrained(path):
            calls.append(path)
            raise OSError(f"no tokenizer at {path}")

        import transformers

        monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", from_pretrained)
        with pytest.raises(OSError, match="no tokenizer at") as error:
            task.preflight(n_train=3, max_seq_len=65536)
        assert not isinstance(error.value, RowRefused)
        assert len(calls) == 1
        with pytest.raises(OSError, match="no tokenizer at"):
            task.encode(0, max_seq_len=65536)

    def test_preflight_passes_rows_the_job_takes(self, tmp_path, tokenizer, caplog):
        caplog.set_level(logging.INFO)
        _task(tmp_path, tokenizer, [_qa_row()]).preflight(n_train=4, max_seq_len=65536)
        assert "preflight: all 1 rows" in caplog.text


class TestJob:
    @pytest.mark.parametrize(("context", "max_seq_len"), [("standard", 65536), ("long", 262144)])
    def test_the_job_is_the_catalogs_lora_layout(self, context, max_seq_len):
        config = inkling_train.Config(context=context, data="rows.jsonl")
        body = job_body(config)
        (training_sub,) = [sub for sub in body["sub_job_configs"] if sub["job_type"] == "training"]
        training = training_sub["training_config"]
        assert training_sub["model_name"] == "thinkingmachines/Inkling-2-Small-MXFP8"
        assert body["hardware"] == "H200"
        assert training["max_seq_len"] == max_seq_len
        assert training["train_batch_size"] == 4
        assert training["optimizer"]["lr"] == 1e-4
        assert training["peft_config"]["peft_type"] == "Lora"
        assert training["sp_size"] == 8
        assert "fp32_parity" not in json.dumps(body)
        task = inkling_train.make_task(config)
        assert (task.sp_size, task.dp_size) == (8, 4)
        # The catalog's layout has no mb_spec: the job's default micro-batch budget.
        assert "mb_spec" not in training
        assert task.max_tokens_per_mb == inkling_task.DEFAULT_MAX_TOKENS_PER_MB == 10240
        assert task.tokenizer_path == "thinkingmachines/Inkling-2-Small-MXFP8"

    def test_the_task_takes_the_jobs_max_tokens_per_mb(self, monkeypatch):
        config = inkling_train.Config(data="rows.jsonl")
        training = {"sp_size": 4, "n_gpus": 8, "mb_spec": {"max_tokens_per_mb": 16384}}
        monkeypatch.setattr(inkling_train, "training_config", lambda config: training)
        task = inkling_train.make_task(config)
        assert (task.sp_size, task.dp_size, task.max_tokens_per_mb) == (4, 2, 16384)

    def test_the_examples_overrides_file_is_comment_only(self):
        # Every example ships an overrides.json with a "_comment"; this one keeps the catalog's layout as it is.
        overrides = json.loads((Path(inkling_train.__file__).parent / "overrides.json").read_text())
        assert set(overrides) == {"_comment"} and overrides["_comment"]

    def test_an_unknown_context_is_refused(self):
        with pytest.raises(ValueError, match="context must be one of"):
            inkling_train.make_task(inkling_train.Config(context="short", data="rows.jsonl"))

    def test_config_keeps_captains_field_names(self):
        fields = set(inkling_train.Config.__chz_fields__)
        assert {
            "data", "image_root", "captain_repo", "config", "max_steps", "eval_every", "log_path",
            "loss_tokens_per_step", "qa_loss_weight", "context", "preflight",
        } <= fields
        config = inkling_train.Config()
        assert config.lora and config.loss_tokens_per_step is None and config.captain_repo is None

    def test_preflight_refuses_before_any_job(self, tmp_path, tokenizer, monkeypatch):
        data = tmp_path / "rows.jsonl"
        data.write_text(json.dumps(_qa_row()) + "\n")
        monkeypatch.setattr(inkling_task.CaptainInklingTask, "tokenizer", lambda self: tokenizer)
        monkeypatch.setattr(inkling_train, "train", lambda config, task: pytest.fail("a job was started"))
        config = inkling_train.Config(data=str(data), preflight=True, max_seq_len=20)
        with pytest.raises(RowRefused, match="qa#0: encodes to"):
            inkling_train.main(config)

    def test_the_entry_point_hands_the_task_to_the_runner(self, tmp_path, monkeypatch):
        seen = {}
        monkeypatch.setattr(inkling_train, "train", lambda config, task: seen.setdefault("task", task))
        task = inkling_train.main(
            inkling_train.Config(data="rows.jsonl", image_root="root", qa_loss_weight=0.3, context="long")
        )
        assert seen["task"] is task
        assert (task.data, task.image_root, task.qa_loss_weight, task.sp_size) == ("rows.jsonl", "root", 0.3, 8)
        assert callable(task.tokenizer)
