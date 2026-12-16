# CaPtain Robot-Agent SFT on Inkling 2 Small (experimental)

LoRA SFT of Inkling 2 Small (`thinkingmachines/Inkling-2-Small-MXFP8`) on CaPtain's code-as-policy robot-agent
data, on the shared SFT loop in [`runner.py`](../runner.py). The data, its terms and the Qwen3.5-4B version of
this example are described in [`../captain/README.md`](../captain/README.md); this page covers what differs for
Inkling.

Experimental: the rows, loss masks and job bodies are checked offline (`tests/test_captain_inkling.py`, with
Inkling 2 Small's chat template and token ids), but no run on the service has been validated yet.

## Inkling 2 Small

| | Qwen3.5-4B (`../captain/`) | Inkling 2 Small (this example) |
|---|---|---|
| Rendering | CaPtain's `RolloutSFTDataset` with the Qwen processor | Inkling 2's chat template ([`recipes/inkling_chat.py`](../../inkling_chat.py)) in [`task.py`](task.py); no CaPtain code is needed |
| Image tokens | The Qwen processor's merge-size grid | `<\|content_image\|>` then `ceil(H/40) * ceil(W/40)` pads `<\|unused_200054\|>` per image, H and W the image's own size; PNG and JPEG files go as their bytes (`image_bytes`) for the training job to preprocess |
| Supervised tokens | `<\|im_start\|>assistant\n` to `<\|im_end\|>` | Each assistant turn from its role token `<\|message_model\|>` through `<\|content_model_end_sampling\|>` |
| Turns and weights | FORMAT.md | The same rules: `meta.supervise_turns`, else the last turn when `meta.turn_index` is set, else every turn; `meta.loss_weight`, else `qa_loss_weight` for `qapack`, `auxqa` and `general` rows, else 1.0 |
| Thinking | Qwen's `<think>` block | `reasoning_content` is the thinking segment; the template's thinking effort is `reasoning_effort=` (`none` by default), the same for every row |
| Job | Full finetune, 8 H200, CaPtain's lr and batch, `fp32_parity` off | The catalog's LoRA layout on H200 for `context=` (a comment-only `overrides.json`) |

Inkling 2 Small trains with LoRA on H200 only. Its two catalog layouts:

| `context=` | `max_seq_len` | Rows a step | lr | GPUs, `sp_size` |
|---|---|---|---|---|
| `standard` (default) | 65,536 | 4 | 1e-4 | 32, 8 |
| `long` | 262,144 | 4 | 1e-4 | 32, 8 |

`lr=`, `train_batch_size=` and `max_seq_len=` override the catalog's values.

## Refused rows

The training job refuses a row that puts an image in an assistant message and a row longer than `max_seq_len`. The
task refuses the same rows (`RowRefused`, naming the row by its `id`, or `row <i>` counting from 0) instead of
truncating or replacing them, as it does a row that is malformed otherwise (no `messages`, an unknown role, tool-call
arguments that are not an object, an image without a file path, an `images` list that is not its image parts' own
paths in order).

The job also refuses a step whose images it cannot keep whole on one sequence-parallel rank. It packs each step's rows
into calls (the rows split over `n_gpus // sp_size` data-parallel shards, then grouped on their real lengths, padding
not counted, under `mb_spec.max_tokens_per_mb`, 10240 when unset), and for a call of `L` tokens with images tries
window widths from `ceil(L / sp_size)` (or its longest image, if longer) up to the wider of `ceil(L / sp_size)` and
`max_tokens_per_mb // sp_size`, and orders of its rows, refusing the call only when no width and order keeps every
image's pads inside one window. It also refuses every step of fewer rows than data-parallel shards. With
`preflight=true`, every row the run uses is encoded and every step it feeds (file order, `train_batch_size` rows a
step) is laid out this way before the job is created, and the run stops listing the refused rows, or else the refused
calls with their rows and what would lay them out (a lower `sp_size`, other rows, or, when a window narrower than the
whole call fits, the `mb_spec.max_tokens_per_mb` it takes, set in a `job_config=` file). Without it, a refused row
stops the run at its step, and the job refuses a step whose call no layout fits.

## Run

Set up the data as in [`../captain/README.md`](../captain/README.md#setup) (a step-order file from `mix_order.py`
with `--world 4` matches four rows a step). A CaPtain checkout is only needed for its text-hint mask.

```bash
python -m recipes.sft_quickstart.captain_inkling.train \
  data=sft_mix4.jsonl image_root=CaPtain-SFT-Data preflight=true

# The long context
python -m recipes.sft_quickstart.captain_inkling.train \
  data=sft_mix4.jsonl image_root=CaPtain-SFT-Data context=long
```

For a smoke run, add `max_steps=5`.

`mask_text_hints=` defaults to 0 here (no text-hint mask), while CaPtain's own recipe trains with 0.2; set
`mask_text_hints=0.2 captain_repo=...` to match it.

| Argument | Default | Meaning |
|---|---|---|
| `data=`, `image_root=` | required, none | The JSONL rows and the directory their image paths are relative to |
| `context=` | `standard` | `standard` or `long`, as above |
| `max_steps=` | 1000 | Steps of `train_batch_size` rows, in file order, repeating the file as needed |
| `lr_schedule=`, `warmup_ratio=` | `cosine`, `0.013` | CaPtain's schedule shape |
| `loss_tokens_per_step=` | `None` | CaPtain's constant normalizer `C`; `None` trains on each step's token-weighted mean. CaPtain's 13205.9 counts Qwen tokens at 16 rows a step, so compute `C` again for Inkling's tokens and this run's rows a step |
| `qa_loss_weight=` | 0.5 | The weight of QA rows without a `meta.loss_weight` |
| `reasoning_effort=` | `none` | The chat template's thinking effort for every row |
| `captain_repo=`, `mask_text_hints=`, `mask_seed=` | none, 0, 0 | CaPtain's text-hint mask (needs the checkout) |
| `tokenizer=` | `model` | Inkling 2's tokenizer and chat template (model id or directory) |
| `preflight=` | `false` | Check every row and step the run uses before creating the job, as above |
| `eval_every=`, `log_path=` | 0, `/tmp/cortex-training-recipes/captain-inkling-sft` | As in the other SFT examples |
| `debug_image_tag=` | `EXAMPLE_IMAGE_TAG` | The serving image the jobs run on (the Geometry3K example's image, with media in training batches) |

## Untested

- No run on the service: the job, the server's preprocessing of the images for Inkling and the loss curve are
  unvalidated, in both contexts.
- `loss_tokens_per_step` has no Inkling value yet; `sup_tokens.py` counts Qwen tokens.
- Whether thinking effort `none` (or any other level) suits CaPtain's `reasoning_content` turns.
- The evaluation: CaPtain's LIBERO harness has not been run against an Inkling checkpoint.
