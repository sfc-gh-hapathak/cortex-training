# Text-to-video DiffusionNFT (Cosmos3-Nano)

Reinforcement learning of Cosmos3-Nano's video generation with DiffusionNFT,
on the settings of NVIDIA's `NFTObjectiveConfig` (cosmos-framework,
`posttrain/algorithm/nft.py`). One job holds a training sub-job that trains a
LoRA adapter on the generation tower (`model_provider` `cosmos3_generator`) and
a sampling sub-job on the vLLM-Omni engine that generates the rollouts. Each
step:

1. `generate` on the sampling sub-job: `group_size` copies of each of
   `prompts_per_step` captions, each copy with its own seed;
2. a reward for each video, and group-relative advantages (each reward minus
   its group's mean, over the group's standard deviation, clipped to the NFT
   advantage bounds; 0 when a group's rewards are all equal);
3. one `forward_backward` with `processing.loss_fn` `diffusion_nft`;
4. `optimizer_step` at the job's learning rate, then a LoRA `weight_sync` to the
   sampling sub-job, so the next rollouts come from the updated policy.

The loss, the old and frozen-reference policies and the encoding of each video
run on the service. See [`nft.py`](nft.py) for the loop.

## Run

From the repository root, after the [examples prerequisites](../../README.md#prerequisites):

```bash
uv pip install chz transformers
python -m recipes.rl_quickstart.cosmos3_nft.train_t2v prompts_file=prompts.jsonl
```

`prompts.jsonl` holds one caption per line: `{"prompt": "a lighthouse at dusk, waves breaking on the rocks"}`.
A caption that appears twice is kept once. With `prompts_per_step` above 1 the
file needs at least two distinct captions (see
[The training batch](#the-training-batch)).

## Options

| Argument | Default | Meaning |
|---|---|---|
| `prompts_file=` | required | JSONL of `{"prompt": str}` captions |
| `model=`, `context=`, `hardware=` | `nvidia/Cosmos3-Nano`, `standard`, `h200` | Which catalog files to use; only `lora=true` is supported |
| `lr=`, `train_batch_size=`, `max_seq_len=` | from the job | Override the training sub-job for this run (the sampling sub-job takes no `max_seq_len`) |
| `max_steps=` | 10 | Training steps |
| `prompts_per_step=`, `group_size=` | 2, 4 | Rollouts a step = captions × group size (NVIDIA's group size is 4) |
| `size=`, `num_frames=`, `fps=` | `832x480`, 61, 16 | The videos; width and height must be even |
| `num_inference_steps=`, `guidance_scale=` | 20, 3.0 | Sampling |
| `flow_shift=` | the resolution's training shift | 3, 5 and 10 at 256, 480 and 720 lines |
| `resolution=` | the shorter side of `size` | The training resolution: `256`, `480` or `720` |
| `seed=` | 42 | Base of the rollout seeds (every rollout of a run gets its own) and of the caption order |
| `reward=` | `compressibility` | `compressibility` (minus the MP4's size in kB), `incompressibility`, or `package.module:function` taking `(prompt, file_bytes)` and returning a float |
| `caption_dropout=` | 0 | Chance that a caption group's caption is replaced by the empty caption, on all of the group's rows; a group right after a dropped one is kept |
| `refresh_old_every=` | 10 | The old policy is set to the current one every this many steps, from the first |
| `nft_beta=`, `nft_kl_beta=`, `nft_policy_loss_scale=` | 1.0, 1.0, 5.0 | DiffusionNFT's mixing, KL and policy-loss weights |
| `nft_advantage_low=`, `nft_advantage_high=` | -5, 5 | Advantage clip before the linear map to an optimality weight |
| `nft_r_map=`, `nft_r_tau=`, `nft_uniform_timestep=` | `linear`, 0.5, false | The optimality-weight map, its sigmoid temperature, and uniform noise levels |
| `job_config=`, `job_id=` | none | Use this job file, or attach to a running job |
| `wandb_project=`, `sf_tracking=` | off | [Experiment tracking](../../../docs/guides/operations/wandb.md) |

The default reward is DDPO's compressibility reward on the video file: a
stand-in that needs no reward model. Pass your own with `reward=`.

## How the job is built

The catalog's Cosmos3-Nano generator LoRA files (`variant="generator"`):
`h200-training-generator-lora.json`, the generation tower's training job
(`model_provider` `cosmos3_generator`, no activation checkpointing, and a LoRA
adapter of rank 32, alpha 64, dropout 0 on the tower's seven projections,
`q_proj_moe_gen`, `k_proj_moe_gen`, `v_proj_moe_gen`, `o_proj_moe_gen`, and
`mlp_moe_gen`'s `gate_proj`, `up_proj` and `down_proj`), and
`h200-inference-generator-lora.json`, its vLLM-Omni sampling job with the same
adapter on two GPUs, one engine each. That sampling job sets none of the text
engine's fields (`max_seq_len`, `tensor_parallel_size`,
`gpu_memory_utilization`, ...), which the server refuses on a vLLM-Omni
sampler; an engine that spans more GPUs sets them in
`vllm_config.extra_engine_kwargs`. Then [`overrides-lora.json`](overrides-lora.json) (instead of
`rl/overrides.json`) sets what DiffusionNFT trains with: AdamW `lr` 3e-5, betas
(0.9, 0.999), eps 1e-8, no weight decay, and `gradient_clipping` 0. The
training sub-job is the catalog's generator LoRA training job with only those
two settings changed.

## The training batch

One row per rollout, in the order the rollouts were asked for:

| Key | Shape | Value |
|---|---|---|
| `input_ids`, `attention_mask` | `[B, N]` | The caption framed as one user turn of the model's chat template, then the generation prompt, with no system prompt; right-padded |
| `target_video_bytes` | B tensors | Each rollout's MP4, as returned (1-D `uint8`) |
| `target_video_row` | `[B]` | The row of each file |
| `num_cond_frames` | `[B]` | 0: generated from text alone |
| `is_image` | `[B]` | false |
| `fps` | `[B]` | The rollouts' `fps=`, at most 30, as the SFT recipe sends a clip's rate (float32). Optional for the service: a row with 0, or a batch without the leaf, trains with no frame rate |
| `advantages` | `[B]` | float32 |

The rows of a caption group are consecutive. The service splits the batch
into objective batches: each maximal run of consecutive rows with the same
caption ids is one objective batch. So each caption group must be one run: caption
dropout drops a whole group's caption, never one row's, and never two
consecutive groups' (both would be the empty caption); a prompts file is read
without repeats, and the captions are shuffled so that no caption follows
itself, across passes too. A step needs at least one rollout per training GPU
(`prompts_per_step * group_size` at least the training sub-job's `n_gpus`):
the service refuses a batch with fewer rows than data-parallel ranks.

`processing` is `{"loss_fn": "diffusion_nft", "config": {...}}`, the
DiffusionNFT settings above plus `resolution`, `refresh_old` (whether the old
policy is refreshed this step) and `old_refresh_every` (the cadence).

## Results and checkpoints

Each step logs `reward/mean`, `reward/std`, `train/avg_loss` and the service's
loss metrics to `log_path`. The run ends by saving a weights-only checkpoint
(the LoRA adapter under `default/`).

## Troubleshooting

- A size whose shorter side is not 256, 480 or 720 is refused; set
  `resolution=` to the one the size trains at.
- `group_size=1` is refused: advantages are relative to a caption's group.
