# Decision-model data recipe

Tools for building decision-model training data you can trust: an audited
transform pipeline for existing sources, program-labelled generators and
open-weight LLM generation for new skills, a panel of open-weight judges,
an anchor gate for any label a model assigns, a difficulty filter, and an
optional gap analysis that says where to spend the next round of data work.

They write and read the decision JSONL that [`prepare.py`](../README.md#data-format)
takes. Each frozen set comes with a manifest and per-row provenance, so you
can always tell where a row came from and who assigned its label.

Every tool here works on your own data. This recipe ships no data, no
evaluation sets, and no drop lists: you supply your evaluation files,
canary strings, and drop lists, and the tools apply them.

| Module | What it does |
|---|---|
| `pipeline.py` | Runs one source through the fixed stages below and freezes it |
| `intake.py` | The intake gate (licence, generators, split, canary, mirror), generator policy, drop lists, and canary strings |
| `decontam.py` | Drops rows that match your evaluation texts: exact, long-text 13-gram overlap, or copied instruction text |
| `balance.py` | Exact-count label balance, balance within a feature, and `assert_label_prior` |
| `manifest.py` | Freezes rows with a manifest and a `READY.json` written last; never overwrites |
| `anchor.py` | The anchor gate for judged or model-rewritten labels |
| `synth/` | The generator interface and runner, example generators, distractor builders, and LLM generation and rewriting |
| `serving.py` | Starts open-weight models on Cortex Training sampling endpoints (scarce one first), budgets them, and always cancels them |
| `judge/` | The judge panel and its command line |
| `difficulty.py` | Keeps what the student gets wrong plus as many it gets right, with a per-format gate |
| `gap.py` | Optional: per-benchmark paired differences between two runs, ranked by weighted points |
| `examples/` | Synthetic fixtures for the quickstart: a toy source, card, adapter, and evaluation file |

## Quickstart on the synthetic fixtures

Each command runs locally without a connection, except the judge run (its
`dry_run=true` only prints the plan). Frozen files are never overwritten, so
delete `/tmp/decision-data-recipe` before running the commands again:

```bash
M=recipes.sft_quickstart.decision_model.data_recipe
T=/tmp/decision-data-recipe

# 1. Audit and freeze a source: intake gate, framing, balance, dedupe, decontam, canaries, drop list, family hold-out.
python -m $M.pipeline spec=recipes/sft_quickstart/decision_model/data_recipe/examples/toy_pipeline.json

# 2. Generate program-labelled rows for three example skills, balanced and frozen.
python -m $M.synth.run out_dir=$T/synth name=synth_v1 n=200

# 3. Two simulated "runs" of scores on those rows (stand-ins for score.py output).
python -m $M.examples.simulate_preds rows=$T/synth/synth_v1.jsonl out_a=$T/preds_a.jsonl out_b=$T/preds_b.jsonl

# 4. Keep what run A gets wrong plus as many right; drop formats it finds too easy.
python -m $M.difficulty rows=$T/synth/synth_v1.jsonl preds=$T/preds_a.jsonl out=$T/hard.jsonl

# 5. Where run B beats run A, per format, with paired intervals.
python -m $M.gap a=$T/preds_a.jsonl b=$T/preds_b.jsonl rows=$T/synth/synth_v1.jsonl benchmark_field=format

# 6. The judge panel's plan: which endpoints, in which order, on how many GPUs.
python -m $M.judge.run rows=$T/synth/synth_v1.jsonl out=$T/votes.jsonl dry_run=true
```

Each frozen folder holds `NAME.jsonl`, `NAME.manifest.json` (hash, counts,
label shares per format, who assigned the labels, generators, stage
statistics, drop-list hashes, config), `NAME.spotcheck.json` (30 rows to check
by hand), an optional `NAME.holdout.jsonl`, and `READY.json`. To train on a
frozen set, run `prepare.py` on it.

## The pipeline

```text
0 intake gate -> 1 normalise -> 2 frame -> 3 verify -> 4 balance -> 5 dedupe
  -> 6 decontaminate (+ canaries, drop lists) -> 7 hold out by family -> 8 freeze
```

A source supplies an adapter with two methods; everything else is shared.
`examples/toy_adapter.py` is a complete one.

| Stage | Contract |
|---|---|
| 0 Intake gate | The source card must pass before anything is used. It fails on a licence that restricts commercial use or redistribution, a generator that the policy doesn't allow or that is unknown, a split other than train, a do-not-train canary, a source that is (or derives from) an evaluation benchmark, or an unverified mirror |
| 1 Normalise | `adapter.normalise()` yields records with `id` and `family_id`. A family is everything that must stay in one split: one document, database, thread, or generated instance |
| 2 Frame | `adapter.frame(record, rng)` yields decision rows with a `format` and `label_assigned_by` (`dataset`, `program`, `pipeline`, or `judge`). Each row is validated as `prepare.py` will read it. Write your own question wording: never copy an evaluation's instructions or label definitions |
| 3 Verify | Runs `adapter.selftest()` if present, refuses judged or rewritten rows without a passing anchor gate, and writes 30 rows to check by hand, an equal share per `distractor_source` (one bad distractor type hides inside an aggregate sample) |
| 4 Balance | Each format with a `prior` is cut to exactly that label mix, chosen at random. Match the label mix where the model will run, not the source's |
| 5 Dedupe | Drops rows that render to the same example (same state, question, options, and answer) whatever their ids, then re-asserts the prior |
| 6 Decontaminate | Drops rows matching your evaluation files, canary strings, or drop lists, then re-asserts the prior |
| 7 Hold out | Moves `holdout_fraction` of families to `NAME.holdout.jsonl`, then re-asserts the prior |
| 8 Freeze | Writes the rows (read-only), manifest, and `READY.json` last; refuses to overwrite a frozen file. To fix a frozen set, freeze a new version under a new name |

The spec (`examples/toy_pipeline.json`) names the card, the adapter
(`module:Class`), and optionally `prior`, `cap`, `holdout_fraction`,
`eval_files` (JSONL files and the fields to protect), `eval_instructions_file`,
`canaries_file`, `drop_lists`, and `anchor_ledgers`. Relative paths are read
from the spec's folder.

**Generator policy.** The policy is about licences, not vendors, and it's
deny-by-default. A generator must be `human`, `program`, `none`, or
`rule-based`, or an exact model ID whose licence is permissive (Apache-2.0,
MIT, BSD, CC0, or CC-BY-4.0). Licences are read from the model catalog's
`model.json`. One vendor can ship models under different licences, so each
model is checked on its own. Add a model that isn't in the catalog with
`intake.GeneratorPolicy(licences={"org/model": "MIT"})`, taking the licence
from the model's official repository, and refuse specific models with
`deny=`. An unknown generator fails. Record the generator of every synthetic
field when the source arrives: rebuilding it later is much harder.

**Drop lists.** A drop list is a text file of row ids or row keys
(`rows.row_key`, a hash of the rendered content), one per line. Keep one per
reason (a licence review, a canary sweep), and the manifest records each
list's hash, so a mix can prove which lists it applied.

**Rows that need tokens.** Length limits depend on the model, so the pipeline
doesn't drop long rows. `train.py` skips rows longer than `max_seq_len` rather
than truncating them.

## Synthesizing data

**Program-labelled generators** (`synth/base.py`) are the safest synthetic
data: the label is computed by code, so it's right by construction. A
generator has a `name`, a `rule_version`, `generate(rng, index)` that returns
one decision row, and `selftest()`. `run_generators` self-tests each one,
draws distinct rows, balances them, and freezes the set. `synth/generators.py`
has three small examples (multi-step arithmetic, truth-teller chains, and
object tracking) to copy.

**Distractors** (`synth/distractors.py`): wrong options decide how much a row
teaches. Near-miss numbers and one-edit swaps are cheap and safe, but usually
too easy. The most useful distractors are a real model's own wrong answers:
sample a model's answers, check them with your program, and use
`own_wrong_outputs` and `pick_distractors`, which take the model's wrong
outputs first and record each distractor's source.

**LLM generation** (`synth/llm.py`) runs a permissively licensed open-weight
model (default `Qwen/Qwen3-30B-A3B`, Apache-2.0) on a Cortex Training sampling
endpoint:

```bash
python -m recipes.sft_quickstart.decision_model.data_recipe.synth.llm \
  prompts=prompts.jsonl out=generations.jsonl max_tokens=8192 reasoning=true connection=PROFILE
```

Truncated completions are dropped, never kept. A reasoning model's
`max_tokens` covers its thinking as well as its answer; too small a budget
looks like a model that can't answer.

**Rewriting program-labelled rows into natural text** (`rewrite_states`) is
where labels silently break: the label was computed from the original facts,
and a rewrite can add, drop, or blur one. Each rewritten row carries
`rewritten_by` and a `rule_version`, an optional mechanical check
(`must_keep`) drops rewrites that lose a required name or number, and
`manifest.freeze` refuses rewritten rows until their `rule_version` passes an
anchor gate.

## The anchor gate

Use `anchor.py` before trusting any label a model assigns or could change: a
judge panel's labels, or an LLM rewrite.

1. Collect at least 300 rows of the same task whose gold comes from humans or
   a program (`label_assigned_by` is `dataset` or `program`).
2. `split_anchor` splits them into dev and test by family, once.
3. `AnchorLedger.preregister` records the labeller (`rule_version`), the
   metric (`agreement`, or `precision` of a positive label), and the threshold
   before the test split is read. Pick the threshold from what your use can
   tolerate, not from the dev result.
4. Tune the prompt or rules on dev with `evaluate_dev`, as often as you like.
5. `evaluate_test` reads test once and records pass or fail. A second read is
   refused: a failed test split is spent. Fix the labeller and validate the new
   `rule_version` on fresh rows with new ids.

A row the labeller failed on (no label, unparsed, or a generator that got
stuck or was truncated) counts as a failed item: wrong for `agreement`, and
reported as `failed`. For a rewrite, also check that the panel solves the
original program-labelled version of the same items: that separates damage
done by the rewrite from the panel's own errors. Calibrate any mechanical
post-check on dev before using it as a filter.

Judges given a vague instruction tend to over-flag; a rubric that defines
exactly what counts (and what doesn't) usually fixes more than a different
model does.

## The judge panel

`judge/run.py` labels decision rows with N open-weight judges. The default
panel is three permissively licensed models from different families, with
licences as published in each model's official repository:

| Judge | Model ID | Licence | Renderer, `max_tokens` |
|---|---|---|---|
| `gpt-oss` | `openai/gpt-oss-120b` | Apache-2.0 | `gpt_oss_low_reasoning`, 256 (long context; scarce, starts first) |
| `glm` | `zai-org/GLM-5.3-Flash` | MIT | `glm5_3_low_reasoning`, 256 |
| `qwen` | `Qwen/Qwen4-35B-A3B` | Apache-2.0 | `qwen4_disable_thinking`, 16 |

Model names matter: within one family, models can carry different licences
(the full `zai-org/GLM-5.3` isn't permissively licensed, for example), and the
licence policy refuses those. Replace any judge with `judges_file=`.

```bash
python -m recipes.sft_quickstart.decision_model.data_recipe.judge.run \
  rows=candidates.jsonl out=votes.jsonl generator_models=Qwen/Qwen3-30B-A3B \
  max_gpu_hours=20 connection=PROFILE
```

- **No self-judging.** No judge may share a model family with a model that
  wrote the rows (`generator_models=`); the run refuses to start otherwise. With
  a Qwen generator, replace the Qwen judge (`judges_file=`).
- **Each judge sees its own option order** (seeded by row id and judge), at
  temperature 0, and never the answer. Votes are recorded as the input's
  option, so they compare across judges. `shuffle_as` gives two judges the same
  order (a base model and its fine-tune, say), so their difference isn't
  shuffle noise. Each output row names its readout (greedy generation, shuffled
  options): don't mix it in one table with a log-probability readout.
- **Rules.** `rule=unanimous` (the default) labels a row only when every judge
  agrees; `majority` needs more than half. With `early_stop=true`, the third
  and later judges only vote where the first two agree. That lowers the
  unanimous share against a full panel, so the summary reports
  `early_stopped_share` next to it.
- **Unparsed votes** are rerun once with twice the `max_tokens` (usually a
  reasoning judge that ran out of room), but only for a judge whose unparsed
  share is above 3%; then they count as no vote. A reasoning judge with
  `require_final` (the default for reasoning judges) has its vote counted only
  if it reached a final answer, so a key mentioned while thinking isn't read as
  its vote.
- **Endpoints.** The scarce judge (`scarce=true`, gpt-oss by default) starts
  first; the others start once it's placed, so they don't sit idle waiting for
  it. Work starts as soon as all are running, and every endpoint is cancelled
  when the run ends, fails, or exceeds `max_gpu_hours` or `max_tokens_budget`.
  GPU-hours count from each endpoint's creation, pending time included, so the
  budget errs on the safe side. A run stopped by the budget resumes from where
  it stopped; raise the budget deliberately rather than by default.
- **Resume.** Rows already in `out` are skipped, so rerunning continues.

Unanimous panels are precise but keep mostly easy items: requiring agreement
drops exactly the rows where the answer is hard. Hard labels need a program
(execution, a solver) or human annotation. Before using panel labels for
training, pass them through the anchor gate.

## The difficulty filter

```bash
python -m recipes.sft_quickstart.decision_model.data_recipe.difficulty \
  rows=candidates.jsonl preds=candidates.preds.jsonl out=hard.jsonl
```

Score candidate rows with the model you're training (`prepare.py
val_fraction=1`, then `score.py`). For each format, if the model gets at least
`min_wrong` (15%) wrong, every wrong row is kept plus as many right rows of the
same label, and then every label is cut to the smallest label's count. A
model's errors often lean to one label, and this keeps that lean from becoming
the label prior. When some label has no wrong rows (common when labels are
option texts), the format keeps all wrong rows plus as many right rows chosen
to keep its label shares instead; the report says which mode each format used.
A format below the gate is dropped and reported: make harder items for it
instead of more easy ones. Set the gate before you look at the results, and
don't relax it afterwards.
Selecting by disagreement with the model also collects label noise, so
spot-check the kept rows.

## Gap analysis (optional)

```bash
python -m recipes.sft_quickstart.decision_model.data_recipe.gap \
  a=runs/ours/preds.jsonl b=runs/reference/preds.jsonl rows=test_input.jsonl \
  weights=weights.json out=gap.md
```

`a` and `b` are two `score.py` scores files on the same rows; `rows` is any
JSONL with each row's id and benchmark (`benchmark_field=`), such as your test
file before `prepare.py`. For each benchmark it reports the paired accuracy
difference `B - A` with a group bootstrap interval, and the contribution
`weight × difference` in points. `weights=` maps each benchmark to its
`weight` and `area` (equal weights by default). Benchmarks are ranked by
contribution with the cumulative share of the positive gap, and summed by
area, so the few benchmarks that account for most of the gap stand out.

The metric is accuracy over all rows (`score.py` always picks an option, so
nothing is dropped as unparsed), and the intervals are a paired group
bootstrap. Fold-based paired intervals are another common method and give
somewhat different widths, so name the method when you report numbers.

## Not included

These parts of the pipeline we used depend on internal infrastructure or data,
so they aren't here:

- Evaluation sets, decontamination indexes, canary lists, and drop lists: you
  supply your own.
- Source adapters for specific datasets, and the rows they produced.
- The agents' file-based hand-off between pipeline steps, and the scheduled
  jobs that chained them.
- Replica load-balancing across several endpoints of one judge, and serving
  your own fine-tuned checkpoint as a filter judge.
- An evaluation suite's own scorer. `gap.py` reads `score.py` output instead.
- Mixing frozen sets into a training mix (area caps, replay shares): that's a
  decision for each run.
