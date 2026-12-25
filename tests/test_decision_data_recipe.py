"""The decision-model data recipe: intake, decontamination, balance, freeze, anchor gate, pipeline, synth, judges, difficulty, gap."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

pytest.importorskip("chz")

from recipes.sft_quickstart.decision_model.data_recipe import anchor  # noqa: E402
from recipes.sft_quickstart.decision_model.data_recipe import balance  # noqa: E402
from recipes.sft_quickstart.decision_model.data_recipe import decontam  # noqa: E402
from recipes.sft_quickstart.decision_model.data_recipe import difficulty  # noqa: E402
from recipes.sft_quickstart.decision_model.data_recipe import gap  # noqa: E402
from recipes.sft_quickstart.decision_model.data_recipe import intake  # noqa: E402
from recipes.sft_quickstart.decision_model.data_recipe import manifest  # noqa: E402
from recipes.sft_quickstart.decision_model.data_recipe import pipeline  # noqa: E402
from recipes.sft_quickstart.decision_model.data_recipe import rows as rows_module  # noqa: E402
from recipes.sft_quickstart.decision_model.data_recipe import serving  # noqa: E402
from recipes.sft_quickstart.decision_model.data_recipe.judge import panel  # noqa: E402
from recipes.sft_quickstart.decision_model.data_recipe.synth import base  # noqa: E402
from recipes.sft_quickstart.decision_model.data_recipe.synth import distractors  # noqa: E402
from recipes.sft_quickstart.decision_model.data_recipe.synth import generators  # noqa: E402
from recipes.sft_quickstart.decision_model.data_recipe.synth import llm  # noqa: E402

EXAMPLES = Path(__file__).resolve().parents[1] / "recipes/sft_quickstart/decision_model/data_recipe/examples"


def _row(i, answer="yes", fmt="yn", **extra):
    row = {"id": f"r{i}", "family_id": f"f{i}", "format": fmt, "question": f"Question {i}?",
           "options": [{"key": "yes", "text": ""}, {"key": "no", "text": ""}], "answer": answer,
           "label_assigned_by": "program", "rule_version": "test/1", "source": "test"}
    row.update(extra)
    return row


# ─── Intake ──────────────────────────────────────────────────────────────────


def test_a_clean_card_passes_the_intake_gate():
    card = intake.SourceCard(name="s", licence="Apache-2.0", generators=("human", "Qwen/Qwen3-30B-A3B", "zai-org/GLM-5.3-Flash"))

    assert intake.intake_gate(card)["passed"] is True


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"licence": "CC-BY-NC-4.0"}, "restricts commercial use"),
        ({"licence": "research-only"}, "restricts commercial use"),
        ({"generators": ("unknown LLM",)}, "not allowed"),
        ({"generators": ("AcmeChat-1",)}, "not allowed"),
        ({"generators": ()}, "no generators"),
        ({"split": "test"}, "only a training split"),
        ({"has_canary": True}, "canary"),
        ({"is_eval_benchmark": True}, "evaluation benchmark"),
        ({"mirror_of": "official/release"}, "mirror"),
    ],
)
def test_the_intake_gate_fails_closed(changes, message):
    card = intake.SourceCard(**{"name": "s", "licence": "MIT", "generators": ("human",), **changes})

    with pytest.raises(intake.IntakeError, match=message):
        intake.intake_gate(card)


def test_the_generator_policy_follows_the_licence_not_the_vendor():
    policy = intake.GeneratorPolicy()

    # Licences from the model catalog: permissive ones pass, others and unknown models fail.
    assert policy.allows("zai-org/GLM-5.3-Flash") and policy.allows("openai/gpt-oss-120b") and policy.allows("Qwen/Qwen4-35B-A3B")
    assert not policy.allows("zai-org/GLM-5.3")  # same vendor, a non-permissive licence
    assert not policy.allows("acme/open-1") and policy.allows("human") and policy.allows("program")
    # Models outside the catalog are added with their licence; deny patterns override.
    custom = intake.GeneratorPolicy(licences={"acme/open-1": "MIT", "acme/closed-1": "Acme Licence"}, deny=(r"open-1-bad",))
    assert custom.allows("acme/open-1") and not custom.allows("acme/closed-1") and not custom.allows("acme/open-1-bad")


def test_drop_lists_match_ids_or_row_keys_and_record_their_hash(tmp_path):
    rows = [_row(1), _row(2), _row(3)]
    path = tmp_path / "drops.txt"
    path.write_text(f"# reviewed drops\nr1\n{rows_module.row_key(rows[2])}\n")

    drop = intake.DropList.load(path)
    kept, dropped = intake.apply_drop_lists(rows, [drop])

    assert [r["id"] for r in kept] == ["r2"] and dropped == {"drops.txt": 2}
    assert len(drop.sha256) == 64


def test_canaries_drop_rows_that_contain_them(tmp_path):
    path = tmp_path / "canaries.txt"
    path.write_text("# markers\nDO-NOT-TRAIN-123\n")
    rows = [_row(1, state="clean"), _row(2, state="has do-not-train-123 inside")]

    kept, dropped = intake.drop_canaries(rows, intake.load_canaries(path))

    assert [r["id"] for r in kept] == ["r1"] and dropped == 1


# ─── Decontamination ─────────────────────────────────────────────────────────


def test_decontam_drops_exact_ngram_and_copied_instruction_matches():
    long_eval = " ".join(f"word{i}" for i in range(80))
    index = decontam.EvalIndex.build(["The exact evaluation question text.", long_eval],
                                     instructions=["Label each review as POSITIVE or NEGATIVE"])
    rows = [
        _row(1, state="the  exact EVALUATION question text."),
        _row(2, state=long_eval.replace("word5 ", "changed ")),
        _row(3, state="Please label each review as positive or negative: great phone."),
        _row(4, state="Something new and unrelated to any evaluation."),
    ]

    kept, dropped = decontam.decontaminate(rows, index)

    assert [r["id"] for r in kept] == ["r4"]
    assert dropped == {"exact": 1, "instruction": 1, "ngram": 1}


# ─── Balance ─────────────────────────────────────────────────────────────────


def test_balance_to_prior_takes_exact_counts_at_random_not_from_the_front():
    rows = [_row(i, "yes") for i in range(30)] + [_row(100 + i, "no") for i in range(10)]

    out = balance.balance_to_prior(rows, {"yes": 0.6, "no": 0.4}, seed=1)

    assert balance.label_shares(out) == {"no": 0.4, "yes": 0.6} and len(out) == 25
    assert {r["id"] for r in out if r["answer"] == "yes"} != {f"r{i}" for i in range(15)}


def test_assert_label_prior_raises_on_drift_and_unknown_labels():
    rows = [_row(1, "yes"), _row(2, "yes"), _row(3, "no")]

    with pytest.raises(balance.PriorError):
        balance.assert_label_prior(rows, {"yes": 0.5, "no": 0.5}, where="after cap")
    with pytest.raises(balance.PriorError, match="not in the prior"):
        balance.assert_label_prior(rows, {"yes": 1.0})
    with pytest.raises(ValueError, match="summing to 1"):
        balance.balance_to_prior(rows, {"yes": 0.7, "no": 0.7})


def test_balance_within_a_feature_removes_its_correlation_with_the_label():
    rows = [_row(i, "yes", host="a") for i in range(8)] + [_row(10 + i, "no", host="a") for i in range(2)]
    rows += [_row(20 + i, "no", host="b") for i in range(8)] + [_row(30 + i, "yes", host="b") for i in range(2)]

    out = balance.balance_within(rows, lambda r: r["host"], {"yes": 0.5, "no": 0.5})

    for host in "ab":
        assert balance.label_shares([r for r in out if r["host"] == host]) == {"no": 0.5, "yes": 0.5}


# ─── Freeze and the anchor gate ──────────────────────────────────────────────


def test_freeze_writes_rows_manifest_and_ready_and_never_overwrites(tmp_path):
    rows = [_row(1, "yes"), _row(2, "no")]

    result = manifest.freeze(rows, tmp_path, "set_v1", config={"k": 1})

    assert result["rows"] == 2 and result["label_shares_by_format"] == {"yn": {"no": 0.5, "yes": 0.5}}
    assert manifest.verify_frozen(tmp_path)["file"] == "set_v1.jsonl"
    with pytest.raises(manifest.FrozenError):
        manifest.freeze(rows, tmp_path, "set_v1")
    frozen = tmp_path / "set_v1.jsonl"
    assert frozen.stat().st_mode & 0o222 == 0  # read-only
    frozen.chmod(0o644)
    frozen.write_text("tampered\n")
    with pytest.raises(ValueError, match="changed after it was frozen"):
        manifest.verify_frozen(tmp_path)


def test_freeze_rejects_rows_without_provenance(tmp_path):
    with pytest.raises(ValueError, match="label_assigned_by"):
        manifest.freeze([_row(1, label_assigned_by="vibes")], tmp_path, "bad")


def _anchor_rows(n=320):
    return [_row(i, "yes" if i % 3 else "no", label_assigned_by="dataset", family_id=f"fam{i // 2}") for i in range(n)]


def test_an_anchor_set_needs_300_human_or_program_rows():
    with pytest.raises(anchor.AnchorError, match="at least 300"):
        anchor.split_anchor(_anchor_rows(299))
    with pytest.raises(anchor.AnchorError, match="humans"):
        anchor.split_anchor([{**r, "label_assigned_by": "judge"} for r in _anchor_rows()])

    dev, test = anchor.split_anchor(_anchor_rows(), seed=3)
    assert {r["family_id"] for r in dev}.isdisjoint({r["family_id"] for r in test}) and len(dev) + len(test) == 320


def test_the_test_split_is_read_once_against_a_preregistered_threshold(tmp_path):
    dev, test = anchor.split_anchor(_anchor_rows())
    ledger = anchor.AnchorLedger(tmp_path / "judge_v1.json")
    ledger.preregister(rule_version="judge/1", metric="precision", positive="no", threshold=0.9, dev=dev, test=test)
    perfect = {r["id"]: r["answer"] for r in test}

    assert ledger.evaluate_dev(dev, {r["id"]: r["answer"] for r in dev})["value"] == 1.0
    with pytest.raises(anchor.AnchorError, match="not the test rows"):
        ledger.evaluate_test(test[1:], perfect)
    result = ledger.evaluate_test(test, perfect)
    assert result["passed"] is True
    with pytest.raises(anchor.AnchorError, match="already read"):
        ledger.evaluate_test(test, perfect)
    with pytest.raises(anchor.AnchorError, match="already holds"):
        ledger.preregister(rule_version="judge/1", metric="agreement", threshold=0.5, dev=dev, test=test)


def test_a_failing_gate_blocks_judged_and_rewritten_rows_at_freeze(tmp_path):
    dev, test = anchor.split_anchor(_anchor_rows())
    ledger = anchor.AnchorLedger(tmp_path / "rewrite_v1.json")
    ledger.preregister(rule_version="rewrite/1", metric="agreement", threshold=0.9, dev=dev, test=test)
    ledger.evaluate_test(test, {r["id"]: "yes" for r in test})  # about two thirds agree: fails
    rewritten = [_row(1, rewritten_by="Qwen/Qwen3-30B-A3B", rule_version="rewrite/1")]
    judged = [_row(2, label_assigned_by="judge", rule_version="panel/1")]

    for rows in (rewritten, judged):
        with pytest.raises(anchor.AnchorError, match="no passing anchor gate"):
            manifest.freeze(rows, tmp_path / "out", "x", anchor_ledgers=[ledger.path])

    passing = anchor.AnchorLedger(tmp_path / "panel_v1.json")
    passing.preregister(rule_version="panel/1", metric="agreement", threshold=0.9, dev=dev, test=test)
    passing.evaluate_test(test, {r["id"]: r["answer"] for r in test})
    assert manifest.freeze(judged, tmp_path / "out", "judged", anchor_ledgers=[passing.path])["rows"] == 1


# ─── The pipeline on the toy fixtures ────────────────────────────────────────


def test_the_toy_pipeline_runs_every_stage(tmp_path):
    spec = json.loads((EXAMPLES / "toy_pipeline.json").read_text())
    spec["out_dir"] = str(tmp_path)
    for key in ("card_file", "canaries_file"):
        spec[key] = str(EXAMPLES / spec[key])
    spec["eval_files"] = [{**e, "path": str(EXAMPLES / e["path"])} for e in spec["eval_files"]]
    spec["drop_lists"] = [str(EXAMPLES / p) for p in spec["drop_lists"]]
    (tmp_path / "spec.json").write_text(json.dumps(spec))

    result = pipeline.main(pipeline.Config(spec=str(tmp_path / "spec.json")))

    stats = result["stage_stats"]
    assert stats["1_2_normalise_frame"]["rows"] == 72
    assert stats["6_decontam"]["eval"]["exact"] == 2 and stats["6_decontam"]["canary"] == 2
    assert stats["6_decontam"]["drop_lists"] == {"toy_drop_list.txt": 1}
    assert result["label_shares_by_format"]["is_billing"] == {"no": 0.5, "yes": 0.5}
    frozen = rows_module.read_jsonl(tmp_path / "toy_tickets_v1.jsonl")
    held = rows_module.read_jsonl(tmp_path / "toy_tickets_v1.holdout.jsonl")
    assert {r["family_id"] for r in frozen}.isdisjoint({r["family_id"] for r in held})
    assert not any("TOY-CANARY" in json.dumps(r) for r in frozen)


def test_the_pipeline_refuses_a_failing_card(tmp_path):
    from recipes.sft_quickstart.decision_model.data_recipe.examples.toy_adapter import ToyTicketsAdapter

    card = intake.SourceCard(name="toy", licence="CC-BY-NC-4.0", generators=("human",))
    with pytest.raises(intake.IntakeError):
        pipeline.run_pipeline(card, ToyTicketsAdapter(), pipeline.PipelineConfig(name="x", out_dir=str(tmp_path)))
    assert not (tmp_path / "x.jsonl").exists()


# ─── Synth ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("generator", [generators.ArithmeticChain(), generators.TruthTellerChain(), generators.ObjectTracking()])
def test_example_generators_selftest_and_make_valid_program_labelled_rows(generator):
    generator.selftest()
    rows, stats = base.generate_rows(generator, 30, seed=4)

    assert len(rows) == 30 and stats["generated"] == 30
    assert rows == base.generate_rows(generator, 30, seed=4)[0]
    for row in rows:
        rows_module.check_row(row)
        assert row["label_assigned_by"] == "program" and row["rule_version"] == generator.rule_version


def test_arithmetic_labels_are_recomputed_from_the_state():
    rows, _ = base.generate_rows(generators.ArithmeticChain(steps=3), 20, seed=0)
    for row in rows:
        words = row["state"].replace(".", "").split()
        value = int(words[2])
        for i, w in enumerate(words):
            if w in ("Add", "Subtract"):
                value = value + int(words[i + 1]) if w == "Add" else value - int(words[i + 1])
            elif w == "Multiply":
                value *= int(words[i + 2])
        assert str(value) == row["answer"] and row["answer"] in row["options"]


def test_run_generators_balances_and_freezes(tmp_path):
    result = base.run_generators([generators.TruthTellerChain()], n_per_generator=60, out_dir=str(tmp_path), name="tt",
                                 priors={"truth_teller_chain": {"yes": 0.5, "no": 0.5}})

    assert result["label_shares_by_format"]["truth_teller_chain"] == {"no": 0.5, "yes": 0.5}


def test_near_miss_and_one_edit_distractors_never_equal_gold():
    rng = random.Random(0)
    assert 42 not in distractors.near_miss_numbers(42, 5, rng)
    edits = distractors.swap_one(["a", "b", "c"], ["a", "b", "c", "d"], 4, rng)
    assert all(sum(x != y for x, y in zip(e, ("a", "b", "c"))) == 1 for e in edits)


def test_the_models_own_wrong_outputs_come_first():
    wrong = distractors.own_wrong_outputs(["12", "13", "13", "12", "13", "14", " "], is_correct=lambda x: x == "12")
    chosen, sources = distractors.pick_distractors("12", wrong, ["11", "13", "10"], 3)

    assert wrong == ["13", "14"]
    assert chosen == ["13", "14", "11"] and sources == ["model_wrong", "model_wrong", "fallback"]


def test_rewrites_drop_truncated_and_fact_losing_outputs_and_record_provenance():
    rows = [_row(1, state="Avery has 3 apples."), _row(2, state="Blake has 4 pears."), _row(3, state="Casey has 5 figs.")]

    def complete(conversations):
        assert "Avery has 3 apples." in conversations[0][0]["content"]
        return [serving.Completion("…", "Avery holds three apples.", False, 10),
                serving.Completion("…", "", True, 10),
                serving.Completion("…", "Casey is carrying 5 figs.", False, 10)]

    kept, dropped = llm.rewrite_states(rows, complete, model="Qwen/Qwen3-30B-A3B", rule_version="rewrite/1",
                                       must_keep=lambda r: [r["state"].split()[0], r["state"].split()[2]])

    assert dropped == {"truncated": 1, "empty": 0, "lost_fact": 1}
    (row,) = kept
    assert row["state"] == "Casey is carrying 5 figs." and row["original_state"] == "Casey has 5 figs."
    assert (row["rewritten_by"], row["rule_version"], row["id"]) == ("Qwen/Qwen3-30B-A3B", "rewrite/1", "r3:rw")


# ─── Serving ─────────────────────────────────────────────────────────────────


class _FakeClient:
    def __init__(self, fail_on=None):
        self.events, self.fail_on, self.n = [], fail_on, 0

    def create_job_from_body(self, body):
        self.n += 1
        job = f"job{self.n}:{body['sub_job_configs'][0]['model_name']}"
        self.events.append(("create", job))
        return {"job_id": job}

    def wait_for_job(self, job_id):
        self.events.append(("wait", job_id))
        if self.fail_on and self.fail_on in job_id:
            raise RuntimeError("no capacity")
        return {"status": "RUNNING"}

    def cancel_job(self, job_id):
        self.events.append(("cancel", job_id))


def test_the_scarce_endpoint_is_placed_before_the_others_start_and_all_are_cancelled():
    client = _FakeClient()
    with serving.endpoints(client, list(panel.DEFAULT_PANEL)) as jobs:
        assert set(jobs) == {"gpt-oss", "glm", "qwen"}

    kinds = [(kind, job.split(":")[1]) for kind, job in client.events]
    assert kinds[:2] == [("create", "openai/gpt-oss-120b"), ("wait", "openai/gpt-oss-120b")]
    assert {m for k, m in kinds if k == "cancel"} == {"openai/gpt-oss-120b", "zai-org/GLM-5.3-Flash", "Qwen/Qwen4-35B-A3B"}


def test_endpoints_are_cancelled_when_a_start_fails():
    client = _FakeClient(fail_on="GLM")
    with pytest.raises(RuntimeError, match="no capacity"):
        with serving.endpoints(client, list(panel.DEFAULT_PANEL)):
            pass

    created = {job for kind, job in client.events if kind == "create"}
    assert created == {job for kind, job in client.events if kind == "cancel"}


@pytest.mark.parametrize("model", ["acme/closed-model", "zai-org/GLM-5.3"])
def test_endpoints_refuse_models_outside_the_licence_policy(model):
    with pytest.raises(ValueError, match="licence policy"):
        with serving.endpoints(_FakeClient(), [serving.EndpointSpec(name="x", model=model)]):
            pass


def test_the_budget_counts_endpoints_from_creation():
    now = [0.0]
    budget = serving.Budget(clock=lambda: now[0])

    class Slow(_FakeClient):
        def wait_for_job(self, job_id):
            now[0] += 3600.0  # an hour pending before it runs
            return super().wait_for_job(job_id)

    with serving.endpoints(Slow(), [panel.DEFAULT_PANEL[2]], budget=budget):
        pass
    assert budget.gpu_hours() == pytest.approx(8.0)


def test_the_budget_counts_gpu_hours_and_tokens():
    now = [0.0]
    budget = serving.Budget(max_gpu_hours=1.0, max_tokens=100, clock=lambda: now[0])
    budget.start("a", 8)
    now[0] = 300.0
    budget.check()
    now[0] = 600.0
    with pytest.raises(serving.BudgetExceeded, match="GPU-hours"):
        budget.check()
    budget.stop("a")
    assert budget.gpu_hours() == pytest.approx(8 * 600 / 3600)
    tokens = serving.Budget(max_tokens=10)
    tokens.charge(11)
    with pytest.raises(serving.BudgetExceeded, match="tokens"):
        tokens.check()


def test_final_text_reads_the_answer_after_reasoning():
    assert serving.final_text("<think>maybe A</think>B<|im_end|>") == "B"
    assert serving.final_text("analysis...<|channel|>final<|message|>yes<|return|>") == "yes"
    assert serving.has_final("thinking about A") is False


# ─── The judge panel ─────────────────────────────────────────────────────────


def test_parse_key_rules():
    keys = ["A", "B", "AB"]
    assert panel.parse_key("B", keys) == "B"
    assert panel.parse_key(" b. ", keys) == "B"
    assert panel.parse_key("I pick AB, not A", keys) == "A"
    assert panel.parse_key("I think A... </think>AB", keys) == "AB"
    assert panel.parse_key("I think it is A", keys, require_final=True) is None


def test_panel_label_rules():
    assert panel.panel_label(["x", "x", "x"]) == "x"
    assert panel.panel_label(["x", "x", None]) is None
    assert panel.panel_label(["x", "x", "y"], "majority") == "x"
    assert panel.panel_label(["x", "y", None], "majority") is None


def test_no_judge_may_share_the_generators_family():
    with pytest.raises(panel.SelfJudgingError, match="qwen"):
        panel.check_no_self_judging(panel.DEFAULT_PANEL, ["Qwen/Qwen3-30B-A3B"])
    panel.check_no_self_judging(panel.DEFAULT_PANEL[:2], ["Qwen/Qwen3-30B-A3B"])


def test_each_judge_sees_its_own_option_order_but_votes_map_back_to_options():
    row = {"id": "r1", "question": "Pick the fruit.", "options": ["apple", "brick", "cloud", "drum"], "answer": "apple"}
    orders = {panel.judge_view(row, name)[0] for name in ("a", "b", "c", "d", "e")}
    assert len(orders) > 1

    judges = [serving.EndpointSpec(name=n, model="Qwen/Qwen4-35B-A3B") for n in ("a", "b")]

    def ask(judge, rows, max_tokens):
        out = {}
        for r in rows:
            _, keys, source = panel.judge_view(r, judge.name)
            out[r["id"]] = next(k for k in keys if source[k] == "apple")
        return out

    result = panel.run_panel([row], judges, ask)
    assert result.votes["r1"] == {"a": "apple", "b": "apple"} and result.labels["r1"] == "apple"


def test_early_stop_skips_later_judges_where_the_first_two_disagree_and_unparsed_votes_rerun():
    rows = [{"id": f"r{i}", "question": "q", "options": [{"key": "yes", "text": ""}, {"key": "no", "text": ""}], "answer": "yes"}
            for i in range(3)]
    judges = [serving.EndpointSpec(name=n, model="Qwen/Qwen4-35B-A3B", max_tokens=16) for n in ("j1", "j2", "j3")]
    calls = []

    def ask(judge, todo, max_tokens):
        calls.append((judge.name, [r["id"] for r in todo], max_tokens))
        answers = {}
        for r in todo:
            if judge.name == "j2" and r["id"] == "r1":
                answers[r["id"]] = "no"
            elif judge.name == "j1" and r["id"] == "r2" and max_tokens == 16:
                answers[r["id"]] = "hmm"  # unparsed at first, fine on the rerun
            else:
                answers[r["id"]] = next(k for k in panel.judge_view(r, judge.name)[1] if panel.judge_view(r, judge.name)[2][k] == "yes")
        return answers

    result = panel.run_panel(rows, judges, ask)

    assert ("j1", ["r2"], 32) in calls  # 1 of 3 unparsed is above the 3% threshold
    assert ("j3", ["r0", "r2"], 16) in calls
    assert result.early_stopped == {"r1"} and result.reruns == 1
    assert result.labels == {"r0": "yes", "r1": None, "r2": "yes"}


def test_the_judge_cli_plans_without_starting_anything(caplog):
    from recipes.sft_quickstart.decision_model.data_recipe.judge import run

    report = run.main(run.Config(rows="unused", out="unused", dry_run=True, generator_models="deepseek-ai/Some-Model"))

    assert [p["name"] for p in report["plan"]] == ["gpt-oss", "glm", "qwen"] and report["plan"][0]["scarce"]
    with pytest.raises(panel.SelfJudgingError):
        run.main(run.Config(rows="unused", out="unused", dry_run=True, generator_models="zai-org/GLM-5.3"))


def test_the_judge_cli_resumes_and_writes_votes(tmp_path, monkeypatch):
    from contextlib import contextmanager

    from recipes.sft_quickstart.decision_model.data_recipe.judge import run

    rows = [{"id": f"r{i}", "question": "q", "options": ["red", "blue"], "answer": "red"} for i in range(4)]
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "votes.jsonl").write_text(json.dumps({"id": "r0", "label": "red"}) + "\n")

    @contextmanager
    def fake_endpoints(client, specs, budget=None):
        yield {s.name: f"job-{s.name}" for s in specs}

    def fake_generate(client, job_id, renderer, conversations, **kwargs):
        answers = []
        for c in conversations:
            line = next(x for x in c[1]["content"].splitlines() if x.endswith(": red"))
            # Reasoning judges must reach a final answer, so the fake one always closes its thinking.
            answers.append(serving.Completion("</think>" + line[2], line[2], False, 5))
        return answers

    monkeypatch.setattr(run, "endpoints", fake_endpoints)
    monkeypatch.setattr(run, "generate", fake_generate)
    monkeypatch.setattr("recipes.utils.build_renderer", lambda *a, **k: (None, None, None))
    monkeypatch.setattr("recipes.utils.make_client", lambda *a, **k: object())

    counts = run.main(run.Config(rows=str(tmp_path / "rows.jsonl"), out=str(tmp_path / "votes.jsonl"), block=2))

    written = rows_module.read_jsonl(tmp_path / "votes.jsonl")
    assert counts["judged"] == 3 and [r["id"] for r in written] == ["r0", "r1", "r2", "r3"]
    assert all(r["label"] == "red" for r in written[1:])


# ─── Difficulty and gap ──────────────────────────────────────────────────────


def _pred(row, right):
    pred = "A" if right else "B"
    logprobs = {"A": 0.0, "B": -1.0} if right else {"A": -1.0, "B": 0.0}
    return {"id": row["id"], "gold": "A", "pred": pred, "keys": ["A", "B"], "logprobs": logprobs}


def test_difficulty_keeps_wrong_plus_equal_right_per_label_cut_to_the_minority_label():
    hard = [_row(i, "yes" if i < 12 else "no", fmt="hard") for i in range(20)]
    easy = [_row(100 + i, fmt="easy") for i in range(20)]
    # In "hard" the model misses 6 "yes" rows and 2 "no" rows (40% wrong); in "easy" it misses 1 of 20 (5%).
    wrong_ids = {f"r{i}" for i in range(6)} | {"r12", "r13"}
    preds = [_pred(r, r["id"] not in wrong_ids) for r in hard]
    preds += [_pred(r, r["id"] != "r100") for r in easy]

    kept, report = difficulty.filter_by_difficulty(hard + easy, preds)

    entry = report["formats"]["hard"]
    assert report["dropped_formats"] == ["easy"] and entry["wrong_rate"] == 0.4
    # yes: 6 wrong + 6 right, no: 2 wrong + 2 right, then both cut to 4; wrong rows are kept first.
    assert entry["label_mode"] == "equal_by_label" and entry["labels"] == {"yes": 4, "no": 4}
    assert {r["id"] for r in kept} >= {"r12", "r13"} and entry["kept_wrong"] == 6


def test_difficulty_falls_back_to_label_shares_when_a_label_has_no_errors():
    rows = [_row(i, "yes" if i < 12 else "no", fmt="hard") for i in range(20)]
    preds = [_pred(r, int(r["id"][1:]) >= 6) for r in rows]  # only "yes" rows are missed

    kept, report = difficulty.filter_by_difficulty(rows, preds)

    assert report["formats"]["hard"]["label_mode"] == "label_shares" and len(kept) == 12
    assert sum(r["answer"] == "no" for r in kept) == 5


def test_gap_ranks_benchmarks_by_weighted_points_with_cumulative_share():
    rows_a, rows_b, bench = [], [], {}
    for name, (acc_a, acc_b) in {"x": (0.5, 0.9), "y": (0.8, 0.9), "z": (0.9, 0.8)}.items():
        for i in range(20):
            rid = f"{name}{i}"
            bench[rid] = name
            rows_a.append({**_pred({"id": rid}, i < acc_a * 20), "group": rid})
            rows_b.append({**_pred({"id": rid}, i < acc_b * 20), "group": rid})

    table = gap.gap_table(rows_a, rows_b, bench, weights={"x": {"weight": 0.5, "area": "reasoning"},
                                                           "y": {"weight": 0.25, "area": "reasoning"},
                                                           "z": {"weight": 0.25, "area": "retrieval"}}, n_boot=200)

    names = [r["benchmark"] for r in table["benchmarks"]]
    assert names == ["x", "y", "z"]
    assert table["benchmarks"][0]["contribution"] == pytest.approx(20.0)
    assert table["total_points"] == pytest.approx(20.0 + 2.5 - 2.5)
    assert table["benchmarks"][0]["cumulative_share"] == pytest.approx(20 / 22.5)
    assert table["areas"] == {"reasoning": pytest.approx(22.5), "retrieval": pytest.approx(-2.5)}
    assert "| 1 | x | reasoning |" in gap.markdown(table)


def test_prepare_splits_data_recipe_rows_by_family():
    from recipes.sft_quickstart.decision_model.task import prepare_rows

    rows = [_row(i, family_id=f"fam{i // 4}") for i in range(40)]
    train, val = prepare_rows(rows, val_fraction=0.3, seed=1)

    assert {r["group"] for r in train}.isdisjoint({r["group"] for r in val})
    assert {r["group"] for r in val} <= {f"fam{i}" for i in range(10)}


def test_reruns_skip_a_judge_under_the_unparsed_threshold_and_duplicate_ids_are_refused():
    rows = [{"id": f"r{i}", "question": "q", "options": ["red", "blue"], "answer": "red"} for i in range(40)]
    judge = serving.EndpointSpec(name="j", model="Qwen/Qwen4-35B-A3B")
    calls = []

    def ask(j, todo, max_tokens):
        calls.append(len(todo))
        red = {r["id"]: next(k for k, v in panel.judge_view(r, "j")[2].items() if v == "red") for r in todo}
        return {i: ("?" if i == "r0" else key) for i, key in red.items()}

    result = panel.run_panel(rows, [judge], ask, rerun_threshold=0.03)
    assert calls == [40] and result.reruns == 0 and result.votes["r0"]["j"] is None
    with pytest.raises(ValueError, match="duplicate row ids"):
        panel.run_panel(rows + rows[:1], [judge], ask)


def test_shuffle_as_gives_two_judges_the_same_option_order():
    row = {"id": "r1", "question": "q", "options": ["a", "b", "c", "d", "e"], "answer": "a"}
    base = serving.EndpointSpec(name="base", model="Qwen/Qwen4-35B-A3B")
    tuned = serving.EndpointSpec(name="tuned", model="Qwen/Qwen4-35B-A3B", shuffle_as="base")

    assert panel.judge_conversation(row, base) == panel.judge_conversation(row, tuned)


def test_the_default_panel_uses_exact_permissively_licensed_model_ids():
    assert [j.model for j in panel.DEFAULT_PANEL] == ["openai/gpt-oss-120b", "zai-org/GLM-5.3-Flash", "Qwen/Qwen4-35B-A3B"]
    serving.check_models(panel.DEFAULT_PANEL)


def test_anchor_failures_count_as_failed_items():
    gold = {"a": "yes", "b": "no", "c": "yes", "d": "no"}

    out = anchor.score(gold, {"a": "yes", "b": None, "c": "yes"}, metric="agreement")

    assert out == {"metric": "agreement", "value": 0.5, "n": 4, "failed": 2}


def test_jsonl_reading_keeps_a_line_separator_inside_a_string(tmp_path):
    from recipes.sft_quickstart.decision_model.prepare import read_jsonl

    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps({"id": "a", "state": "one\u2028two"}, ensure_ascii=False) + "\n", encoding="utf-8")

    assert read_jsonl(path) == [{"id": "a", "state": "one\u2028two"}] == rows_module.read_jsonl(path)


def test_spot_checks_take_an_equal_share_per_distractor_source():
    rows = [_row(i, distractor_source="near_miss") for i in range(50)]
    rows += [_row(100 + i, distractor_source="model_wrong") for i in range(5)]

    sample = pipeline.spot_check_sample(rows, 10, seed=0)

    assert sorted(r["distractor_source"] for r in sample) == ["model_wrong"] * 5 + ["near_miss"] * 5
