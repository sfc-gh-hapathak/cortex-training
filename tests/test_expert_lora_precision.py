"""Expert LoRA is refused at job creation for an Inkling 2 whose sampler serves its experts in 8 bits."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from cortex_training.client import peft as client_peft
from cortex_training.client.core import SubJobConfig, _validate_raw_sub_job_configs

REPO_ROOT = Path(__file__).resolve().parents[1]
INKLING_DIR = REPO_ROOT / "model-catalog" / "models" / "inkling-2-small-mxfp8"
INKLING = "thinkingmachines/Inkling-2-Small-MXFP8"
INKLING_NVFP4 = "test/Inkling-2-Small-NVFP4"
INKLING_BF16 = "test/Inkling-2-Small-BF16"
EXPERT_LORA = {
    "peft_type": "Lora",
    "r": 16,
    "lora_alpha": 32,
    "target_modules": ["wq_du", "wv_dv"],
    "target_parameters": ["experts.w1", "experts.w2", "experts.w3"],
}
ATTENTION_LORA = {"peft_type": "Lora", "r": 16, "lora_alpha": 32, "target_modules": ["wq_du", "wv_dv"]}


@pytest.fixture(autouse=True)
def _other_inkling_precisions(monkeypatch):
    # The catalog has only the MXFP8 checkpoint; these entries stand for an NVFP4 and a BF16 one.
    table = dict(client_peft.INKLING2_SERVED_QUANTIZATION)
    table[INKLING_NVFP4] = {"quant_method": "modelopt", "quant_algo": "NVFP4"}
    table[INKLING_BF16] = {}
    monkeypatch.setattr(client_peft, "INKLING2_SERVED_QUANTIZATION", table)


def _sampling(model_name, peft_config):
    return SubJobConfig.sampling_job(
        model_name=model_name, max_seq_len=4096, n_gpus=8, extra_sampling={"peft_config": copy.deepcopy(peft_config)}
    )


def _training(model_name, peft_config):
    return SubJobConfig.training_job(
        model_name=model_name,
        optimizer={"name": "AdamW", "lr": 1e-4},
        max_seq_len=4096,
        train_batch_size=4,
        n_gpus=8,
        extra_training={"peft_config": copy.deepcopy(peft_config)},
    )


def _raw(model_name, peft_config, job_type="sampling"):
    key = "training_config" if job_type == "training" else "inference_config"
    return [{"job_type": job_type, "model_name": model_name, key: {"peft_config": copy.deepcopy(peft_config)}}]


@pytest.mark.parametrize(("model_name", "precision"), [(INKLING, "MXFP8"), (INKLING_NVFP4, "NVFP4")])
@pytest.mark.parametrize("build", [_sampling, _training])
def test_typed_sub_job_refuses_8bit_expert_lora(build, model_name, precision):
    with pytest.raises(ValidationError) as exc:
        build(model_name, EXPERT_LORA)
    message = str(exc.value)
    assert model_name in message
    assert precision in message
    assert "experts.w1" in message and "experts.w3" in message
    assert "BF16-served experts" in message
    assert "attention-only targets (target_modules) are accepted" in message


@pytest.mark.parametrize(("model_name", "precision"), [(INKLING, "MXFP8"), (INKLING_NVFP4, "NVFP4")])
@pytest.mark.parametrize("job_type", ["sampling", "training"])
def test_raw_body_refuses_8bit_expert_lora(job_type, model_name, precision):
    with pytest.raises(ValueError, match=rf"{model_name}.*{precision}.*BF16-served experts"):
        _validate_raw_sub_job_configs(_raw(model_name, EXPERT_LORA, job_type))


@pytest.mark.parametrize("model_name", [INKLING, INKLING_NVFP4])
def test_attention_only_inkling_lora_is_accepted(model_name):
    assert _sampling(model_name, ATTENTION_LORA).to_wire()["inference_config"]["peft_config"]["target_modules"] == [
        "wq_du",
        "wv_dv",
    ]
    _training(model_name, ATTENTION_LORA)
    _validate_raw_sub_job_configs(_raw(model_name, ATTENTION_LORA))


def test_bf16_inkling_expert_lora_is_accepted():
    peft = _sampling(INKLING_BF16, EXPERT_LORA).to_wire()["inference_config"]["peft_config"]
    assert peft["target_parameters"] == ["experts.w1", "experts.w2", "experts.w3"]
    _training(INKLING_BF16, EXPERT_LORA)
    _validate_raw_sub_job_configs(_raw(INKLING_BF16, EXPERT_LORA, "training"))


def test_qwen_lora_config_is_unchanged():
    qwen = {"peft_type": "Lora", "r": 16, "target_modules": ["q_proj"], "target_parameters": ["mlp.experts.w1"]}
    peft = _sampling("Qwen/Qwen3-VL-30B-A3B-Instruct", qwen).to_wire()["inference_config"]["peft_config"]
    assert peft == client_peft.normalize_lora_peft_config(qwen, location="sampling.extra.peft_config")
    body = _raw("Qwen/Qwen3-VL-30B-A3B-Instruct", qwen)
    _validate_raw_sub_job_configs(body)
    assert body[0]["inference_config"]["peft_config"] == peft


@pytest.mark.parametrize(
    "path",
    sorted(INKLING_DIR.glob("*/*-lora.json")),
    ids=lambda path: f"{path.parent.name}/{path.name}",
)
def test_catalog_inkling_lora_files_are_refused(path):
    # Flips when the catalog's Inkling 2 LoRA files drop their expert target_parameters.
    body = json.loads(path.read_text())
    with pytest.raises(ValueError, match=r"MXFP8.*BF16-served experts"):
        _validate_raw_sub_job_configs(body["sub_job_configs"])
