from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import torch

from env.clinical import ClinicalEnvironment, PatientState
from training.parsing import parse_prediction
from training.prompts import format_user_prompt


@dataclass(frozen=True)
class ValuePrediction:
    hypothesis: str | None
    confidence: float | None
    value: float
    raw_completion: str


class StateEvaluator(Protocol):
    def evaluate(self, env: ClinicalEnvironment, state: PatientState) -> ValuePrediction:
        ...

    def evaluate_many(self, env: ClinicalEnvironment, states: list[PatientState]) -> list[ValuePrediction]:
        ...


def calibrated_leaf_value(
    hypothesis: str | None,
    confidence: float | None,
    label: str,
    malformed_value: float = -1.0,
    correctness_bonus: float = 0.0,
) -> float:
    if hypothesis is None or hypothesis == "unknown" or confidence is None:
        return malformed_value
    correct = hypothesis == label
    if correct:
        return confidence + correctness_bonus
    return -confidence


class FrozenDiagnosisEvaluator:
    """Leaf evaluator backed by the frozen stage-1 diagnosis/confidence model."""

    def __init__(
        self,
        model,
        tokenizer,
        max_prompt_length: int = 2048,
        max_completion_length: int = 128,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_prompt_length = max_prompt_length
        self.max_completion_length = max_completion_length

    def evaluate(self, env: ClinicalEnvironment, state: PatientState) -> ValuePrediction:
        prompt = format_user_prompt(self.tokenizer, env.render_prompt(state))
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_prompt_length,
            add_special_tokens=False,
        ).to(self.model.device)

        was_training = self.model.training
        self.model.eval()
        with torch.no_grad():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=self.max_completion_length,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        if was_training:
            self.model.train()

        completion_ids = generated[0, inputs["input_ids"].shape[1] :]
        completion = self.tokenizer.decode(completion_ids, skip_special_tokens=True)
        hypothesis, confidence = parse_prediction(completion)
        value = calibrated_leaf_value(hypothesis, confidence, state.label)
        return ValuePrediction(
            hypothesis=hypothesis,
            confidence=confidence,
            value=value,
            raw_completion=completion,
        )

    def evaluate_many(self, env: ClinicalEnvironment, states: list[PatientState]) -> list[ValuePrediction]:
        return [self.evaluate(env, state) for state in states]


class VLLMDiagnosisEvaluator:
    """Leaf evaluator backed by vLLM for fast frozen diagnosis/confidence generation."""

    def __init__(
        self,
        model_name: str,
        adapter_path: str,
        tokenizer,
        max_prompt_length: int = 4096,
        max_completion_length: int = 128,
        gpu_memory_utilization: float = 0.35,
        max_model_len: int = 4096,
        enforce_eager: bool = True,
        seed: int = 269,
    ) -> None:
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest

        self.tokenizer = tokenizer
        self.max_prompt_length = max_prompt_length
        self.sampling_params = SamplingParams(
            temperature=0.0,
            top_p=1.0,
            max_tokens=max_completion_length,
            skip_special_tokens=True,
        )
        self.lora_request = LoRARequest(
            lora_name="stage1_evaluator",
            lora_int_id=1,
            lora_path=str(Path(adapter_path)),
        )
        self.llm = LLM(
            model=model_name,
            tokenizer=model_name,
            trust_remote_code=True,
            dtype="bfloat16",
            enable_lora=True,
            max_lora_rank=8,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            max_seq_len_to_capture=max_model_len,
            enforce_eager=enforce_eager,
            seed=seed,
        )

    def evaluate(self, env: ClinicalEnvironment, state: PatientState) -> ValuePrediction:
        return self.evaluate_many(env, [state])[0]

    def evaluate_many(self, env: ClinicalEnvironment, states: list[PatientState]) -> list[ValuePrediction]:
        if not states:
            return []

        prompts = []
        for state in states:
            prompt = format_user_prompt(self.tokenizer, env.render_prompt(state))
            prompt_ids = self.tokenizer(
                prompt,
                truncation=True,
                max_length=self.max_prompt_length,
                add_special_tokens=False,
            )["input_ids"]
            prompts.append(self.tokenizer.decode(prompt_ids, skip_special_tokens=False))

        outputs = self.llm.generate(
            prompts,
            sampling_params=self.sampling_params,
            lora_request=self.lora_request,
            use_tqdm=False,
        )
        predictions = []
        for state, output in zip(states, outputs):
            completion = output.outputs[0].text if output.outputs else ""
            hypothesis, confidence = parse_prediction(completion)
            value = calibrated_leaf_value(hypothesis, confidence, state.label)
            predictions.append(
                ValuePrediction(
                    hypothesis=hypothesis,
                    confidence=confidence,
                    value=value,
                    raw_completion=completion,
                )
            )
        return predictions
