from typing import Any

import torch
from transformers import Trainer
from trl.trainer import GRPOTrainer
from trl.trainer.utils import selective_log_softmax

from training.loss_schedule import LossScheduler
from training.metrics import calculate_diagnosis_metrics
from training.parsing import normalize_diagnosis, parse_prediction
from training.prompts import format_user_prompt
from training.rewards import ConfidenceCalibrationReward


class DiagnosisConfidenceCollator:
    """Keep raw text fields so the trainer can build SFT or GRPO tensors."""

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, list[Any]]:
        return {key: [feature[key] for feature in features] for key in features[0]}


class DiagnosisConfidenceTrainer(GRPOTrainer):
    """LA-CDM-style custom GRPO trainer alternating SFT and confidence GRPO."""

    def __init__(
        self,
        *args,
        tokenizer,
        phase_steps: int,
        max_prompt_length: int,
        max_completion_length: int,
        num_generations: int,
        beta: float,
        loss_type: str,
        grpo_max_length: int,
        reward_func: ConfidenceCalibrationReward | None = None,
        **kwargs,
    ) -> None:
        kwargs.setdefault("processing_class", tokenizer)
        Trainer.__init__(self, *args, **kwargs)
        self._tokenizer = tokenizer
        self.loss_scheduler = LossScheduler(phase_steps)
        self.max_prompt_length = max_prompt_length
        self.max_completion_length = max_completion_length
        self.num_generations = num_generations
        self.beta = beta
        self.loss_type = loss_type
        self.grpo_max_length = grpo_max_length
        self.reward_func = reward_func or ConfidenceCalibrationReward()
        self._metrics: dict[str, list[float]] = {}
        self.train_preds: list[str | None] = []
        self.train_labels: list[str] = []
        self.train_ece_triplets: list[tuple[str | None, float | None, str]] = []

    def _zero_trainable_loss(self, model) -> torch.Tensor:
        for parameter in model.parameters():
            if parameter.requires_grad:
                return parameter.sum() * 0.0
        return torch.zeros((), device=model.device, requires_grad=True)

    def _append_metric(self, key: str, value: float) -> None:
        self._metrics.setdefault(key, []).append(float(value))

    def _left_pad_token_rows(self, rows: list[list[int]], device) -> dict[str, torch.Tensor]:
        max_length = max(len(row) for row in rows)
        input_ids = torch.full(
            (len(rows), max_length),
            fill_value=self._tokenizer.pad_token_id,
            dtype=torch.long,
            device=device,
        )
        attention_mask = torch.zeros((len(rows), max_length), dtype=torch.long, device=device)
        for idx, row in enumerate(rows):
            row_tensor = torch.tensor(row, dtype=torch.long, device=device)
            input_ids[idx, -len(row) :] = row_tensor
            attention_mask[idx, -len(row) :] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    def _prepare_inputs(self, inputs):
        return Trainer._prepare_inputs(self, inputs)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        phase = self.loss_scheduler.phase_for_step(self.state.global_step)
        if phase == "diagnosis_sft":
            loss = self._compute_sft_loss(model, inputs["prompt"], inputs["text"])
        else:
            loss = self._compute_confidence_grpo_loss(model, inputs["prompt"], inputs["condition"])

        if not loss.requires_grad:
            self._append_metric(f"skipped/{phase}_no_grad_loss", 1.0)
            loss = self._zero_trainable_loss(model)

        if return_outputs:
            return loss, {"phase": phase}
        return loss

    def _compute_sft_loss(self, model, prompts: list[str], texts: list[str]) -> torch.Tensor:
        input_rows = []
        label_rows = []
        attention_rows = []
        confidence_placeholder_id = self._tokenizer.encode("0", add_special_tokens=False)[0]
        eos_text = self._tokenizer.eos_token or ""

        for prompt, text in zip(prompts, texts):
            formatted_prompt = format_user_prompt(self._tokenizer, prompt)
            label = self._extract_label_from_text(prompt, text)
            label_suffix = f"Hypothesis: {label}\nConfidence: 0{eos_text}"

            prompt_ids = self._tokenizer(formatted_prompt, add_special_tokens=False)["input_ids"]
            prompt_ids = prompt_ids[-self.max_prompt_length :]
            label_ids = self._tokenizer(label_suffix, add_special_tokens=False)["input_ids"]

            row_ids = prompt_ids + label_ids
            row_labels = [-100] * len(prompt_ids) + list(label_ids)
            row_labels = [-100 if token_id == confidence_placeholder_id else target for token_id, target in zip(row_ids, row_labels)]

            input_rows.append(torch.tensor(row_ids, dtype=torch.long, device=model.device))
            label_rows.append(torch.tensor(row_labels, dtype=torch.long, device=model.device))
            attention_rows.append(torch.ones(len(row_ids), dtype=torch.long, device=model.device))

        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_rows,
            batch_first=True,
            padding_value=self._tokenizer.pad_token_id,
        )
        labels = torch.nn.utils.rnn.pad_sequence(
            label_rows,
            batch_first=True,
            padding_value=-100,
        )
        attention_mask = torch.nn.utils.rnn.pad_sequence(
            attention_rows,
            batch_first=True,
            padding_value=0,
        )
        if (labels != -100).sum().item() == 0:
            self._append_metric("skipped/diagnosis_sft_no_label_tokens", 1.0)
            return self._zero_trainable_loss(model)

        total_label_tokens = (labels != -100).sum().clamp_min(1)
        accumulated_loss = torch.zeros((), device=model.device)
        for row_idx in range(input_ids.size(0)):
            row_labels = labels[row_idx : row_idx + 1]
            row_label_tokens = (row_labels != -100).sum()
            if row_label_tokens.item() == 0:
                continue
            outputs = model(
                input_ids=input_ids[row_idx : row_idx + 1],
                attention_mask=attention_mask[row_idx : row_idx + 1],
                labels=row_labels,
                use_cache=False,
            )
            accumulated_loss = accumulated_loss + outputs.loss * (row_label_tokens / total_label_tokens)

        self._append_metric("loss/diagnosis_sft", float(accumulated_loss.detach().cpu()))
        return accumulated_loss

    def _compute_confidence_grpo_loss(
        self,
        model,
        prompts: list[str],
        conditions: list[str],
    ) -> torch.Tensor:
        valid_candidates: list[tuple[list[int], str, str]] = []
        formatted_prompts = [format_user_prompt(self._tokenizer, prompt) for prompt in prompts]

        was_training = model.training
        model.eval()
        with torch.no_grad():
            hypothesis_batch = self._tokenizer(
                formatted_prompts,
                return_tensors="pt",
                padding=True,
                padding_side="left",
                truncation=True,
                max_length=self.max_prompt_length,
                add_special_tokens=False,
            ).to(model.device)
            hypothesis_prompt_width = hypothesis_batch["input_ids"].shape[1]
            hypothesis_generated = model.generate(
                **hypothesis_batch,
                max_new_tokens=self.max_completion_length,
                do_sample=True,
                temperature=1.0,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=self._tokenizer.eos_token_id,
            )
            hypothesis_prompt_ids = [
                row[mask.bool()].tolist()
                for row, mask in zip(hypothesis_batch["input_ids"], hypothesis_batch["attention_mask"])
            ]

        for prompt_ids, condition, sequence in zip(hypothesis_prompt_ids, conditions, hypothesis_generated):
            completion_ids = sequence[hypothesis_prompt_width:]
            completion = self._tokenizer.decode(completion_ids, skip_special_tokens=True)
            hypothesis, confidence = parse_prediction(completion)
            hypothesis = normalize_diagnosis(hypothesis)

            self.train_preds.append(hypothesis)
            self.train_labels.append(condition)
            self.train_ece_triplets.append((hypothesis, confidence, condition))

            if hypothesis is None or hypothesis == "unknown":
                continue
            valid_candidates.append((prompt_ids, hypothesis.lower(), condition))

        self._append_metric(
            "confidence/valid_hypothesis_fraction",
            len(valid_candidates) / max(len(prompts), 1),
        )
        self._append_metric("confidence/valid_hypothesis_candidates", float(len(valid_candidates)))

        if not valid_candidates:
            if was_training:
                model.train()
            self._append_metric("skipped/confidence_no_valid_hypothesis", 1.0)
            return self._zero_trainable_loss(model)

        candidate_idx = int(torch.randint(len(valid_candidates), (1,), device=model.device).item())
        selected_prompt_ids, selected_hypothesis, selected_label = valid_candidates[candidate_idx]
        conf_suffix_ids = self._tokenizer(
            f"Hypothesis: {selected_hypothesis}\nConfidence: ",
            add_special_tokens=False,
        )["input_ids"]
        conf_prompt_ids = selected_prompt_ids + conf_suffix_ids
        conf_prompt_id_rows = [conf_prompt_ids] * self.num_generations
        conf_hypotheses = [selected_hypothesis]
        conf_labels = [selected_label]

        prompt_batch = self._left_pad_token_rows(conf_prompt_id_rows, model.device)
        prompt_width = prompt_batch["input_ids"].shape[1]

        with torch.no_grad():
            generated = model.generate(
                **prompt_batch,
                max_new_tokens=self.max_completion_length,
                do_sample=True,
                temperature=1.0,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=self._tokenizer.eos_token_id,
            )
        if was_training:
            model.train()

        completion_id_rows = []
        completion_masks = []
        completions: list[str] = []
        for sequence in generated:
            completion_ids = sequence[prompt_width:]
            completion_mask = torch.ones_like(completion_ids, dtype=torch.bool)
            if self._tokenizer.eos_token_id is not None:
                eos_positions = (completion_ids == self._tokenizer.eos_token_id).nonzero(as_tuple=False)
                if eos_positions.numel() > 0:
                    completion_mask[eos_positions[0].item() + 1 :] = False
            completion_id_rows.append(completion_ids)
            completion_masks.append(completion_mask)
            completions.append(self._tokenizer.decode(completion_ids[completion_mask], skip_special_tokens=True))

        reward_values: list[float] = []
        for group_idx, (hypothesis, label) in enumerate(zip(conf_hypotheses, conf_labels)):
            start = group_idx * self.num_generations
            end = start + self.num_generations
            reward_values.extend(
                self.reward_func(
                    completions=completions[start:end],
                    hypothesis=hypothesis,
                    label=label,
                )
            )
        rewards = torch.tensor(reward_values, dtype=torch.float32, device=model.device)
        self._append_metric("rewards/confidence", float(rewards.mean().detach().cpu()))
        rewards_grouped = rewards.view(len(conf_hypotheses), self.num_generations)
        advantages = rewards_grouped - rewards_grouped.mean(dim=1, keepdim=True)
        reward_std = rewards_grouped.std(dim=1, keepdim=True)
        self._append_metric("reward_std/confidence", float(reward_std.mean().detach().cpu()))
        advantages = advantages / (reward_std + 1e-4)
        advantages = advantages.reshape(-1).detach()

        completion_ids_padded = torch.nn.utils.rnn.pad_sequence(
            completion_id_rows,
            batch_first=True,
            padding_value=self._tokenizer.pad_token_id,
        )
        completion_mask_padded = torch.nn.utils.rnn.pad_sequence(
            completion_masks,
            batch_first=True,
            padding_value=False,
        ).to(model.device)
        prompt_ids = prompt_batch["input_ids"]
        input_ids = torch.cat([prompt_ids, completion_ids_padded], dim=1)
        prompt_mask = prompt_batch["attention_mask"].bool()
        attention_mask = torch.cat([prompt_mask, completion_mask_padded], dim=1).long()

        per_token_logps = self._completion_token_logps(
            model,
            input_ids,
            attention_mask,
            logits_to_keep=completion_ids_padded.size(1),
        )
        if not per_token_logps.requires_grad:
            self._append_metric("skipped/confidence_no_grad_logps", 1.0)
            return self._zero_trainable_loss(model)
        ref_per_token_logps = self._reference_completion_token_logps(
            model,
            input_ids,
            attention_mask,
            logits_to_keep=completion_ids_padded.size(1),
        )

        per_token_kl = torch.exp(ref_per_token_logps - per_token_logps) - (ref_per_token_logps - per_token_logps) - 1
        valid_kl = per_token_kl[completion_mask_padded]
        if valid_kl.numel() > 0:
            self._append_metric("kl/confidence", float(valid_kl.mean().detach().cpu()))
        per_token_loss = torch.exp(per_token_logps - per_token_logps.detach()) * advantages.unsqueeze(1)
        per_token_loss = -(per_token_loss - self.beta * per_token_kl)
        if self.loss_type == "grpo":
            token_counts = completion_mask_padded.sum(dim=1).clamp_min(1)
            loss = ((per_token_loss * completion_mask_padded).sum(dim=1) / token_counts).mean()
        elif self.loss_type == "dr_grpo":
            loss = (per_token_loss * completion_mask_padded).sum() / (per_token_loss.size(0) * self.grpo_max_length)
        else:
            raise ValueError(f"Invalid loss_type: {self.loss_type}")
        self._append_metric("loss/confidence_grpo", float(loss.detach().cpu()))
        return loss

    def _extract_label_from_text(self, prompt: str, text: str) -> str:
        if text.startswith(prompt):
            label_suffix = text[len(prompt) :]
        else:
            label_suffix = text
        prediction, _ = parse_prediction(label_suffix)
        label = normalize_diagnosis(prediction)
        if label is None or label == "unknown":
            raise ValueError("Unable to recover label from SFT example text.")
        return label

    def _record_predictions(self, completions: list[str], labels: list[str]) -> None:
        for completion, label in zip(completions, labels):
            prediction, confidence = parse_prediction(completion)
            self.train_preds.append(prediction)
            self.train_labels.append(label)
            self.train_ece_triplets.append((prediction, confidence, label))

    def _per_token_logps(self, model, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
        logits = logits[:, :-1, :]
        target_ids = input_ids[:, 1:]
        return torch.log_softmax(logits, dim=-1).gather(2, target_ids.unsqueeze(-1)).squeeze(-1)

    def _completion_token_logps(
        self,
        model,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        logits_to_keep: int,
    ) -> torch.Tensor:
        if logits_to_keep == 0:
            return torch.zeros(input_ids.size(0), 0, device=input_ids.device)
        logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            logits_to_keep=logits_to_keep + 1,
            use_cache=False,
        ).logits
        logits = logits[:, :-1, :]
        target_ids = input_ids[:, -logits_to_keep:]
        logits = logits[:, -logits_to_keep:]
        return selective_log_softmax(logits, target_ids)

    def _reference_per_token_logps(
        self,
        model,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        with torch.no_grad():
            if hasattr(model, "disable_adapter"):
                with model.disable_adapter():
                    return self._per_token_logps(model, input_ids, attention_mask)
            return self._per_token_logps(model, input_ids, attention_mask).detach()

    def _reference_completion_token_logps(
        self,
        model,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        logits_to_keep: int,
    ) -> torch.Tensor:
        with torch.no_grad():
            if hasattr(model, "disable_adapter"):
                with model.disable_adapter():
                    return self._completion_token_logps(model, input_ids, attention_mask, logits_to_keep)
            return self._completion_token_logps(model, input_ids, attention_mask, logits_to_keep).detach()

    def log(self, logs: dict[str, float], start_time=None) -> None:
        averaged = {
            key: sum(values) / len(values)
            for key, values in self._metrics.items()
            if values
        }
        logs = {**logs, **averaged}

        if self.train_preds:
            diagnosis_metrics = calculate_diagnosis_metrics(
                predictions=self.train_preds,
                labels=self.train_labels,
                ece_triplets=self.train_ece_triplets,
            )
            logs.update(diagnosis_metrics)
            self.train_preds.clear()
            self.train_labels.clear()
            self.train_ece_triplets.clear()

        super().log(logs, start_time)
        self._metrics.clear()
