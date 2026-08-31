from dataclasses import dataclass

import torch

from env.clinical import ClinicalEnvironment, PatientState, STOP_ACTION
from training.prompts import format_user_prompt


@dataclass(frozen=True)
class PolicyDecision:
    action: str | None
    raw_completion: str


class PlannerPolicy:
    def rank_actions(self, env: ClinicalEnvironment, state: PatientState, actions: list[str]) -> list[str]:
        raise NotImplementedError

    def action_priors(self, env: ClinicalEnvironment, state: PatientState, actions: list[str]) -> dict[str, float]:
        ranked = self.rank_actions(env, state, actions)
        if not ranked:
            return _uniform_priors(actions)
        scores = {action: float(len(ranked) - idx) for idx, action in enumerate(ranked) if action in actions}
        for action in actions:
            scores.setdefault(action, 1e-6)
        return _normalize_scores(scores)

    def choose_action(self, env: ClinicalEnvironment, state: PatientState) -> PolicyDecision:
        ranked = self.rank_actions(env, state, env.available_actions(state))
        return PolicyDecision(action=ranked[0] if ranked else STOP_ACTION, raw_completion="")


def _uniform_priors(actions: list[str]) -> dict[str, float]:
    if not actions:
        return {}
    probability = 1.0 / len(actions)
    return {action: probability for action in actions}


def _normalize_scores(scores: dict[str, float]) -> dict[str, float]:
    total = sum(max(value, 0.0) for value in scores.values())
    if total <= 0:
        return _uniform_priors(list(scores))
    return {action: max(value, 0.0) / total for action, value in scores.items()}


class RandomPlannerPolicy(PlannerPolicy):
    def __init__(self, seed: int = 269) -> None:
        import random

        self.rng = random.Random(seed)

    def rank_actions(self, env: ClinicalEnvironment, state: PatientState, actions: list[str]) -> list[str]:
        ranked = list(actions)
        self.rng.shuffle(ranked)
        return ranked

    def action_priors(self, env: ClinicalEnvironment, state: PatientState, actions: list[str]) -> dict[str, float]:
        return _uniform_priors(actions)

    def choose_action(self, env: ClinicalEnvironment, state: PatientState) -> PolicyDecision:
        actions = env.available_actions(state)
        if not actions:
            return PolicyDecision(action=STOP_ACTION, raw_completion="")
        return PolicyDecision(action=self.rng.choice(actions), raw_completion="")


class LMPlannerPolicy(PlannerPolicy):
    def __init__(
        self,
        model,
        tokenizer,
        max_prompt_length: int = 1024,
        max_completion_length: int = 64,
        top_k: int = 5,
        prior_temperature: float = 1.0,
        prior_length_normalize: bool = True,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_prompt_length = max_prompt_length
        self.max_completion_length = max_completion_length
        self.top_k = top_k
        self.prior_temperature = max(prior_temperature, 1e-6)
        self.prior_length_normalize = prior_length_normalize
        self._prior_cache: dict[tuple[int, tuple[str, ...], tuple[str, ...]], dict[str, float]] = {}

    def _generate_completion(self, env: ClinicalEnvironment, state: PatientState) -> str:
        prompt = format_user_prompt(self.tokenizer, env.render_planner_prompt(state))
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
        return self.tokenizer.decode(completion_ids, skip_special_tokens=True)

    def choose_action(self, env: ClinicalEnvironment, state: PatientState) -> PolicyDecision:
        completion = self._generate_completion(env, state)
        action = env.parse_planner_action(completion, state)
        if action is None:
            action = STOP_ACTION
        return PolicyDecision(action=action, raw_completion=completion)

    def rank_actions(self, env: ClinicalEnvironment, state: PatientState, actions: list[str]) -> list[str]:
        decision = self.choose_action(env, state)
        if decision.action is None:
            return list(actions)
        prioritized = [decision.action]
        for action in actions:
            if action != decision.action:
                prioritized.append(action)
        if STOP_ACTION in actions and STOP_ACTION not in prioritized:
            prioritized.append(STOP_ACTION)
        return prioritized[: max(self.top_k, 1)]

    def action_priors(self, env: ClinicalEnvironment, state: PatientState, actions: list[str]) -> dict[str, float]:
        if not actions:
            return {}
        cache_key = (int(state.row.name), state.observed_tests, tuple(actions))
        if cache_key in self._prior_cache:
            return dict(self._prior_cache[cache_key])

        prompt = format_user_prompt(self.tokenizer, env.render_planner_prompt(state))
        prompt_ids = self.tokenizer(
            prompt,
            truncation=True,
            max_length=self.max_prompt_length,
            add_special_tokens=False,
        )["input_ids"]
        action_scores = {}
        was_training = self.model.training
        self.model.eval()
        with torch.no_grad():
            for action in actions:
                label_ids = self.tokenizer(
                    "\n" + env.render_planner_target(action),
                    add_special_tokens=False,
                )["input_ids"]
                if not label_ids:
                    action_scores[action] = float("-inf")
                    continue
                input_ids = torch.tensor([prompt_ids + label_ids], dtype=torch.long, device=self.model.device)
                attention_mask = torch.ones_like(input_ids)
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                logits = outputs.logits[:, :-1, :]
                target_ids = input_ids[:, 1:]
                label_start = max(len(prompt_ids) - 1, 0)
                label_logps = torch.log_softmax(logits[:, label_start:, :], dim=-1)
                label_targets = target_ids[:, label_start:]
                token_logps = label_logps.gather(2, label_targets.unsqueeze(-1)).squeeze(-1)
                score = token_logps.sum()
                if self.prior_length_normalize:
                    score = score / max(token_logps.numel(), 1)
                action_scores[action] = float(score.detach().cpu())
        if was_training:
            self.model.train()

        finite_scores = [score for score in action_scores.values() if score != float("-inf")]
        if not finite_scores:
            priors = _uniform_priors(actions)
        else:
            max_score = max(finite_scores)
            weights = {
                action: torch.exp(torch.tensor((score - max_score) / self.prior_temperature)).item()
                if score != float("-inf")
                else 0.0
                for action, score in action_scores.items()
            }
            priors = _normalize_scores(weights)
        self._prior_cache[cache_key] = dict(priors)
        return priors
