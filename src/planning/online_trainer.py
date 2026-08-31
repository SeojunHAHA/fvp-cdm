import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.optim import AdamW

from data.dataset import resolve_path
from env.clinical import ClinicalEnvironment, STOP_ACTION
from planning.mcts import MCTSConfig, MCTSPlanner, SearchResult
from planning.policy import LMPlannerPolicy
from planning.value import FrozenDiagnosisEvaluator, VLLMDiagnosisEvaluator
from run_utils import build_output_dir, log_event, write_json
from training.modeling import load_frozen_model, load_model, load_tokenizer
from training.prompts import format_user_prompt


@dataclass
class OnlinePlannerResult:
    output_dir: Path
    final_model_dir: Path
    num_updates: int


def _target_distribution(
    result: SearchResult,
    source: str,
    temperature: float,
    stop_target_boost: float = 1.0,
) -> dict[str, float]:
    raw = result.action_visits if source.lower() == "visits" else result.action_q_values
    raw = {str(action): float(value) for action, value in raw.items()}
    if not raw:
        return {result.best_action: 1.0}

    temperature = max(float(temperature), 1e-6)
    if source.lower() == "visits":
        weights = {action: max(value, 0.0) ** (1.0 / temperature) for action, value in raw.items()}
    else:
        max_value = max(raw.values())
        weights = {action: math.exp((value - max_value) / temperature) for action, value in raw.items()}
    if STOP_ACTION in weights and stop_target_boost > 1.0:
        weights[STOP_ACTION] *= float(stop_target_boost)

    total = sum(weights.values())
    if total <= 0:
        probability = 1.0 / len(raw)
        return {action: probability for action in raw}
    return {action: value / total for action, value in weights.items()}


def _action_logprob(
    model,
    tokenizer,
    prompt: str,
    action_text: str,
    max_prompt_length: int,
    length_normalize: bool,
) -> torch.Tensor:
    formatted_prompt = format_user_prompt(tokenizer, prompt)
    prompt_ids = tokenizer(formatted_prompt, add_special_tokens=False)["input_ids"]
    prompt_ids = prompt_ids[-max_prompt_length:]
    label_ids = tokenizer("\n" + action_text, add_special_tokens=False)["input_ids"]

    input_ids = torch.tensor([prompt_ids + label_ids], dtype=torch.long, device=model.device)
    attention_mask = torch.ones_like(input_ids)
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = outputs.logits[:, :-1, :]
    target_ids = input_ids[:, 1:]
    label_start = max(len(prompt_ids) - 1, 0)
    label_logits = logits[:, label_start:, :]
    label_targets = target_ids[:, label_start:]
    token_logps = torch.log_softmax(label_logits, dim=-1).gather(2, label_targets.unsqueeze(-1)).squeeze(-1)
    logprob = token_logps.sum()
    if length_normalize:
        logprob = logprob / max(token_logps.numel(), 1)
    return logprob


def _planner_loss(
    model,
    tokenizer,
    env: ClinicalEnvironment,
    prompt: str,
    target_probs: dict[str, float],
    max_prompt_length: int,
    length_normalize: bool,
    stop_loss_weight: float = 1.0,
) -> torch.Tensor:
    losses = []
    for action, probability in target_probs.items():
        if probability <= 0:
            continue
        action_text = env.render_planner_target(action)
        logprob = _action_logprob(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            action_text=action_text,
            max_prompt_length=max_prompt_length,
            length_normalize=length_normalize,
        )
        action_weight = float(stop_loss_weight) if action == STOP_ACTION else 1.0
        losses.append(-float(probability) * action_weight * logprob)
    if not losses:
        return _zero_trainable_loss(model)
    return torch.stack(losses).sum()


def _zero_trainable_loss(model) -> torch.Tensor:
    loss = None
    for parameter in model.parameters():
        if parameter.requires_grad:
            value = parameter.sum() * 0.0
            loss = value if loss is None else loss + value
    if loss is None:
        return torch.tensor(0.0, device=model.device, requires_grad=True)
    return loss


def run_online_planner_training(cfg, project_root: Path, run_stamp: str | None = None) -> OnlinePlannerResult:
    if not cfg.planning.evaluator_model_path:
        raise ValueError("planning.evaluator_model_path is required for online planner training.")

    output_root, run_stamp = build_output_dir(
        cfg.planning.planner_output_dir,
        project_root,
        cfg.planning.timestamp_output_dir,
        run_stamp=run_stamp,
    )
    log_event(f"[Stage 2] online_planner_output_dir={output_root}")

    train_file = resolve_path(cfg.data.train_data_file, project_root)
    mapping_file = resolve_path(cfg.data.lab_test_mapping_file, project_root)
    evaluator_path = Path(resolve_path(cfg.planning.evaluator_model_path, project_root))

    evaluator_tokenizer_source = (
        str(evaluator_path) if (evaluator_path / "tokenizer_config.json").exists() else cfg.model.model_name
    )
    evaluator_tokenizer = load_tokenizer(evaluator_tokenizer_source)
    evaluator_model = None
    if cfg.planning.evaluator_backend.lower() == "hf":
        evaluator_model = load_frozen_model(cfg.model, cfg.training, adapter_path=str(evaluator_path))
        evaluator_model.eval()
        for parameter in evaluator_model.parameters():
            parameter.requires_grad_(False)

    planner_tokenizer = load_tokenizer(cfg.model.model_name)
    planner_model = load_model(cfg.model, cfg.training)
    if cfg.training.gradient_checkpointing and hasattr(planner_model, "gradient_checkpointing_enable"):
        planner_model.gradient_checkpointing_enable()
    planner_model.train()

    optimizer = AdamW(
        [parameter for parameter in planner_model.parameters() if parameter.requires_grad],
        lr=cfg.planning.planner_learning_rate,
    )
    gradient_accumulation_steps = max(int(cfg.planning.planner_gradient_accumulation_steps), 1)
    pending_grad_steps = 0
    optimizer.zero_grad(set_to_none=True)

    env = ClinicalEnvironment(
        data_file=train_file,
        lab_test_mapping_file=mapping_file,
        hypothesis_prompt_file=resolve_path(cfg.data.hypothesis_prompt_file, project_root),
        planner_prompt_file=resolve_path(cfg.data.planner_prompt_file, project_root),
        max_state_chars=cfg.data.max_state_chars,
    )
    if cfg.planning.evaluator_backend.lower() == "vllm":
        evaluator = VLLMDiagnosisEvaluator(
            model_name=cfg.model.model_name,
            adapter_path=str(evaluator_path),
            tokenizer=evaluator_tokenizer,
            max_prompt_length=cfg.training.max_prompt_length,
            max_completion_length=cfg.training.max_completion_length,
            gpu_memory_utilization=cfg.planning.vllm_gpu_memory_utilization,
            max_model_len=cfg.planning.vllm_max_model_len,
            enforce_eager=cfg.planning.vllm_enforce_eager,
            seed=cfg.training.seed,
        )
    else:
        evaluator = FrozenDiagnosisEvaluator(
            model=evaluator_model,
            tokenizer=evaluator_tokenizer,
            max_prompt_length=cfg.training.max_prompt_length,
            max_completion_length=cfg.training.max_completion_length,
        )
    policy = LMPlannerPolicy(
        model=planner_model,
        tokenizer=planner_tokenizer,
        max_prompt_length=cfg.training.max_prompt_length,
        max_completion_length=cfg.planning.planner_max_completion_length,
        top_k=cfg.planning.max_branching_actions,
        prior_temperature=cfg.planning.prior_temperature,
        prior_length_normalize=cfg.planning.prior_length_normalize,
    )
    mcts = MCTSPlanner(
        env=env,
        evaluator=evaluator,
        prior_policy=policy,
        rollout_policy=policy if cfg.planning.rollout_use_mcts_action else None,
        config=MCTSConfig(
            simulations=cfg.planning.simulations,
            horizon=cfg.planning.horizon,
            selection_strategy=cfg.planning.selection_strategy,
            exploration_weight=cfg.planning.exploration_weight,
            puct_constant=cfg.planning.puct_constant,
            prior_temperature=cfg.planning.prior_temperature,
            prior_epsilon=cfg.planning.prior_epsilon,
            step_penalty=cfg.planning.step_penalty,
            max_branching_actions=cfg.planning.max_branching_actions,
            min_observed_tests=cfg.planning.min_observed_tests,
            root_action_selection=cfg.planning.root_action_selection,
            root_stop_margin=cfg.planning.root_stop_margin,
            eval_batch_size=cfg.planning.eval_batch_size,
            seed=cfg.training.seed,
        ),
    )

    max_updates = cfg.planning.online_max_updates
    metrics_path = output_root / "online_metrics.jsonl"
    updates = 0
    stop_training = False

    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        for epoch_idx in range(max(int(cfg.planning.online_num_epochs), 1)):
            if stop_training:
                break
            for patient_index in range(len(env.data)):
                if max_updates is not None and updates >= max_updates:
                    stop_training = True
                    break
                state = env.reset(patient_index, observed_tests=())

                rollout_step_limit = cfg.planning.rollout_max_steps
                while rollout_step_limit is None or state.rollout_step <= rollout_step_limit:
                    if max_updates is not None and updates >= max_updates:
                        stop_training = True
                        break
                    if state.stopped:
                        break

                    # Prior calls must see the current planner; clear stale priors after each update.
                    policy._prior_cache.clear()
                    result = mcts.search(state)
                    prompt = env.render_planner_prompt(state)
                    target_probs = _target_distribution(
                        result,
                        source=cfg.planning.planner_target_distribution,
                        temperature=cfg.planning.planner_target_temperature,
                        stop_target_boost=cfg.planning.stop_target_boost,
                    )

                    planner_model.train()
                    loss = _planner_loss(
                        model=planner_model,
                        tokenizer=planner_tokenizer,
                        env=env,
                        prompt=prompt,
                        target_probs=target_probs,
                        max_prompt_length=cfg.training.max_prompt_length,
                        length_normalize=cfg.planning.planner_loss_length_normalize,
                        stop_loss_weight=cfg.planning.stop_loss_weight,
                    )
                    (loss / gradient_accumulation_steps).backward()
                    pending_grad_steps += 1
                    if pending_grad_steps >= gradient_accumulation_steps:
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        pending_grad_steps = 0

                    next_state = env.step(state, result.best_action)
                    diagnosis = evaluator.evaluate(env, next_state)
                    diagnosis_correct = diagnosis.hypothesis == next_state.label

                    updates += 1
                    row = {
                        "update": updates,
                        "epoch": epoch_idx + 1,
                        "patient_index": patient_index,
                        "patient_id": str(state.row["Patient ID"]),
                        "condition": state.label,
                        "rollout_step": state.rollout_step,
                        "observed_tests": list(state.observed_tests),
                        "best_action": result.best_action,
                        "action_visits": result.action_visits,
                        "action_q_values": result.action_q_values,
                        "target_probs": target_probs,
                        "loss": float(loss.detach().cpu()),
                        "root_visits": result.root_visits,
                        "next_observed_tests": list(next_state.observed_tests),
                        "stopped": next_state.stopped,
                        "diagnosis_prediction": diagnosis.hypothesis,
                        "diagnosis_confidence": diagnosis.confidence,
                        "diagnosis_value": diagnosis.value,
                        "diagnosis_correct": diagnosis_correct,
                    }
                    metrics_file.write(json.dumps(row, ensure_ascii=False) + "\n")
                    metrics_file.flush()

                    if updates % max(cfg.planning.online_logging_steps, 1) == 0:
                        verdict = "OK" if diagnosis_correct else "WRONG"
                        log_event(
                            "[Stage 2][online] "
                            f"epoch={epoch_idx + 1}"
                            f" patient={patient_index + 1}/{len(env.data)}"
                            f" update={updates}"
                            f" loss={row['loss']:.4f}"
                            f" action={result.best_action}"
                            f" tests={len(next_state.observed_tests)}"
                            f" pred={diagnosis.hypothesis}"
                            f" label={next_state.label}"
                            f" conf={diagnosis.confidence}"
                            f" value={diagnosis.value:.4f}"
                            f" {verdict}"
                        )
                    if updates % max(cfg.planning.online_save_steps, 1) == 0:
                        checkpoint_dir = output_root / f"checkpoint-{updates}"
                        planner_model.save_pretrained(str(checkpoint_dir))
                        planner_tokenizer.save_pretrained(str(checkpoint_dir))

                    state = next_state
                    if result.best_action == STOP_ACTION:
                        break

    if pending_grad_steps:
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    final_dir = output_root / "final"
    planner_model.save_pretrained(str(final_dir))
    planner_tokenizer.save_pretrained(str(final_dir))
    write_json(
        output_root / "run_info.json",
        {
            "stage": "stage2_online_mcts_planner",
            "run_stamp": run_stamp,
            "output_dir": str(output_root),
            "final_model_dir": str(final_dir),
            "num_updates": updates,
            "num_patients": len(env.data),
            "online_num_epochs": cfg.planning.online_num_epochs,
            "online_max_updates": cfg.planning.online_max_updates,
            "evaluator_model_path": str(evaluator_path),
            "simulations": cfg.planning.simulations,
            "horizon": cfg.planning.horizon,
            "selection_strategy": cfg.planning.selection_strategy,
            "step_penalty": cfg.planning.step_penalty,
            "eval_batch_size": cfg.planning.eval_batch_size,
            "target_distribution": cfg.planning.planner_target_distribution,
            "target_temperature": cfg.planning.planner_target_temperature,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "root_stop_margin": cfg.planning.root_stop_margin,
            "stop_target_boost": cfg.planning.stop_target_boost,
            "stop_loss_weight": cfg.planning.stop_loss_weight,
            "planner_max_completion_length": cfg.planning.planner_max_completion_length,
        },
    )
    log_event(f"[Stage 2][online] finished updates={updates}")
    return OnlinePlannerResult(output_dir=output_root, final_model_dir=final_dir, num_updates=updates)
