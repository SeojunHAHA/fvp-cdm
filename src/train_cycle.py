import argparse
import math
from dataclasses import dataclass
from pathlib import Path

from transformers import TrainerCallback, TrainingArguments
from transformers import set_seed

from config import load_config
from data.dataset import ResampledStateDataset, build_hf_dataset, resolve_path
from run_utils import build_output_dir, log_event, write_json
from training.combined_trainer import DiagnosisConfidenceCollator, DiagnosisConfidenceTrainer
from training.evaluation import evaluate_diagnosis_confidence
from training.modeling import load_model, load_tokenizer
from training.preflight import run_stage1_preflight
from training.rewards import ConfidenceCalibrationReward


@dataclass
class Stage1Result:
    output_dir: Path
    final_model_dir: Path
    model: object
    tokenizer: object
    metrics: dict


class ResampleStatesCallback(TrainerCallback):
    def __init__(self, dataset) -> None:
        self.dataset = dataset

    def on_epoch_begin(self, args, state, control, **kwargs):
        epoch = int(state.epoch or 0)
        self.dataset.set_epoch(epoch)
        log_event(f"[Stage 1] resampling train states for epoch={epoch}")
        return control


def run_stage1(
    cfg,
    project_root: Path,
    config_path: str = "",
    run_stamp: str | None = None,
    resume_from_checkpoint: str | None = None,
) -> Stage1Result:
    set_seed(cfg.training.seed)

    train_file = resolve_path(cfg.data.train_data_file, project_root)
    mapping_file = resolve_path(cfg.data.lab_test_mapping_file, project_root)
    hypothesis_prompt_file = resolve_path(cfg.data.hypothesis_prompt_file, project_root)
    output_root, run_stamp = build_output_dir(
        cfg.training.output_dir,
        project_root,
        cfg.training.timestamp_output_dir,
        run_stamp=run_stamp,
    )
    log_event(f"[Stage 1] output_dir={output_root}")
    write_json(
        output_root / "run_info.json",
        {
            "stage": "stage1_diagnosis_confidence",
            "run_stamp": run_stamp,
            "output_dir": str(output_root),
            "config": config_path,
        },
    )

    tokenizer = load_tokenizer(cfg.model.model_name)
    model = load_model(cfg.model, cfg.training)

    callbacks = []
    if cfg.training.resample_states_each_epoch:
        dataset = ResampledStateDataset(
            data_file=train_file,
            lab_test_mapping_file=mapping_file,
            hypothesis_prompt_file=hypothesis_prompt_file,
            seed=cfg.training.seed,
            max_state_chars=cfg.data.max_state_chars,
            min_visible_tests=cfg.training.min_visible_tests,
            max_visible_tests=cfg.training.max_visible_tests,
            states_per_patient=cfg.training.states_per_patient,
            limit=cfg.data.smoke_limit,
            use_all_available_tests=cfg.training.use_all_available_tests,
        )
        callbacks.append(ResampleStatesCallback(dataset))
    else:
        dataset = build_hf_dataset(
            data_file=train_file,
            lab_test_mapping_file=mapping_file,
            hypothesis_prompt_file=hypothesis_prompt_file,
            seed=cfg.training.seed,
            max_state_chars=cfg.data.max_state_chars,
            min_visible_tests=cfg.training.min_visible_tests,
            max_visible_tests=cfg.training.max_visible_tests,
            states_per_patient=cfg.training.states_per_patient,
            limit=cfg.data.smoke_limit,
            use_all_available_tests=cfg.training.use_all_available_tests,
        )
    expected_max_steps = math.ceil(
        len(dataset)
        * cfg.training.num_train_epochs
        / (cfg.training.per_device_train_batch_size * cfg.training.gradient_accumulation_steps)
    )
    log_event(
        "[Stage 1] "
        f"train_examples={len(dataset)}, epochs={cfg.training.num_train_epochs}, "
        f"resample_states_each_epoch={cfg.training.resample_states_each_epoch}, "
        f"batch={cfg.training.per_device_train_batch_size}, "
        f"grad_accum={cfg.training.gradient_accumulation_steps}, "
        f"max_steps={expected_max_steps}"
    )
    run_stage1_preflight(
        dataset=dataset,
        tokenizer=tokenizer,
        output_dir=output_root,
        max_prompt_length=cfg.training.max_prompt_length,
    )

    training_args = TrainingArguments(
        output_dir=str(output_root),
        learning_rate=cfg.training.learning_rate,
        num_train_epochs=cfg.training.num_train_epochs,
        max_steps=expected_max_steps,
        per_device_train_batch_size=cfg.training.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
        gradient_checkpointing=cfg.training.gradient_checkpointing,
        lr_scheduler_type="constant",
        logging_steps=cfg.training.logging_steps,
        save_steps=cfg.training.save_steps,
        bf16=cfg.training.bf16,
        report_to=cfg.training.report_to,
        remove_unused_columns=False,
        save_strategy="steps",
    )

    trainer = DiagnosisConfidenceTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=DiagnosisConfidenceCollator(),
        tokenizer=tokenizer,
        phase_steps=cfg.training.phase_steps,
        max_prompt_length=cfg.training.max_prompt_length,
        max_completion_length=cfg.training.max_completion_length,
        num_generations=cfg.training.num_generations,
        beta=cfg.training.beta,
        loss_type=cfg.training.loss_type,
        grpo_max_length=cfg.training.grpo_max_length,
        reward_func=ConfidenceCalibrationReward(
            oof_reward=cfg.training.confidence_oof_reward,
            reward_scale=cfg.training.confidence_reward_scale,
            correctness_bonus=cfg.training.confidence_correctness_bonus,
        ),
        callbacks=callbacks,
    )
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    trainer.model.save_pretrained(str(output_root / "final"))
    tokenizer.save_pretrained(str(output_root / "final"))

    val_file = resolve_path(cfg.data.val_data_file, project_root)
    metrics_file = (
        resolve_path(cfg.training.final_eval_metrics_file, project_root)
        if cfg.training.final_eval_metrics_file
        else str(output_root / "val_metrics.json")
    )
    final_metrics = evaluate_diagnosis_confidence(
        model=trainer.model,
        tokenizer=tokenizer,
        data_file=val_file,
        lab_test_mapping_file=mapping_file,
        hypothesis_prompt_file=hypothesis_prompt_file,
        output_file=metrics_file,
        seed=cfg.training.seed + 999_999,
        max_state_chars=cfg.data.max_state_chars,
        min_visible_tests=cfg.training.min_visible_tests,
        max_visible_tests=cfg.training.max_visible_tests,
        states_per_patient=cfg.training.states_per_patient,
        max_prompt_length=cfg.training.max_prompt_length,
        max_completion_length=cfg.training.max_completion_length,
        limit=cfg.data.eval_limit,
        use_all_available_tests=cfg.training.use_all_available_tests,
    )
    trainer.log({f"final_eval/{key}": value for key, value in final_metrics.items()})
    return Stage1Result(
        output_dir=output_root,
        final_model_dir=output_root / "final",
        model=trainer.model,
        tokenizer=tokenizer,
        metrics=final_metrics,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage1.yaml")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    config_path = str((project_root / args.config).resolve())
    cfg = load_config(config_path)
    run_stage1(cfg, project_root, config_path=config_path)


if __name__ == "__main__":
    main()
