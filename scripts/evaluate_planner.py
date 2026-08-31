import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--planner-adapter-path", required=True)
    parser.add_argument("--evaluator-adapter-path", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", default="configs/stage2.yaml")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root / "src"))

    from config import load_config
    from data.dataset import resolve_path
    from env.clinical import ClinicalEnvironment, STOP_ACTION
    from planning.policy import LMPlannerPolicy
    from planning.value import FrozenDiagnosisEvaluator
    from run_utils import write_json
    from training.metrics import calculate_diagnosis_metrics, calibration_bins
    from training.modeling import load_frozen_model, load_tokenizer

    cfg = load_config(str(project_root / args.config))
    data_file = cfg.data.test_data_file if args.split == "test" else cfg.data.val_data_file
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = load_tokenizer(cfg.model.model_name)
    planner_model = load_frozen_model(cfg.model, cfg.training, adapter_path=args.planner_adapter_path)
    planner_model.to(args.device)
    evaluator_model = load_frozen_model(cfg.model, cfg.training, adapter_path=args.evaluator_adapter_path)
    evaluator_model.to(args.device)

    env = ClinicalEnvironment(
        data_file=resolve_path(data_file, project_root),
        lab_test_mapping_file=resolve_path(cfg.data.lab_test_mapping_file, project_root),
        hypothesis_prompt_file=resolve_path(cfg.data.hypothesis_prompt_file, project_root),
        planner_prompt_file=resolve_path(cfg.data.planner_prompt_file, project_root),
        max_state_chars=cfg.data.max_state_chars,
    )
    policy = LMPlannerPolicy(
        model=planner_model,
        tokenizer=tokenizer,
        max_prompt_length=cfg.training.max_prompt_length,
        max_completion_length=cfg.planning.planner_max_completion_length,
        top_k=cfg.planning.max_branching_actions,
        prior_temperature=cfg.planning.prior_temperature,
        prior_length_normalize=cfg.planning.prior_length_normalize,
    )
    evaluator = FrozenDiagnosisEvaluator(
        model=evaluator_model,
        tokenizer=tokenizer,
        max_prompt_length=cfg.training.max_prompt_length,
        max_completion_length=cfg.training.max_completion_length,
    )

    predictions: list[str | None] = []
    labels: list[str] = []
    ece_triplets: list[tuple[str | None, float | None, str]] = []
    trajectory_path = output_dir / "planner_trajectories.jsonl"
    total = len(env.data) if args.limit is None else min(args.limit, len(env.data))

    with trajectory_path.open("w", encoding="utf-8") as f:
        for patient_index in range(total):
            state = env.reset(patient_index, observed_tests=())
            steps = []
            for _ in range(max(args.max_steps, 1)):
                decision = policy.choose_action(env, state)
                action = decision.action or STOP_ACTION
                steps.append(
                    {
                        "observed_tests": list(state.observed_tests),
                        "action": action,
                        "raw_completion": decision.raw_completion,
                    }
                )
                state = env.step(state, action)
                if action == STOP_ACTION or state.stopped:
                    break

            diagnosis = evaluator.evaluate(env, state)
            label = state.label
            predictions.append(diagnosis.hypothesis)
            labels.append(label)
            ece_triplets.append((diagnosis.hypothesis, diagnosis.confidence, label))
            row = {
                "patient_index": patient_index,
                "patient_id": str(state.row["Patient ID"]),
                "condition": label,
                "prediction": diagnosis.hypothesis,
                "confidence": diagnosis.confidence,
                "correct": diagnosis.hypothesis == label,
                "stopped": state.stopped,
                "num_tests": len(state.observed_tests),
                "observed_tests": list(state.observed_tests),
                "steps": steps,
                "diagnosis_completion": diagnosis.raw_completion,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()

            if (patient_index + 1) % 25 == 0 or patient_index + 1 == total:
                partial = calculate_diagnosis_metrics(predictions, labels, ece_triplets)
                print(
                    "[PlannerEval] "
                    f"{patient_index + 1}/{total} "
                    f"acc={partial['all/accuracy']:.4f} "
                    f"ignore_acc={partial['ignore/accuracy']:.4f} "
                    f"ece={partial['ece']:.4f} "
                    f"none={partial['none_fraction']:.4f} "
                    f"avg_tests={sum(len(json.loads(line)['observed_tests']) for line in trajectory_path.open(encoding='utf-8')) / (patient_index + 1):.2f}",
                    flush=True,
                )

    metrics = calculate_diagnosis_metrics(predictions, labels, ece_triplets)
    with trajectory_path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    metrics["num_cases"] = len(rows)
    metrics["avg_tests"] = sum(int(row["num_tests"]) for row in rows) / len(rows) if rows else 0.0
    metrics["stop_fraction"] = sum(1 for row in rows if row["stopped"]) / len(rows) if rows else 0.0
    metrics["calibration_bins"] = calibration_bins(ece_triplets)
    write_json(output_dir / "planner_metrics.json", metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
