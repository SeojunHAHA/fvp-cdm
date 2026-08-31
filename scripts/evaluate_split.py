import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--output-file", required=True)
    parser.add_argument("--config", default="configs/stage1.yaml")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root / "src"))

    from config import load_config
    from data.dataset import resolve_path
    from training.evaluation import evaluate_diagnosis_confidence
    from training.modeling import load_frozen_model, load_tokenizer

    cfg = load_config(str(project_root / args.config))
    data_file = cfg.data.test_data_file if args.split == "test" else cfg.data.val_data_file
    seed_offset = 1_999_999 if args.split == "test" else 999_999

    tokenizer = load_tokenizer(cfg.model.model_name)
    model = load_frozen_model(cfg.model, cfg.training, adapter_path=args.adapter_path)
    model.to(args.device)

    metrics = evaluate_diagnosis_confidence(
        model=model,
        tokenizer=tokenizer,
        data_file=resolve_path(data_file, project_root),
        lab_test_mapping_file=resolve_path(cfg.data.lab_test_mapping_file, project_root),
        hypothesis_prompt_file=resolve_path(cfg.data.hypothesis_prompt_file, project_root),
        output_file=args.output_file,
        seed=cfg.training.seed + seed_offset,
        max_state_chars=cfg.data.max_state_chars,
        min_visible_tests=cfg.training.min_visible_tests,
        max_visible_tests=cfg.training.max_visible_tests,
        states_per_patient=cfg.training.states_per_patient,
        max_prompt_length=cfg.training.max_prompt_length,
        max_completion_length=cfg.training.max_completion_length,
        limit=args.limit,
        use_all_available_tests=cfg.training.use_all_available_tests,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
