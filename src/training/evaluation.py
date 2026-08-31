import json
from pathlib import Path

import torch

from data.dataset import build_hf_dataset
from training.metrics import calculate_diagnosis_metrics, calibration_bins
from training.parsing import parse_prediction
from training.prompts import format_user_prompt


def evaluate_diagnosis_confidence(
    model,
    tokenizer,
    data_file: str,
    lab_test_mapping_file: str,
    hypothesis_prompt_file: str | None,
    output_file: str | Path,
    seed: int,
    max_state_chars: int,
    min_visible_tests: int,
    max_visible_tests: int,
    states_per_patient: int,
    max_prompt_length: int,
    max_completion_length: int,
    limit: int | None = None,
    use_all_available_tests: bool = False,
) -> dict[str, float | int]:
    dataset = build_hf_dataset(
        data_file=data_file,
        lab_test_mapping_file=lab_test_mapping_file,
        hypothesis_prompt_file=hypothesis_prompt_file,
        seed=seed,
        max_state_chars=max_state_chars,
        min_visible_tests=min_visible_tests,
        max_visible_tests=max_visible_tests,
        states_per_patient=states_per_patient,
        limit=limit,
        use_all_available_tests=use_all_available_tests,
    )

    predictions: list[str | None] = []
    labels: list[str] = []
    ece_triplets: list[tuple[str | None, float | None, str]] = []
    prediction_rows: list[dict[str, object]] = []

    was_training = model.training
    model.eval()
    for example in dataset:
        prompt = format_user_prompt(tokenizer, example["prompt"])
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=max_prompt_length,
            add_special_tokens=False,
        ).to(model.device)
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=max_completion_length,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        completion_ids = generated[0, inputs["input_ids"].shape[1] :]
        completion = tokenizer.decode(completion_ids, skip_special_tokens=True)
        prediction, confidence = parse_prediction(completion)
        label = example["condition"]

        predictions.append(prediction)
        labels.append(label)
        ece_triplets.append((prediction, confidence, label))
        prediction_rows.append(
            {
                "patient_id": example["patient_id"],
                "state_sample_id": example["state_sample_id"],
                "label": label,
                "prediction": prediction,
                "confidence": confidence,
                "visible_tests": example["visible_tests"],
                "visible_test_count": example["visible_test_count"],
                "completion": completion,
            }
        )

    if was_training:
        model.train()

    metrics = calculate_diagnosis_metrics(
        predictions=predictions,
        labels=labels,
        ece_triplets=ece_triplets,
    )
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    calibration_path = output_path.with_name(f"{output_path.stem}_calibration.json")
    with open(calibration_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "ece": metrics["ece"],
                "bins": calibration_bins(ece_triplets),
            },
            f,
            indent=2,
        )

    predictions_path = output_path.with_name(f"{output_path.stem}_predictions.jsonl")
    with open(predictions_path, "w", encoding="utf-8") as f:
        for row in prediction_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return metrics
