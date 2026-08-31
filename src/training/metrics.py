import numpy as np


CLASSES = ["appendicitis", "cholecystitis", "diverticulitis", "pancreatitis"]
CALIBRATION_BIN_BOUNDARIES = np.array(
    [-0.05, 0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.05]
)


def classification_metrics_flat(
    predictions: list[str | None],
    labels: list[str],
    classes: list[str] = CLASSES,
    count_none_as_wrong: bool = True,
) -> dict[str, float | int]:
    if len(predictions) != len(labels):
        raise ValueError("predictions and labels must be same length")

    total = len(predictions)
    none_count = sum(1 for pred in predictions if pred is None)
    none_fraction = none_count / total if total else 0.0
    pairs = list(zip(predictions, labels)) if count_none_as_wrong else [
        (pred, label) for pred, label in zip(predictions, labels) if pred is not None
    ]

    results: dict[str, float | int] = {"none_fraction": none_fraction}
    if not pairs:
        for cls in classes:
            results[f"precision_{cls}"] = 0.0
            results[f"recall_{cls}"] = 0.0
            results[f"f1_{cls}"] = 0.0
            results[f"support_{cls}"] = 0
        results.update(
            {
                "micro_precision": 0.0,
                "micro_recall": 0.0,
                "micro_f1": 0.0,
                "macro_precision": 0.0,
                "macro_recall": 0.0,
                "macro_f1": 0.0,
                "accuracy": 0.0,
            }
        )
        return results

    total_tp = total_fp = total_fn = 0
    for cls in classes:
        tp = sum(1 for pred, label in pairs if pred == cls and label == cls)
        fp = sum(1 for pred, label in pairs if pred == cls and label != cls)
        fn = sum(1 for pred, label in pairs if pred != cls and label == cls)
        support = sum(1 for _, label in pairs if label == cls)

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (2 * tp) / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0

        results[f"precision_{cls}"] = precision
        results[f"recall_{cls}"] = recall
        results[f"f1_{cls}"] = f1
        results[f"support_{cls}"] = support
        total_tp += tp
        total_fp += fp
        total_fn += fn

    results["micro_precision"] = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    results["micro_recall"] = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0
    results["micro_f1"] = (
        (2 * total_tp) / (2 * total_tp + total_fp + total_fn)
        if 2 * total_tp + total_fp + total_fn
        else 0.0
    )
    results["macro_precision"] = sum(float(results[f"precision_{cls}"]) for cls in classes) / len(classes)
    results["macro_recall"] = sum(float(results[f"recall_{cls}"]) for cls in classes) / len(classes)
    results["macro_f1"] = sum(float(results[f"f1_{cls}"]) for cls in classes) / len(classes)
    results["accuracy"] = sum(1 for pred, label in pairs if pred == label) / len(pairs)
    return results


def expected_calibration_error(ece_triplets: list[tuple[str | None, float | None, str]]) -> float:
    valid = filter_valid_ece_triplets(ece_triplets)
    if not valid:
        return 0.0

    ece = 0.0
    for lower, upper in zip(CALIBRATION_BIN_BOUNDARIES[:-1], CALIBRATION_BIN_BOUNDARIES[1:]):
        in_bin = [lower <= conf < upper for _, conf, _ in valid]
        prop = np.mean(in_bin)
        if prop <= 0:
            continue
        acc = np.mean([valid[idx][0] == valid[idx][2] for idx, flag in enumerate(in_bin) if flag])
        avg_conf = np.mean([valid[idx][1] for idx, flag in enumerate(in_bin) if flag])
        ece += abs(avg_conf - acc) * prop
    return float(ece)


def filter_valid_ece_triplets(
    ece_triplets: list[tuple[str | None, float | None, str]]
) -> list[tuple[str, float, str]]:
    return [
        (pred, conf, label)
        for pred, conf, label in ece_triplets
        if isinstance(pred, str)
        and pred.lower() != "unknown"
        and conf is not None
        and 0 <= conf <= 1
    ]


def calibration_bins(
    ece_triplets: list[tuple[str | None, float | None, str]]
) -> list[dict[str, float | int | None]]:
    valid = filter_valid_ece_triplets(ece_triplets)
    rows: list[dict[str, float | int | None]] = []
    for lower, upper in zip(CALIBRATION_BIN_BOUNDARIES[:-1], CALIBRATION_BIN_BOUNDARIES[1:]):
        bucket = [(pred, conf, label) for pred, conf, label in valid if lower <= conf < upper]
        if not bucket:
            rows.append(
                {
                    "lower": float(lower),
                    "upper": float(upper),
                    "count": 0,
                    "avg_confidence": None,
                    "accuracy": None,
                }
            )
            continue
        rows.append(
            {
                "lower": float(lower),
                "upper": float(upper),
                "count": len(bucket),
                "avg_confidence": float(np.mean([conf for _, conf, _ in bucket])),
                "accuracy": float(np.mean([1.0 if pred == label else 0.0 for pred, _, label in bucket])),
            }
        )
    return rows


def calculate_diagnosis_metrics(
    predictions: list[str | None],
    labels: list[str],
    ece_triplets: list[tuple[str | None, float | None, str]],
) -> dict[str, float | int]:
    all_metrics = classification_metrics_flat(predictions, labels, count_none_as_wrong=True)
    ignore_metrics = classification_metrics_flat(predictions, labels, count_none_as_wrong=False)

    combined: dict[str, float | int] = {"none_fraction": all_metrics["none_fraction"]}
    for key, value in all_metrics.items():
        if key != "none_fraction":
            combined[f"all/{key}"] = value
    for key, value in ignore_metrics.items():
        if key != "none_fraction":
            combined[f"ignore/{key}"] = value

    combined["ece"] = expected_calibration_error(ece_triplets)
    if ece_triplets:
        combined["hypothesis_accuracy"] = sum(
            1 for pred, _, label in ece_triplets if pred == label
        ) / len(ece_triplets)
        combined["unknown_hypothesis_fraction"] = sum(
            1 for pred, _, _ in ece_triplets if isinstance(pred, str) and pred.lower() == "unknown"
        ) / len(ece_triplets)
    else:
        combined["hypothesis_accuracy"] = 0.0
        combined["unknown_hypothesis_fraction"] = 0.0
    return combined
