from collections import Counter
from statistics import mean
from typing import Any

from run_utils import log_event, write_json
from training.prompts import format_user_prompt


def _sample_dataset(dataset, sample_size: int) -> list[dict[str, Any]]:
    total = len(dataset)
    if total == 0:
        return []
    sample_size = min(sample_size, total)
    if sample_size == total:
        indices = list(range(total))
    else:
        step = total / sample_size
        indices = [min(total - 1, int(i * step)) for i in range(sample_size)]
    return [dataset[idx] for idx in indices]


def _summarize_numbers(values: list[int]) -> dict[str, float | int | None]:
    if not values:
        return {"min": None, "max": None, "mean": None}
    return {
        "min": min(values),
        "max": max(values),
        "mean": float(mean(values)),
    }


def run_stage1_preflight(
    dataset,
    tokenizer,
    output_dir,
    max_prompt_length: int,
    sample_size: int = 256,
) -> dict[str, Any]:
    """Catch data and prompt-shape failures before a long training run."""
    examples = _sample_dataset(dataset, sample_size)
    visible_counts = [int(example.get("visible_test_count", 0)) for example in examples]
    formatted_prompts = [format_user_prompt(tokenizer, example["prompt"]) for example in examples]
    token_lengths = [
        len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
        for prompt in formatted_prompts
    ]
    truncation_count = sum(length > max_prompt_length for length in token_lengths)
    zero_visible_count = sum(count == 0 for count in visible_counts)
    visible_histogram = dict(sorted(Counter(visible_counts).items()))

    summary = {
        "sample_size": len(examples),
        "max_prompt_length": max_prompt_length,
        "visible_test_count": _summarize_numbers(visible_counts),
        "visible_test_count_histogram": visible_histogram,
        "zero_visible_count": zero_visible_count,
        "zero_visible_fraction": zero_visible_count / len(examples) if examples else 0.0,
        "prompt_token_length": _summarize_numbers(token_lengths),
        "truncated_prompt_count": truncation_count,
        "truncated_prompt_fraction": truncation_count / len(examples) if examples else 0.0,
        "tokenizer_padding_side": getattr(tokenizer, "padding_side", None),
        "tokenizer_truncation_side": getattr(tokenizer, "truncation_side", None),
    }

    warnings = []
    if zero_visible_count > 0:
        warnings.append("some sampled states contain zero visible tests")
    if getattr(tokenizer, "truncation_side", None) != "left":
        warnings.append("tokenizer.truncation_side is not left")
    if truncation_count > 0:
        warnings.append("some prompts exceed max_prompt_length and will be truncated")
    summary["warnings"] = warnings

    write_json(output_dir / "preflight.json", summary)
    log_event(
        "[Stage 1][Preflight] "
        f"samples={summary['sample_size']}, "
        f"visible_min={summary['visible_test_count']['min']}, "
        f"visible_max={summary['visible_test_count']['max']}, "
        f"zero_visible={zero_visible_count}, "
        f"prompt_tokens_max={summary['prompt_token_length']['max']}, "
        f"truncated={truncation_count}, "
        f"truncation_side={summary['tokenizer_truncation_side']}"
    )
    for warning in warnings:
        log_event(f"[Stage 1][Preflight][WARNING] {warning}")
    return summary

