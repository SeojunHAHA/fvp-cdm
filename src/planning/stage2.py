from dataclasses import dataclass
from pathlib import Path

from planning.online_trainer import run_online_planner_training


@dataclass
class Stage2Result:
    output_dir: Path
    final_model_dir: Path
    num_updates: int


def run_stage2(
    cfg,
    project_root: Path,
    evaluator_model=None,
    tokenizer=None,
    run_stamp: str | None = None,
) -> Stage2Result:
    del evaluator_model, tokenizer
    online_result = run_online_planner_training(cfg, project_root, run_stamp=run_stamp)
    return Stage2Result(
        output_dir=online_result.output_dir,
        final_model_dir=online_result.final_model_dir,
        num_updates=online_result.num_updates,
    )
