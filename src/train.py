import argparse
from pathlib import Path

from transformers import set_seed

from config import load_config
from planning.stage2 import run_stage2
from run_utils import log_event, make_run_stamp
from train_cycle import run_stage1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage1.yaml")
    parser.add_argument("--resume_from_checkpoint", default=None)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    config_path = str((project_root / args.config).resolve())
    cfg = load_config(config_path)
    set_seed(cfg.training.seed)

    run_stamp = make_run_stamp()
    log_event(f"[FVP-CDM] config={config_path}")
    log_event(f"[FVP-CDM] stages: stage1={cfg.stages.stage1}, stage2={cfg.stages.stage2}")

    stage1_result = None
    if cfg.stages.stage1:
        stage1_result = run_stage1(
            cfg,
            project_root,
            config_path=config_path,
            run_stamp=run_stamp,
            resume_from_checkpoint=args.resume_from_checkpoint,
        )
    else:
        log_event("[Stage 1] skipped")

    if cfg.stages.stage2:
        run_stage2(
            cfg,
            project_root,
            evaluator_model=stage1_result.model if stage1_result else None,
            tokenizer=stage1_result.tokenizer if stage1_result else None,
            run_stamp=run_stamp,
        )
    else:
        log_event("[Stage 2] skipped")

    log_event("[FVP-CDM] train.py finished")


if __name__ == "__main__":
    main()
