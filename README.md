# FVP-CDM

Official implementation of **Future Value Propagation for Sequential Clinical
Diagnosis with MCTS-Guided Language Agents**.

FVP-CDM trains a calibrated diagnosis agent on partial patient states, then
uses it as an MCTS leaf evaluator to distill future diagnostic value into a
sequential test-selection planner.

## Setup

```bash
conda env create -f environment.yml
conda activate fvp-cdm
```

The default backbone is `Qwen/Qwen2.5-3B-Instruct`.

## Data

Clinical data are not included. Place authorized MIMIC-CDM-style CSV files in
the ignored `dataset/` directory:

```text
dataset/{train,val,test}.csv
dataset/lab_test_mapping.csv
```

We follow the [LA-CDM data preparation pipeline](https://github.com/dharouni/LA-CDM).

## Run

```bash
# Stage 1: diagnosis and confidence calibration
python train.py --config configs/stage1.yaml

# Stage 2: MCTS-guided planner distillation
export VLLM_USE_V1=0
python train.py --config configs/stage2.yaml

# Evaluate the resulting planner
python scripts/evaluate_planner.py \
  --config configs/stage2.yaml \
  --planner-adapter-path outputs/planner_h2_s8/final \
  --evaluator-adapter-path outputs/stage1/final \
  --split test \
  --output-dir outputs/planner_h2_s8_eval
```

Use `configs/smoke.yaml` for a small end-to-end sanity check and
`configs/sft_all.yaml` for the full-information SFT reference.

## Citation

Citation information will be added upon publication.
