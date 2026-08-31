from dataclasses import dataclass, field

import yaml


@dataclass
class StageConfig:
    stage1: bool = True
    stage2: bool = True


@dataclass
class ModelConfig:
    model_name: str = "Qwen/Qwen2.5-3B-Instruct"
    quant_4bit: bool = False
    use_lora: bool = True
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    lora_target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )


@dataclass
class DataConfig:
    train_data_file: str = "dataset/train.csv"
    val_data_file: str = "dataset/val.csv"
    test_data_file: str = "dataset/test.csv"
    lab_test_mapping_file: str = "dataset/lab_test_mapping.csv"
    hypothesis_prompt_file: str = "prompts/hypothesis_agent.txt"
    planner_prompt_file: str = "prompts/planner_agent.txt"
    max_state_chars: int = 12000
    smoke_limit: int | None = None
    eval_limit: int | None = None


@dataclass
class TrainingConfig:
    output_dir: str = "outputs/stage1"
    timestamp_output_dir: bool = False
    seed: int = 269
    bf16: bool = True
    report_to: str = "none"
    num_train_epochs: float = 4.0
    phase_steps: int = 100
    min_visible_tests: int = 1
    max_visible_tests: int = 12
    use_all_available_tests: bool = False
    states_per_patient: int = 4
    resample_states_each_epoch: bool = True
    learning_rate: float = 1e-5
    per_device_train_batch_size: int = 8
    gradient_accumulation_steps: int = 1
    gradient_checkpointing: bool = True
    logging_steps: int = 5
    save_steps: int = 100
    final_eval_metrics_file: str = ""
    max_prompt_length: int = 4096
    max_completion_length: int = 256
    num_generations: int = 8
    beta: float = 0.04
    loss_type: str = "dr_grpo"
    grpo_max_length: int = 4096
    confidence_oof_reward: float = -2.0
    confidence_reward_scale: float = 1.0
    confidence_correctness_bonus: float = 0.0


@dataclass
class PlanningConfig:
    simulations: int = 8
    horizon: int = 2
    selection_strategy: str = "puct"
    exploration_weight: float = 1.4
    puct_constant: float = 1.5
    prior_temperature: float = 1.0
    prior_epsilon: float = 0.05
    prior_length_normalize: bool = True
    step_penalty: float = 0.05
    max_branching_actions: int = 5
    root_action_selection: str = "visits"
    root_stop_margin: float = 0.0
    eval_batch_size: int = 1
    timestamp_output_dir: bool = True
    min_observed_tests: int = 0
    max_observed_tests: int = 12
    states_per_patient: int = 1
    rollout_max_steps: int | None = 4
    rollout_use_mcts_action: bool = False
    planner_output_dir: str = "outputs/planner"
    evaluator_model_path: str = ""
    planner_model_path: str = ""
    planner_target_type: str = "soft"
    planner_target_distribution: str = "q"
    planner_target_temperature: float = 1.0
    planner_loss_length_normalize: bool = True
    planner_max_completion_length: int = 64
    stop_target_boost: float = 1.0
    stop_loss_weight: float = 1.0
    planner_learning_rate: float = 1e-5
    planner_gradient_accumulation_steps: int = 4
    online_num_epochs: int = 1
    online_max_updates: int | None = None
    online_logging_steps: int = 1
    online_save_steps: int = 50
    evaluator_backend: str = "hf"
    vllm_gpu_memory_utilization: float = 0.35
    vllm_max_model_len: int = 4096
    vllm_enforce_eager: bool = True


@dataclass
class ResearchConfig:
    stages: StageConfig = field(default_factory=StageConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    planning: PlanningConfig = field(default_factory=PlanningConfig)


def _coerce_value(current, value):
    if value is None:
        return None
    if isinstance(current, bool) and not isinstance(value, bool):
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)
    if isinstance(current, int) and not isinstance(current, bool) and not isinstance(value, int):
        return int(value)
    if isinstance(current, float) and not isinstance(value, float):
        return float(value)
    return value


def _merge_dataclass(obj, values: dict):
    for key, value in values.items():
        current = getattr(obj, key)
        if hasattr(current, "__dataclass_fields__"):
            _merge_dataclass(current, value)
        else:
            setattr(obj, key, _coerce_value(current, value))
    return obj


def load_config(path: str) -> ResearchConfig:
    cfg = ResearchConfig()
    with open(path, "r", encoding="utf-8") as f:
        values = yaml.safe_load(f) or {}
    return _merge_dataclass(cfg, values)
