import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from data.dataset import StateBuilder


STOP_ACTION = "Stop"
DEFAULT_PLANNER_PROMPT_FILE = Path(__file__).resolve().parents[2] / "prompts" / "planner_agent.txt"

def load_planner_prompt_template(prompt_file: str | Path | None = None) -> str:
    path = Path(prompt_file) if prompt_file else DEFAULT_PLANNER_PROMPT_FILE
    template = path.read_text(encoding="utf-8")
    missing = [key for key in ("{patient_state}", "{observed_tests}") if key not in template]
    if missing:
        raise ValueError(f"Planner prompt template missing placeholders {missing}: {path}")
    return template


@dataclass
class PatientState:
    row: pd.Series
    observed_tests: tuple[str, ...] = field(default_factory=tuple)
    stopped: bool = False
    rollout_step: int = 0

    @property
    def label(self) -> str:
        return str(self.row["Label"]).strip().lower()


class ClinicalEnvironment:
    """Deterministic test-reveal environment for future MCTS/planner training."""

    def __init__(
        self,
        data_file: str,
        lab_test_mapping_file: str,
        hypothesis_prompt_file: str | None = None,
        planner_prompt_file: str | None = None,
        max_state_chars: int = 12000,
    ) -> None:
        self.data = pd.read_csv(data_file)
        self.builder = StateBuilder(
            lab_test_mapping_file=lab_test_mapping_file,
            hypothesis_prompt_file=hypothesis_prompt_file,
        )
        self.max_state_chars = max_state_chars
        self.planner_prompt_template = load_planner_prompt_template(planner_prompt_file)
        self.actions = tuple(self.builder.all_tests + [STOP_ACTION])
        self._available_test_cache: dict[int, tuple[str, ...]] = {}

    def reset(self, index: int, observed_tests: tuple[str, ...] | None = None) -> PatientState:
        row = self.data.iloc[index]
        available = set(self.available_tests_for_row(row))
        filtered = tuple(test for test in (observed_tests or ()) if test in available)
        return PatientState(row=row, observed_tests=filtered)

    def available_actions(self, state: PatientState) -> list[str]:
        if state.stopped:
            return []
        remaining = [action for action in self.available_tests_for_row(state.row) if action not in state.observed_tests]
        return remaining + [STOP_ACTION]

    def step(self, state: PatientState, action: str) -> PatientState:
        if action == STOP_ACTION:
            return PatientState(
                row=state.row,
                observed_tests=state.observed_tests,
                stopped=True,
                rollout_step=state.rollout_step + 1,
            )
        if action not in self.builder.all_tests:
            raise ValueError(f"Unknown action: {action}")
        if action in state.observed_tests or action not in self.available_tests_for_row(state.row):
            return state
        return PatientState(
            row=state.row,
            observed_tests=tuple([*state.observed_tests, action]),
            stopped=False,
            rollout_step=state.rollout_step + 1,
        )

    def available_tests_for_row(self, row: pd.Series) -> tuple[str, ...]:
        row_key = int(row.name)
        if row_key not in self._available_test_cache:
            available = []
            for test in self.builder.all_tests:
                if self.builder.render_test(row, test).strip().lower() != "not available.":
                    available.append(test)
            self._available_test_cache[row_key] = tuple(available)
        return self._available_test_cache[row_key]

    def render(self, state: PatientState) -> str:
        rendered_tests = []
        for test in state.observed_tests:
            result = self.builder.render_test(state.row, test)
            if result.strip().lower() != "not available.":
                rendered_tests.append((test, result))
        text = self.builder.render_state(state.row, rendered_tests)
        if len(text) > self.max_state_chars:
            return text[: self.max_state_chars] + "\n[TRUNCATED]\n"
        return text

    def render_prompt(self, state: PatientState) -> str:
        return self.builder.render_prompt(self.render(state))

    def render_planner_prompt(self, state: PatientState) -> str:
        observed_tests = ", ".join(state.observed_tests) if state.observed_tests else "None"
        return self.planner_prompt_template.format(
            patient_state=self.render(state),
            observed_tests=observed_tests,
        )

    def render_planner_target(self, action: str) -> str:
        if action == STOP_ACTION:
            return "Action: Stop\nAction Input: Stop"
        return f"Action: Test\nAction Input: {action}"

    def parse_planner_action(self, completion: str, state: PatientState) -> str | None:
        match = re.search(
            r"Action:\s*(Test|Stop)\s*\nAction Input:\s*([^\n]+)",
            str(completion).strip(),
            flags=re.IGNORECASE,
        )
        if not match:
            return None
        action_type, action_input = match.groups()
        if action_type.lower() == "stop":
            return STOP_ACTION
        normalized_input = action_input.strip().lower()
        for action in self.available_actions(state):
            if action != STOP_ACTION and action.lower() == normalized_input:
                return action
        return None
