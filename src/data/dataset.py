import ast
import random
from pathlib import Path
from typing import Any

import pandas as pd
from datasets import Dataset

from data.text import extract_findings_from_report


LAB_TESTS = [
    "Complete Blood Count",
    "Basic Metabolic Panel",
    "Comprehensive Metabolic Panel",
    "Renal Function Panel",
    "Liver Function Panel",
    "Urinalysis",
    "Electrolyte Panel",
]
IMAGING_TESTS = ["CT", "MRI", "Radiograph", "Ultrasound"]
OTHER_TESTS = ["Physical Examination"]
DISEASES = ["appendicitis", "cholecystitis", "diverticulitis", "pancreatitis"]
DEFAULT_HYPOTHESIS_PROMPT_FILE = Path(__file__).resolve().parents[2] / "prompts" / "hypothesis_agent.txt"


def load_prompt_template(prompt_file: str | Path | None = None) -> str:
    path = Path(prompt_file) if prompt_file else DEFAULT_HYPOTHESIS_PROMPT_FILE
    template = path.read_text(encoding="utf-8")
    if "{provided_test_results}" not in template:
        raise ValueError(f"Prompt template must contain {{provided_test_results}}: {path}")
    return template


class StateBuilder:
    """Build partial diagnostic states from random test combinations."""

    def __init__(
        self,
        lab_test_mapping_file: str,
        lab_tests: list[str] | None = None,
        imaging_tests: list[str] | None = None,
        other_tests: list[str] | None = None,
        hypothesis_prompt_file: str | Path | None = None,
    ) -> None:
        self.lab_tests = lab_tests or LAB_TESTS
        self.imaging_tests = imaging_tests or IMAGING_TESTS
        self.other_tests = other_tests or OTHER_TESTS
        self.all_tests = self.lab_tests + self.imaging_tests + self.other_tests
        self.hypothesis_prompt_template = load_prompt_template(hypothesis_prompt_file)
        self.lab_mapping = pd.read_csv(lab_test_mapping_file)
        self.test_ids: dict[str, list[int]] = {}
        self.id_to_name: dict[int, str] = {}
        self._index_lab_mapping()

    def _index_lab_mapping(self) -> None:
        for test in self.lab_tests:
            row = self.lab_mapping[self.lab_mapping["label"] == test]
            if row.empty:
                self.test_ids[test] = []
                continue
            ids = ast.literal_eval(row["corresponding_ids"].item())
            self.test_ids[test] = ids
            for item_id in ids:
                mapped = self.lab_mapping[self.lab_mapping["itemid"] == item_id]
                if mapped.empty:
                    self.id_to_name[item_id] = str(item_id)
                    continue
                corr = ast.literal_eval(mapped["corresponding_ids"].item())
                canonical = self.lab_mapping[self.lab_mapping["itemid"] == corr[0]]
                self.id_to_name[item_id] = canonical["label"].item() if not canonical.empty else mapped["label"].item()

    def build_examples(
        self,
        data_file: str,
        seed: int,
        max_state_chars: int,
        min_visible_tests: int = 1,
        max_visible_tests: int | None = None,
        states_per_patient: int = 1,
        limit: int | None = None,
        use_all_available_tests: bool = False,
    ) -> list[dict[str, Any]]:
        df = pd.read_csv(data_file)
        if limit:
            df = df.iloc[:limit]

        max_visible_tests = max_visible_tests or len(self.all_tests)
        min_visible_tests = max(1, min_visible_tests)
        max_visible_tests = min(len(self.all_tests), max_visible_tests)
        if min_visible_tests > max_visible_tests:
            raise ValueError("min_visible_tests must be <= max_visible_tests")

        examples = []
        for idx, row in df.iterrows():
            available_tests = self.available_tests(row)
            for state_idx in range(states_per_patient):
                rng = random.Random(seed + int(idx) * 1009 + state_idx)
                if use_all_available_tests:
                    visible_tests = list(available_tests)
                else:
                    visible_tests = self.sample_visible_tests(
                        available_tests=available_tests,
                        rng=rng,
                        min_visible_tests=min_visible_tests,
                        max_visible_tests=max_visible_tests,
                    )

                examples.append(
                    self.build_example(
                        row=row,
                        visible_tests=visible_tests,
                        max_state_chars=max_state_chars,
                        state_sample_id=state_idx,
                    )
                )
        return examples

    def build_example(
        self,
        row: pd.Series,
        visible_tests: list[str],
        max_state_chars: int,
        state_sample_id: int,
    ) -> dict[str, Any]:
        rendered_tests = self.render_available_tests(row, visible_tests)
        state = self.render_state(row, rendered_tests)
        if len(state) > max_state_chars:
            state = state[-max_state_chars:]
        label = str(row["Label"]).strip().lower()
        included_tests = [test for test, _ in rendered_tests]
        return {
            "prompt": self.render_prompt(state),
            "text": self.render_sft_text(state, label),
            "condition": label,
            "patient_id": row["Patient ID"],
            "visible_tests": ", ".join(included_tests),
            "visible_test_count": len(included_tests),
            "state_sample_id": state_sample_id,
        }

    def render_prompt(self, state: str) -> str:
        return self.hypothesis_prompt_template.format(provided_test_results=state)

    def render_sft_text(self, state: str, label: str) -> str:
        return self.render_prompt(state) + f"Hypothesis: {label}\nConfidence: 0"

    def render_state(self, row: pd.Series, rendered_tests: list[tuple[str, str]]) -> str:
        patient_history = row.get("Patient History Summary", "")
        provided_test_results = f"Patient History: {patient_history}\n\n"
        provided_test_results += "\n\n".join(
            f"{test}: {result}" for test, result in rendered_tests
        )
        return provided_test_results

    def render_available_tests(self, row: pd.Series, visible_tests: list[str]) -> list[tuple[str, str]]:
        rendered_tests = []
        for test in visible_tests:
            result = self.render_test(row, test)
            if result.strip().lower() == "not available.":
                continue
            rendered_tests.append((test, result))
        return rendered_tests

    def available_tests(self, row: pd.Series) -> list[str]:
        return [
            test
            for test in self.all_tests
            if self.render_test(row, test).strip().lower() != "not available."
        ]

    def sample_visible_tests(
        self,
        available_tests: list[str],
        rng: random.Random,
        min_visible_tests: int,
        max_visible_tests: int,
    ) -> list[str]:
        if not available_tests:
            return []
        upper = min(max_visible_tests, len(available_tests))
        lower = min(min_visible_tests, upper)
        test_count = rng.randint(lower, upper)
        return rng.sample(available_tests, test_count)

    def render_test(self, row: pd.Series, test: str) -> str:
        if test == "Physical Examination":
            physical_exam = row.get("Physical Examination", None)
            if physical_exam is None or pd.isna(physical_exam) or str(physical_exam).strip() == "":
                return "not available.\n"
            return str(physical_exam)
        if test in self.lab_tests:
            return self.render_lab_test(row, test)
        if test in self.imaging_tests:
            return self.render_imaging_test(row, test)
        return "not available.\n"

    def render_lab_test(self, row: pd.Series, test: str) -> str:
        try:
            lab_results = ast.literal_eval(row.get("Laboratory Tests", "{}"))
        except (ValueError, SyntaxError):
            lab_results = {}

        parts = []
        for item_id in self.test_ids.get(test, []):
            if item_id in lab_results:
                parts.append(f"{self.id_to_name.get(item_id, item_id)}: {lab_results[item_id]}")
        return ", ".join(parts) + "\n" if parts else "not available.\n"

    def render_imaging_test(self, row: pd.Series, test: str) -> str:
        try:
            radiology = ast.literal_eval(row.get("Radiology", "[]"))
        except (ValueError, SyntaxError):
            radiology = []

        reports = [
            extract_findings_from_report(result.get("Report"))
            for result in radiology
            if isinstance(result, dict) and result.get("Modality") == test
        ]
        if not reports:
            return "not available.\n"
        if len(reports) == 1:
            return reports[0]
        report_string = "Report 1:\n"
        for idx, report in enumerate(reports):
            report_string += report
            if idx != len(reports) - 1:
                report_string += f"\nReport {idx + 2}:\n"
        return f"There are {len(reports)} reports available for this test:\n{report_string}"


def resolve_path(path: str, project_root: str | Path) -> str:
    candidate = Path(path)
    if candidate.is_absolute():
        return str(candidate)
    return str((Path(project_root) / candidate).resolve())


def build_hf_dataset(
    data_file: str,
    lab_test_mapping_file: str,
    seed: int,
    hypothesis_prompt_file: str | None = None,
    max_state_chars: int = 12000,
    min_visible_tests: int = 1,
    max_visible_tests: int | None = None,
    states_per_patient: int = 1,
    limit: int | None = None,
    use_all_available_tests: bool = False,
) -> Dataset:
    builder = StateBuilder(
        lab_test_mapping_file=lab_test_mapping_file,
        hypothesis_prompt_file=hypothesis_prompt_file,
    )
    examples = builder.build_examples(
        data_file=data_file,
        seed=seed,
        max_state_chars=max_state_chars,
        min_visible_tests=min_visible_tests,
        max_visible_tests=max_visible_tests,
        states_per_patient=states_per_patient,
        limit=limit,
        use_all_available_tests=use_all_available_tests,
    )
    return Dataset.from_list(examples)


class ResampledStateDataset:
    """Map-style dataset that resamples test subsets when its epoch changes."""

    def __init__(
        self,
        data_file: str,
        lab_test_mapping_file: str,
        seed: int,
        hypothesis_prompt_file: str | None = None,
        max_state_chars: int = 12000,
        min_visible_tests: int = 1,
        max_visible_tests: int | None = None,
        states_per_patient: int = 1,
        limit: int | None = None,
        use_all_available_tests: bool = False,
    ) -> None:
        self.data = pd.read_csv(data_file)
        if limit:
            self.data = self.data.iloc[:limit].reset_index(drop=True)
        self.builder = StateBuilder(
            lab_test_mapping_file=lab_test_mapping_file,
            hypothesis_prompt_file=hypothesis_prompt_file,
        )
        self.seed = seed
        self.max_state_chars = max_state_chars
        self.min_visible_tests = max(1, min_visible_tests)
        self.max_visible_tests = max_visible_tests or len(self.builder.all_tests)
        self.max_visible_tests = min(len(self.builder.all_tests), self.max_visible_tests)
        if self.min_visible_tests > self.max_visible_tests:
            raise ValueError("min_visible_tests must be <= max_visible_tests")
        self.states_per_patient = states_per_patient
        self.use_all_available_tests = use_all_available_tests
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = max(0, int(epoch))

    def __len__(self) -> int:
        return len(self.data) * self.states_per_patient

    def __getitem__(self, index: int) -> dict[str, Any]:
        patient_idx = index // self.states_per_patient
        state_idx = index % self.states_per_patient
        row = self.data.iloc[patient_idx]
        rng = random.Random(self.seed + self.epoch * 1_000_003 + patient_idx * 1009 + state_idx)
        available_tests = self.builder.available_tests(row)
        if self.use_all_available_tests:
            visible_tests = list(available_tests)
        else:
            visible_tests = self.builder.sample_visible_tests(
                available_tests=available_tests,
                rng=rng,
                min_visible_tests=self.min_visible_tests,
                max_visible_tests=self.max_visible_tests,
            )
        return self.builder.build_example(
            row=row,
            visible_tests=visible_tests,
            max_state_chars=self.max_state_chars,
            state_sample_id=state_idx,
        )
