from dataclasses import dataclass


@dataclass(frozen=True)
class Phase:
    name: str
    steps: int


class LossScheduler:
    """Switch the active objective every fixed number of optimizer steps."""

    def __init__(self, phase_steps: int) -> None:
        if phase_steps <= 0:
            raise ValueError("phase_steps must be positive")
        self.phases = (
            Phase("diagnosis_sft", phase_steps),
            Phase("confidence_grpo", phase_steps),
        )

    def phase_for_step(self, step: int) -> str:
        cycle_length = sum(phase.steps for phase in self.phases)
        step_in_cycle = step % cycle_length
        running = 0
        for phase in self.phases:
            running += phase.steps
            if step_in_cycle < running:
                return phase.name
        return self.phases[-1].name

