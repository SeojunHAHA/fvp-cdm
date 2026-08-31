import math


class ConfidenceCalibrationReward:
    """LA-CDM confidence calibration reward.

    Scores only the generated confidence string after a fixed hypothesis.
    This mirrors LA-CDM's ``src/reward_function/conf_cal_reward.py``.
    """

    __name__ = "ConfidenceCalibrationReward"

    def __init__(
        self,
        oof_reward: float = -1.0,
        reward_scale: float = 1.0,
        correctness_bonus: float = 0.0,
    ) -> None:
        self.oof_reward = oof_reward
        self.reward_scale = reward_scale
        self.correctness_bonus = correctness_bonus

    def __call__(
        self,
        completions: list[str],
        hypothesis: str,
        label: str,
        **kwargs,
    ) -> list[float]:
        rewards = []
        valid_confidences = [str(i) for i in range(0, 11)]
        for confidence_text in completions:
            confidence_text = str(confidence_text)
            if confidence_text not in valid_confidences:
                score = self.oof_reward
            else:
                correct = hypothesis == label
                confidence = int(confidence_text) / 10
                score = max(confidence, 0.001) if correct else max(1 - confidence, 0.001)
                score = self.reward_scale * math.log(score)
                score = -1 + ((score - math.log(0.001)) / (math.log(1) - math.log(0.001))) * 2
                if correct:
                    score += self.correctness_bonus
            rewards.append(score)
        return rewards
