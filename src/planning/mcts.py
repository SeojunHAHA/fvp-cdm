import math
import random
from dataclasses import dataclass, field

from env.clinical import ClinicalEnvironment, PatientState, STOP_ACTION
from planning.policy import PlannerPolicy
from planning.value import StateEvaluator, ValuePrediction


@dataclass
class MCTSConfig:
    simulations: int = 32
    horizon: int = 3
    selection_strategy: str = "puct"
    exploration_weight: float = 1.4
    puct_constant: float = 1.5
    prior_temperature: float = 1.0
    prior_epsilon: float = 0.05
    step_penalty: float = 0.02
    max_branching_actions: int = 5
    min_observed_tests: int = 0
    root_action_selection: str = "visits"
    root_stop_margin: float = 0.0
    eval_batch_size: int = 1
    seed: int = 269


@dataclass
class Node:
    state: PatientState
    parent: "Node | None" = None
    action_from_parent: str | None = None
    immediate_penalty: float = 0.0
    prior_prob: float = 0.0
    visits: int = 0
    value_sum: float = 0.0
    children: dict[str, "Node"] = field(default_factory=dict)
    untried_actions: list[str] = field(default_factory=list)
    action_priors: dict[str, float] = field(default_factory=dict)

    @property
    def q_value(self) -> float:
        return self.value_sum / self.visits if self.visits else 0.0


@dataclass(frozen=True)
class SearchResult:
    best_action: str
    action_q_values: dict[str, float]
    action_visits: dict[str, int]
    root_visits: int


class MCTSPlanner:
    """Bounded lookahead planner that backs leaf diagnostic value up to root actions."""

    def __init__(
        self,
        env: ClinicalEnvironment,
        evaluator: StateEvaluator,
        prior_policy: PlannerPolicy | None = None,
        rollout_policy: PlannerPolicy | None = None,
        config: MCTSConfig | None = None,
    ) -> None:
        self.env = env
        self.evaluator = evaluator
        self.prior_policy = prior_policy
        self.rollout_policy = rollout_policy
        self.config = config or MCTSConfig()
        self.rng = random.Random(self.config.seed)

    def search(self, root_state: PatientState) -> SearchResult:
        root_priors = self._action_priors(root_state)
        root = Node(
            state=root_state,
            untried_actions=self._ordered_actions(root_state, root_priors),
            action_priors=root_priors,
        )

        pending: list[tuple[Node, PatientState, float]] = []
        eval_batch_size = max(int(self.config.eval_batch_size), 1)
        for _ in range(self.config.simulations):
            node = root
            depth = 0

            while not node.untried_actions and node.children and depth < self.config.horizon:
                node = self._select_child(node)
                depth += 1

            if node.untried_actions and depth < self.config.horizon:
                node = self._expand(node)
                depth += 1

            leaf_state, rollout_penalty = self._rollout(node.state, depth)
            pending.append((node, leaf_state, rollout_penalty))
            if len(pending) >= eval_batch_size:
                self._evaluate_and_backpropagate(pending)
                pending.clear()

        if pending:
            self._evaluate_and_backpropagate(pending)

        action_q_values = {action: child.q_value for action, child in root.children.items()}
        action_visits = {action: child.visits for action, child in root.children.items()}
        if not action_q_values:
            return SearchResult(
                best_action=STOP_ACTION,
                action_q_values={STOP_ACTION: self.evaluator.evaluate(self.env, root_state).value},
                action_visits={STOP_ACTION: 1},
                root_visits=root.visits,
            )

        if self.config.root_action_selection.lower() == "q":
            best_action = max(action_q_values, key=action_q_values.get)
        else:
            best_action = max(action_visits, key=lambda action: (action_visits[action], action_q_values[action]))
        if (
            STOP_ACTION in action_q_values
            and len(root_state.observed_tests) >= max(self.config.min_observed_tests, 0)
            and self.config.root_stop_margin > 0
            and best_action != STOP_ACTION
        ):
            stop_q = action_q_values[STOP_ACTION]
            best_test_q = max(
                value for action, value in action_q_values.items() if action != STOP_ACTION
            )
            if best_test_q - stop_q <= self.config.root_stop_margin:
                best_action = STOP_ACTION
        return SearchResult(
            best_action=best_action,
            action_q_values=action_q_values,
            action_visits=action_visits,
            root_visits=root.visits,
        )

    def _select_child(self, node: Node) -> Node:
        log_parent = math.log(max(node.visits, 1))

        def score(child: Node) -> float:
            if self.config.selection_strategy.lower() == "puct":
                exploration = (
                    self.config.puct_constant
                    * child.prior_prob
                    * math.sqrt(max(node.visits, 1))
                    / (1 + child.visits)
                )
                return child.q_value + exploration
            exploration = self.config.exploration_weight * math.sqrt(log_parent / max(child.visits, 1))
            return child.q_value + exploration

        return max(node.children.values(), key=score)

    def _expand(self, node: Node) -> Node:
        action = node.untried_actions[0]
        node.untried_actions.remove(action)
        next_state = self.env.step(node.state, action)
        child = Node(
            state=next_state,
            parent=node,
            action_from_parent=action,
            immediate_penalty=self._action_penalty(action),
            prior_prob=node.action_priors.get(action, 0.0),
            action_priors=self._action_priors(next_state),
        )
        child.untried_actions = self._ordered_actions(next_state, child.action_priors)
        node.children[action] = child
        return child

    def _rollout(self, state: PatientState, depth: int) -> tuple[PatientState, float]:
        current = state
        total_penalty = 0.0
        while depth < self.config.horizon and not current.stopped:
            actions = self._available_actions(current)
            if not actions:
                break
            action = self._rollout_action(current, actions)
            total_penalty += self._action_penalty(action)
            current = self.env.step(current, action)
            depth += 1
            if action == STOP_ACTION:
                break

        return current, total_penalty

    def _evaluate_and_backpropagate(self, pending: list[tuple[Node, PatientState, float]]) -> None:
        leaf_states = [leaf_state for _, leaf_state, _ in pending]
        predictions = self.evaluator.evaluate_many(self.env, leaf_states)
        for (node, _, rollout_penalty), prediction in zip(pending, predictions):
            self._backpropagate(node, prediction.value - rollout_penalty)

    def _backpropagate(self, node: Node, value: float) -> None:
        current: Node | None = node
        running_value = value
        while current is not None:
            running_value -= current.immediate_penalty
            current.visits += 1
            current.value_sum += running_value
            current = current.parent

    def _action_penalty(self, action: str) -> float:
        if action == STOP_ACTION:
            return 0.0
        return self.config.step_penalty

    def _action_priors(self, state: PatientState) -> dict[str, float]:
        actions = self._available_actions(state)
        if not actions:
            return {}
        if self.prior_policy is None or not actions:
            probability = 1.0 / len(actions)
            return {action: probability for action in actions}
        priors = self.prior_policy.action_priors(self.env, state, actions)
        priors = {action: max(float(priors.get(action, 0.0)), 0.0) for action in actions}
        total = sum(priors.values())
        if total <= 0:
            priors = {action: 1.0 / len(actions) for action in actions}
        else:
            priors = {action: value / total for action, value in priors.items()}
        if self.config.prior_epsilon > 0:
            uniform = 1.0 / len(actions)
            epsilon = min(max(self.config.prior_epsilon, 0.0), 1.0)
            priors = {
                action: (1 - epsilon) * value + epsilon * uniform
                for action, value in priors.items()
            }
        return priors

    def _ordered_actions(self, state: PatientState, priors: dict[str, float] | None = None) -> list[str]:
        actions = self._available_actions(state)
        if not actions:
            return []
        priors = priors or self._action_priors(state)
        ordered = sorted(actions, key=lambda action: priors.get(action, 0.0), reverse=True)
        if STOP_ACTION in actions:
            ordered = [action for action in ordered if action != STOP_ACTION]
            budget = max(self.config.max_branching_actions - 1, 0)
            ordered = ordered[:budget] + [STOP_ACTION]
        elif len(ordered) > self.config.max_branching_actions:
            ordered = ordered[: self.config.max_branching_actions]
        if STOP_ACTION in actions and STOP_ACTION not in ordered:
            ordered.append(STOP_ACTION)
        return ordered[: max(self.config.max_branching_actions, 1)]

    def _rollout_action(self, state: PatientState, actions: list[str]) -> str:
        if self.rollout_policy is None:
            return self.rng.choice(actions)
        decision = self.rollout_policy.choose_action(self.env, state)
        if decision.action in actions:
            return decision.action
        return self.rng.choice(actions)

    def _available_actions(self, state: PatientState) -> list[str]:
        actions = self.env.available_actions(state)
        if STOP_ACTION in actions and len(state.observed_tests) < max(self.config.min_observed_tests, 0):
            actions = [action for action in actions if action != STOP_ACTION]
        return actions
