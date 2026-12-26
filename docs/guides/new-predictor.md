# Adding a predictor arm

Every arm in `tommind` implements the `Predictor` protocol in
`tommind/tom/predictors.py`. Because `EgoAgent` and `run_episode` talk only to
this interface, a new arm (for example, the planned Phase 11 LLM predictor) can
be dropped into the evaluation matrix without touching the policy or the
scorer.

## The `Predictor` protocol

```python
from typing import Protocol, runtime_checkable
from tommind.agents import Goal, WorldBelief
from tommind.world import Action, Observation

@runtime_checkable
class Predictor(Protocol):
    name: str

    def sync(
        self,
        ego_belief: WorldBelief,
        ego_obs: Observation,
        ego_action: Action | None = None,
    ) -> None: ...

    def predict(self) -> dict[Action, float]: ...

    def record(self, other_action: Action | None, seen: bool) -> None: ...

    def predicted_belief(self) -> WorldBelief | None: ...

    def goal_posterior(self) -> dict[Goal, float]: ...

    def most_likely_goal(self) -> Goal | None: ...
```

## Contracts every arm must respect

1. **Private state:** never share a `TheoryOfMind` or mutable `WorldBelief`
   between arms. `build_predictors` accepts a `tom_factory` callable and
   invokes it once per arm so inference cannot leak across arms.
2. **Predict before record:** `run_episode` always calls `sync` → `predict` →
   `env.step` → `record`. Your `predict()` must return a valid probability
   distribution over `Action`s summing to `1.0` *before* seeing `other_action`.
3. **Visibility gating:** `record(other_action, seen)` is called on every step,
   including steps where `seen` is `False`. Ignore `other_action` when `seen`
   is `False` — otherwise the arm is consuming evidence the ego never received.
4. **Honest abstention:** if an arm does not model beliefs or goals (like
   `FrequencyPredictor` and `UniformPredictor`), return `None` from
   `predicted_belief()` and `{}` / `None` from `goal_posterior()` /
   `most_likely_goal()`. In `metrics.py`, `None` counts as a miss on
   `belief_accuracy`.
5. **Optional movement hunch:** if your arm wants to support competitive
   lead-borrowing at a looser threshold than `Tell`, also expose
   `believed_location(item: str) -> tuple[object | None, float]`. `EgoAgent`
   checks for it with `getattr(self.predictor, "believed_location", None)`.

## Wiring it into `build_predictors`

Register the arm in `build_predictors(...)` in `tommind/tom/predictors.py` and
pass its name to `run_episode(setup, arm="my_arm")` or
`run_matrix(setups, arms=(..., "my_arm"))`. Add a test in
`tests/test_predictors.py` checking that `isinstance(arm, Predictor)` is `True`
and that `predict()` sums to `1.0` on every step.
