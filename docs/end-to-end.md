# End-to-End Guide

Every episode runs through the same five-stage pipeline: build a scenario by
playing a prologue, step both agents under strict `observe → predict → act →
record` ordering, and score the resulting `EpisodeResult` records against the
partner's true internal belief.

```mermaid
flowchart LR
  A["scenarios.py<br/>Prologue builds Setup"] --> B["runner.py<br/>observe() &amp; sync()"]
  B --> C["predictors.py<br/>predict() P(a_other)"]
  C --> D["ego.py &amp; actor.py<br/>act() &amp; env.step()"]
  D --> E["inverse.py<br/>record(other_action, seen)"]
  E -->|next tick| B
  D -->|done or budget| F["metrics.py<br/>score_episode() &amp; summaries"]
```

| Stage | Module | Primary entry points | Responsibility |
| --- | --- | --- | --- |
| 1. World & dynamics | `tommind/world/` | `GridMap`, `WorldState`, `Environment` | Room-scoped visibility, opaque containers, 8-verb action grammar |
| 2. Belief & planning | `tommind/agents/` | `WorldBelief`, `Planner`, `BeliefDrivenActor` | Last-observed-value belief with negative evidence; softmax-rational planner |
| 3. Perspective taking | `tommind/tom/` | `common_ground`, `attributed_observation`, `TheoryOfMind` | Credit observations over `visible_from(them) ∩ visible_from(me)`; derive false beliefs |
| 4. Inverse planning & arms | `tommind/tom/` | `InversePlanner`, `ToMPredictor`, `NoToMPredictor`, `build_predictors` | Posterior over `(goal, stance)` and four comparable `Predictor` arms |
| 5. Scenarios, policy & scoring | `tommind/agents/ego.py`, `tommind/eval/` | `EgoAgent`, `suite`, `run_episode`, `run_matrix`, `score_all` | Prologue-built scenarios, shared ego policy, ordered episode loop, metrics |

---

## 1. Build scenarios by playing a prologue

`tommind/eval/scenarios.py` defines 8 templates across two axes:

- **Mode:** `cooperative` (`coop_*`, `coop_division_*`) vs `competitive` (`comp_*`).
- **Epistemic condition:** `control` (partner is correctly informed), `ignorance`
  (partner never saw the item), and `false_belief` (partner saw the item in one
  box, left the room, and the ego moved it and shut the lids).

Every scenario is built inside `_Stage`, which executes real `Move`, `Open`,
`Take`, `Close`, and `Put` actions in `Environment`. Both agents' beliefs — and
the ego's `ego_tom_prior` — are updated by those observations. Nothing writes a
false belief directly into an agent's head.

```python
from tommind.eval.scenarios import suite

setups = suite(seeds=range(8))  # 112 Setup instances
```

Six templates run on both `two_room` and `three_room` (6 × 2 × 8 = 96
scenarios). The two division-of-labour templates (`coop_division_control` and
`coop_division_false_belief`) pin `three_room` because their geometry and
13-step budget are the test (2 × 1 × 8 = 16 scenarios), giving **112 scenarios**
in total.

## 2. Instantiate four isolated predictor arms

`build_predictors(...)` constructs one predictor per arm (`tom`, `no_tom`,
`frequency`, `uniform`), calling `tom_factory()` separately for each arm so
their internal `TheoryOfMind` models never share state.

- `tom` (`ToMPredictor`) runs `InversePlanner` over `TRACKED`, `INFORMED`, and
  one `located:<box>` stance per container.
- `no_tom` (`NoToMPredictor`) runs the exact same `InversePlanner` with
  `stances=(INFORMED,)`.
- `frequency` and `uniform` receive the same map geometry (`candidate_actions`)
  so they are not handicapped on physics; they only lack a mind model.

## 3. Run the ordered episode loop

`run_episode(setup, arm)` in `tommind/eval/runner.py` drives the ego (`EgoAgent`)
and the simulated partner (`BeliefDrivenActor`) in lockstep:

1. **Observe & sync:** `ego.observe(ego_obs, last_action=last_ego_action)`
   updates the ego's own `WorldBelief` and calls `predictor.sync(...)`.
2. **Predict:** `prediction = ego.predict()` produces the action distribution
   *before* the other agent moves.
3. **Act:** `ego.act(t)` consults only `predictor.predicted_belief()`,
   `predictor.goal_posterior()`, and `predictor.believed_location()`.
   `other.act(t)` plans greedily over `other_belief`.
4. **Snapshot for scoring:** `StepRecord` captures `seen`, `prediction`,
   `actual`, `modelled_location`, `true_location` (read from `other_belief`),
   `other_wrong`, and `inferred_goal`.
5. **Step & record:** `env.step(...)` resolves both actions, and
   `arms[arm].record(other_action, seen)` folds in the likelihood **only if
   `seen` is True**.

## 4. Score and aggregate

`tommind/eval/metrics.py` turns `EpisodeResult` lists into `EpisodeScore` and
`Summary` objects:

- `score_episode(result)` computes `accuracy`, `log_loss`, and
  `belief_accuracy` strictly over `seen` steps, and repeats them over the
  `other_wrong` subset (`fb_accuracy`, `fb_log_loss`, `fb_belief_accuracy`).
- `by_arm(scores)` and `by_condition(scores)` aggregate means and 95%
  percentile bootstrap confidence intervals (`bootstrap_ci`).
- `paired_difference(scores, "tom", "no_tom", pick)` computes paired bootstrap
  intervals over matched scenarios.

!!! note "Phase 10 status"
    The scoring functions are implemented in `tommind/eval/metrics.py` and run
    cleanly; dedicated unit tests and a CLI markdown report writer are the
    remaining pieces of Phase 10.
