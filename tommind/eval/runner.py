"""Running one episode, and recording everything the report will need.

The loop enforces the ordering the inference depends on: the ego observes, then
predicts, then both agents act, and only then is the predictor told what the
other agent actually did. Predicting *after* seeing the move would be marking
your own homework, and the ordering is the only thing standing between this
experiment and that.

Scoring reads two things the ego never can — the other agent's real internal
belief and the true world state — which is the whole reason the partner is a
simulated :class:`~tommind.agents.actor.BeliefDrivenActor` rather than a script.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from ..agents import BeliefDrivenActor, EgoAgent, Goal, Planner, Task, WorldBelief
from ..tom import TheoryOfMind, build_predictors
from ..world import Action, AgentPosFact, ItemLocFact, world_facts
from .scenarios import Setup


@dataclass
class StepRecord:
    """One timestep, from the scorer's point of view."""

    time: int
    seen: bool
    prediction: dict[Action, float]
    actual: Action | None
    #: What the arm thinks the other agent believes about the goal item.
    modelled_location: Any = None
    #: What the other agent actually believes about it.
    true_location: Any = None
    #: Whether the other agent's belief is wrong *right now*.
    other_wrong: bool = False
    inferred_goal: Goal | None = None


@dataclass
class EpisodeResult:
    scenario: str
    template: str
    mode: str
    condition: str
    layout: str
    seed: int
    arm: str
    success: bool
    steps: int
    budget: int
    true_goal: Goal
    final_inferred_goal: Goal | None
    told_anything: bool
    records: list[StepRecord] = field(default_factory=list)

    @property
    def goal_correct(self) -> bool:
        return self.final_inferred_goal == self.true_goal


def run_episode(setup: Setup, arm: str, planner: Planner | None = None) -> EpisodeResult:
    """Play one scenario with one predictor arm driving the ego."""
    env = setup.env
    grid = env.state.grid
    boxes = setup.container_positions
    planner = planner or Planner()

    ego_belief = setup.ego_belief
    other_belief = setup.other_belief

    arms = build_predictors(
        setup.ego_id,
        setup.other_id,
        lambda: TheoryOfMind(
            setup.ego_id, setup.other_id, grid, boxes, shared_prior=setup.ego_tom_prior
        ),
        setup.goal_space,
        containers=list(boxes),
        planner=planner,
    )
    if arm not in arms:
        raise KeyError(f"unknown arm {arm!r}; have {sorted(arms)}")

    ego = EgoAgent(
        setup.ego_id,
        ego_belief,
        Task(list(setup.task_goals), mode=setup.mode),
        arms[arm],
        planner=planner,
    )
    other = BeliefDrivenActor(setup.other_id, other_belief, setup.other_goal, planner=planner)

    goal_key = ItemLocFact(setup.other_goal.item)
    records: list[StepRecord] = []
    last_ego_action: Action | None = None
    success = False
    steps = 0

    for t in range(setup.budget):
        steps = t + 1
        ego_obs = env.observe(setup.ego_id)
        ego.observe(ego_obs, last_action=last_ego_action)
        prediction = ego.predict()
        seen = AgentPosFact(setup.other_id) in ego_obs.facts

        other.observe(env.observe(setup.other_id))
        ego_action = ego.act(t)
        other_action = other.act(t)

        modelled = arms[arm].predicted_belief()
        records.append(
            StepRecord(
                time=t,
                seen=seen,
                prediction=prediction,
                actual=other_action,
                modelled_location=modelled.get(goal_key) if modelled is not None else None,
                true_location=other_belief.get(goal_key),
                other_wrong=goal_key in other_belief.divergence(world_facts(env.state)),
                inferred_goal=arms[arm].most_likely_goal(),
            )
        )

        env.step({setup.ego_id: ego_action, setup.other_id: other_action})
        last_ego_action = ego_action
        arms[arm].record(other_action, seen)

        if setup.success(env.state):
            success = True
            break

    layout = next((tag for tag in setup.tags if tag.endswith("room")), "unknown")
    return EpisodeResult(
        scenario=setup.name,
        template=setup.template,
        mode=setup.mode,
        condition=setup.condition,
        layout=layout,
        seed=setup.seed,
        arm=arm,
        success=success,
        steps=steps,
        budget=setup.budget,
        true_goal=setup.other_goal,
        final_inferred_goal=arms[arm].most_likely_goal(),
        told_anything=bool(ego.told),
        records=records,
    )


def run_matrix(setups, arms=("tom", "no_tom", "frequency", "uniform")) -> list[EpisodeResult]:
    """Every arm on every scenario. Each run rebuilds the scenario, because an
    episode mutates its world and the arms must all start from the same one."""
    from .scenarios import build

    results: list[EpisodeResult] = []
    for setup in setups:
        for arm in arms:
            fresh = build(setup.template, seed=setup.seed, layout_name=setup.layout_name)
            results.append(run_episode(fresh, arm))
    return results
