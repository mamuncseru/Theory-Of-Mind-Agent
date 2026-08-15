"""The theory-of-mind model: one agent's picture of another agent's mind.

Three things get tracked, which is the standard folk-psychological triple:

* **knows** — a :class:`~tommind.agents.belief.WorldBelief` maintained *on the
  other agent's behalf*, fed only observations the ego is willing to credit them
  with (see :mod:`tommind.tom.perspective`).
* **wants** — a posterior over goals, filled in by inverse planning (Phase 6).
  Until then it is the prior.
* **falsely believes** — not stored, derived. A false belief is just a place
  where the modelled belief and the ego's own belief disagree, and the ego is the
  one holding evidence. Deriving it means it cannot drift out of sync with the
  model, and it means the ego is honest about the limits of its own knowledge:
  it can only call a belief false if it thinks it knows better.

The asymmetry to keep in mind while reading: this class never sees ground truth.
It sees what the ego saw. Everything it concludes about the other agent's head is
built from that, which is why it can be wrong — and why the evaluation measures
how often it is right.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping

from ..agents import BeliefUpdate, Goal, WorldBelief
from ..world import (
    Action,
    AgentPosFact,
    FactKey,
    FactValue,
    GridMap,
    Observation,
    Position,
    describe_value,
)
from .perspective import attributed_observation, common_ground


@dataclass
class MindState:
    """A snapshot of the model, for traces and reports."""

    time: int
    other_seen: bool
    attributed_facts: int
    divergences: dict[FactKey, tuple[FactValue, FactValue]] = field(default_factory=dict)
    goal_posterior: dict[Goal, float] = field(default_factory=dict)


class TheoryOfMind:
    """What the ego thinks ``other_id`` knows, wants, and gets wrong."""

    def __init__(
        self,
        ego_id: str,
        other_id: str,
        grid: GridMap,
        container_positions: Mapping[str, Position],
        shared_prior: WorldBelief | None = None,
    ):
        self.ego_id = ego_id
        self.other_id = other_id
        self.grid = grid
        self.container_positions = dict(container_positions)

        #: The ego's model of the other's belief. Seeded from ``shared_prior``
        #: when the scenario begins with both agents having watched the same
        #: thing — common knowledge has to start somewhere.
        self.model: WorldBelief = (
            shared_prior.copy() if shared_prior is not None
            else WorldBelief(other_id, grid, self.container_positions)
        )
        self.model.owner = other_id

        #: Actions of the other agent that the ego actually witnessed. Inverse
        #: planning consumes this; gaps in it are gaps in the evidence.
        self.witnessed: list[tuple[int, Action]] = []
        self.goal_posterior: dict[Goal, float] = {}
        self.history: list[MindState] = []
        self._last_seen_at: Position | None = None
        self._last_seen_time: int = -1

    # -- perception ------------------------------------------------------

    def locate(self, ego_belief: WorldBelief) -> Position | None:
        """Where the ego currently believes the other agent is, or ``None``."""
        return ego_belief.agent_position(self.other_id)

    def update(
        self,
        ego_belief: WorldBelief,
        ego_obs: Observation,
        ego_action: Action | None = None,
        other_action: Action | None = None,
    ) -> BeliefUpdate:
        """Advance the model by one timestep.

        ``other_action`` is recorded only when the ego could actually see the
        other agent — you cannot do inverse planning on evidence you never
        received, and pretending otherwise would quietly inflate the results.
        """
        other_pos = ego_obs.facts.get(AgentPosFact(self.other_id))
        seen = isinstance(other_pos, Position)
        if seen:
            self._last_seen_at = other_pos
            self._last_seen_time = ego_obs.time

        attributed = attributed_observation(
            other_id=self.other_id,
            other_pos=other_pos if seen else None,
            ego_obs=ego_obs,
            grid=self.grid,
            container_positions=self.container_positions,
            ego_action=ego_action,
        )
        change = self.model.update(attributed)

        if seen and other_action is not None:
            self.witnessed.append((ego_obs.time, other_action))

        self.history.append(
            MindState(
                time=ego_obs.time,
                other_seen=seen,
                attributed_facts=len(attributed.facts),
                divergences=self.attributed_false_beliefs(ego_belief),
                goal_posterior=dict(self.goal_posterior),
            )
        )
        return change

    def note_action(self, action: Action, time: int | None = None) -> None:
        """Log an action the ego witnessed the other take."""
        when = time if time is not None else self._last_seen_time
        self.witnessed.append((when, action))

    # -- what the ego concludes -----------------------------------------

    def attributed_false_beliefs(
        self, ego_belief: WorldBelief
    ) -> dict[FactKey, tuple[FactValue, FactValue]]:
        """Facts where the ego thinks the other is wrong: ``{key: (theirs, mine)}``.

        Only counts facts the ego itself holds a belief about. Ignorance on the
        ego's part is not evidence of error on the other's.
        """
        wrong: dict[FactKey, tuple[FactValue, FactValue]] = {}
        for key in self.model.keys():
            theirs = self.model.get(key)
            mine = ego_belief.get(key)
            if mine is not None and mine != theirs:
                wrong[key] = (theirs, mine)
        return wrong

    def knowledge_gaps(self, ego_belief: WorldBelief, keys: Iterable[FactKey] | None = None) -> list[FactKey]:
        """Facts the ego knows and thinks the other does not — wrong *or* unaware.

        This is the list a cooperative agent draws on when deciding what is worth
        saying out loud.
        """
        candidates = list(keys) if keys is not None else list(ego_belief.keys())
        return [
            key
            for key in candidates
            if ego_belief.get(key) is not None and self.model.get(key) != ego_belief.get(key)
        ]

    def believes(self, key: FactKey) -> FactValue | None:
        return self.model.get(key)

    def sees_what_i_see(self, ego_obs: Observation) -> bool:
        """Is the other currently sharing the ego's field of view?"""
        pos = ego_obs.facts.get(AgentPosFact(self.other_id))
        return isinstance(pos, Position) and bool(common_ground(self.grid, ego_obs, pos))

    def steps_since_seen(self, now: int) -> int | None:
        if self._last_seen_time < 0:
            return None
        return now - self._last_seen_time

    # -- goals -----------------------------------------------------------

    def set_goal_prior(self, goals: Iterable[Goal]) -> None:
        goals = list(goals)
        if not goals:
            self.goal_posterior = {}
            return
        weight = 1.0 / len(goals)
        self.goal_posterior = {goal: weight for goal in goals}

    def most_likely_goal(self) -> Goal | None:
        if not self.goal_posterior:
            return None
        best = max(self.goal_posterior.values())
        return min(
            (g for g, p in self.goal_posterior.items() if p == best),
            key=lambda g: g.describe(),
        )

    # -- inspection ------------------------------------------------------

    def describe(self, ego_belief: WorldBelief | None = None) -> str:
        lines = [f"{self.ego_id}'s model of {self.other_id}:"]
        lines.append(f"  knows: {len(self.model)} facts")
        for key in sorted(self.model.keys(), key=lambda k: k.describe()):
            lines.append(f"    {key.describe()}: {describe_value(self.model.get(key))}")
        if self.goal_posterior:
            lines.append("  wants:")
            ranked = sorted(self.goal_posterior.items(), key=lambda kv: (-kv[1], kv[0].describe()))
            for goal, p in ranked:
                lines.append(f"    {goal.describe()}: {p:.2f}")
        if ego_belief is not None:
            wrong = self.attributed_false_beliefs(ego_belief)
            if wrong:
                lines.append("  falsely believes:")
                for key, (theirs, mine) in sorted(wrong.items(), key=lambda kv: kv[0].describe()):
                    lines.append(
                        f"    {key.describe()}: thinks {describe_value(theirs)},"
                        f" actually {describe_value(mine)}"
                    )
            else:
                lines.append("  falsely believes: nothing I know of")
        return "\n".join(lines)
