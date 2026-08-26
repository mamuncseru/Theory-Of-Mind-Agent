"""Predictors of another agent's behaviour, and the baselines to beat.

Every arm of the experiment implements the same three-beat cycle, so the harness
can drive them interchangeably and the comparison stays honest:

    sync(...)     take in the ego's latest observation
    predict()     a distribution over the other agent's next action
    record(...)   be told what they actually did

The four arms, in order of how much mind they attribute:

* :class:`ToMPredictor` — the full model. Perspective tracking supplies a belief
  the other agent might be acting on; inverse planning weighs that against the
  possibility that they are as well-informed as the ego.
* :class:`NoToMPredictor` — **the control**. Literally the same
  :class:`~tommind.tom.inverse.InversePlanner` with the ``tracked`` stance
  deleted. Same planner, same rationality, same goal space, same rule about
  which actions count as evidence. It infers goals by inverse planning exactly
  as the full model does; the one thing it cannot represent is the other agent
  knowing something different from itself. Any gap between these two arms is
  attributable to that and nothing else.
* :class:`FrequencyPredictor` — no model of mind at all, just "they tend to do
  what they have been doing".
* :class:`UniformPredictor` — the floor.

The two floors are given the same *geometry* as the modelling arms: they know the
layout and which actions are physically available where the other agent is
standing. Handicapping them on that would inflate the headline and measure the
wrong thing. What they lack is a mind to attribute.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Mapping, Protocol, Sequence, runtime_checkable

from ..agents import Goal, Planner, WorldBelief
from ..world import Action, AgentPosFact, Observation, Position, Wait, action_label
from .inverse import INFORMED, TRACKED, InversePlanner, located
from .model import TheoryOfMind


@runtime_checkable
class Predictor(Protocol):
    """What the evaluation harness needs from any arm."""

    name: str

    def sync(self, ego_belief: WorldBelief, ego_obs: Observation, ego_action: Action | None = None) -> None: ...

    def predict(self) -> dict[Action, float]: ...

    def record(self, other_action: Action | None, seen: bool) -> None: ...

    def predicted_belief(self) -> WorldBelief | None: ...

    def goal_posterior(self) -> dict[Goal, float]: ...

    def most_likely_goal(self) -> Goal | None: ...


# --------------------------------------------------------------------------
# the modelling arms
# --------------------------------------------------------------------------


class _InverseBacked:
    """Shared body of the two arms that actually reason about the other agent.

    They differ only in the stances handed to the inverse planner, which is the
    whole point of the experiment — so that difference is a constructor
    argument and nothing else is duplicated.
    """

    def __init__(
        self,
        name: str,
        tom: TheoryOfMind,
        goals: Iterable[Goal],
        stances: Sequence[str],
        planner: Planner | None = None,
    ):
        self.name = name
        self.tom = tom
        self.inverse = InversePlanner(tom, goals, stances=stances, planner=planner)

    def sync(self, ego_belief: WorldBelief, ego_obs: Observation, ego_action: Action | None = None) -> None:
        self.inverse.sync(ego_belief, ego_obs, ego_action=ego_action)

    def predict(self) -> dict[Action, float]:
        return self.inverse.predict()

    def record(self, other_action: Action | None, seen: bool) -> None:
        self.inverse.record(other_action, seen)

    def predicted_belief(self) -> WorldBelief | None:
        return self.inverse.predicted_belief()

    def goal_posterior(self) -> dict[Goal, float]:
        return self.inverse.goal_posterior()

    def most_likely_goal(self) -> Goal | None:
        return self.inverse.most_likely_goal()

    def stance_posterior(self) -> dict[str, float]:
        return self.inverse.stance_posterior()

    def believed_location(self, item: str) -> tuple[object | None, float]:
        """Best guess at where they think ``item`` is, with how sure we are.

        Separate from :meth:`predicted_belief` because the two are used for
        decisions with very different costs of being wrong. Telling somebody a
        fact on a hunch is bad — it plants a claim in their head and cannot be
        taken back — so that path takes only a confident marginal. Walking east
        on a hunch is cheap and revisable, so a caller who is choosing a
        direction is entitled to act on a weaker signal.
        """
        return self.inverse.believed_location(item)

    def describe(self) -> str:
        return self.inverse.describe()


class ToMPredictor(_InverseBacked):
    """The full theory-of-mind arm.

    Three kinds of stance are in play: the belief perspective taking attributed
    to them, the ego's own belief projected onto them, and one hypothesis per box
    of the form "they think it is in there". The last of these lets the ego read
    the *content* of somebody's belief off their trajectory, which is what makes
    it possible to follow a better-informed rival to a prize the ego cannot find.

    Every one of those stances is an instance of the same single capability:
    representing a belief the ego does not itself hold. That is precisely what
    the control cannot do, which keeps the ablation on one axis.
    """

    def __init__(
        self,
        tom: TheoryOfMind,
        goals: Iterable[Goal],
        containers: Iterable[str] = (),
        planner: Planner | None = None,
    ):
        stances = (TRACKED, INFORMED) + tuple(located(c) for c in sorted(containers))
        super().__init__("tom", tom, goals, stances=stances, planner=planner)

    def attributes_false_belief(self, ego_belief: WorldBelief) -> bool:
        """Does this arm currently think the other agent is wrong about something?"""
        return bool(self.tom.attributed_false_beliefs(ego_belief))


class NoToMPredictor(_InverseBacked):
    """The control: everything except the ability to model a different worldview.

    It still infers *goals* from behaviour by inverse planning. What it cannot do
    is entertain the possibility that the other agent's picture of the world
    differs from its own — so when the ball moves behind someone's back, this arm
    predicts they will walk to where the ball actually is.
    """

    def __init__(self, tom: TheoryOfMind, goals: Iterable[Goal], planner: Planner | None = None):
        super().__init__("no_tom", tom, goals, stances=(INFORMED,), planner=planner)

    def predicted_belief(self) -> WorldBelief | None:
        # By construction this arm's model of the other mind *is* its own belief.
        return self.inverse._beliefs.get(INFORMED)


# --------------------------------------------------------------------------
# floors
# --------------------------------------------------------------------------


class _GeometryOnly:
    """Base for arms that know the map but attribute no mind.

    Both floors need the set of actions physically open to the other agent,
    which they derive the same way the planner does — from the ego's imagined
    world at the other agent's last known position.
    """

    def __init__(self, name: str, other_id: str, tom: TheoryOfMind, planner: Planner | None = None):
        self.name = name
        self.other_id = other_id
        self.tom = tom
        self.planner = planner or Planner()
        self._available: list[Action] = []

    def sync(self, ego_belief: WorldBelief, ego_obs: Observation, ego_action: Action | None = None) -> None:
        self.tom.update(ego_belief, ego_obs, ego_action=ego_action)
        state = ego_belief.imagine()
        pos = ego_obs.facts.get(AgentPosFact(self.other_id))
        if not isinstance(pos, Position):
            pos = self.tom.model.agent_position(self.other_id)
        if isinstance(pos, Position) and self.other_id not in state.agents:
            from ..world import AgentState

            state.agents[self.other_id] = AgentState(self.other_id, pos)
        self._available = (
            self.planner.candidate_actions(state, self.other_id)
            if self.other_id in state.agents
            else [Wait()]
        )

    def predicted_belief(self) -> WorldBelief | None:
        return None

    def goal_posterior(self) -> dict[Goal, float]:
        return {}

    def most_likely_goal(self) -> Goal | None:
        return None


class UniformPredictor(_GeometryOnly):
    """Every physically available action is equally likely. The floor."""

    def __init__(self, other_id: str, tom: TheoryOfMind, planner: Planner | None = None):
        super().__init__("uniform", other_id, tom, planner)

    def predict(self) -> dict[Action, float]:
        if not self._available:
            return {Wait(): 1.0}
        weight = 1.0 / len(self._available)
        return {action: weight for action in self._available}

    def record(self, other_action: Action | None, seen: bool) -> None:
        return None


class FrequencyPredictor(_GeometryOnly):
    """"They will keep doing what they have been doing."

    Counts the *kinds* of action witnessed so far — move, open, take — and
    spreads that distribution over whatever is currently available, with
    add-one smoothing. It picks up gross habits without any notion that the
    other agent has a point of view.
    """

    def __init__(self, other_id: str, tom: TheoryOfMind, planner: Planner | None = None):
        super().__init__("frequency", other_id, tom, planner)
        self.counts: Counter[str] = Counter()

    def predict(self) -> dict[Action, float]:
        if not self._available:
            return {Wait(): 1.0}
        weights = {action: 1.0 + self.counts.get(action_label(action), 0) for action in self._available}
        # Actions of one kind share that kind's mass rather than each claiming it.
        per_label: Counter[str] = Counter(action_label(a) for a in self._available)
        weights = {a: w / per_label[action_label(a)] for a, w in weights.items()}
        total = sum(weights.values())
        return {action: w / total for action, w in weights.items()}

    def record(self, other_action: Action | None, seen: bool) -> None:
        if other_action is not None and seen:
            self.counts[action_label(other_action)] += 1


def build_predictors(
    ego_id: str,
    other_id: str,
    tom_factory,
    goals: Iterable[Goal],
    containers: Iterable[str] = (),
    planner: Planner | None = None,
) -> dict[str, Predictor]:
    """One fresh predictor per arm, each with its own private mind model.

    They must not share a :class:`TheoryOfMind`: the arms consume evidence
    differently, and a shared model would let one arm's inference leak into
    another's. ``tom_factory`` is called once per arm for that reason.
    """
    goals = list(goals)
    containers = list(containers or ())
    return {
        "tom": ToMPredictor(tom_factory(), goals, containers=containers, planner=planner),
        "no_tom": NoToMPredictor(tom_factory(), goals, planner=planner),
        "frequency": FrequencyPredictor(other_id, tom_factory(), planner=planner),
        "uniform": UniformPredictor(other_id, tom_factory(), planner=planner),
    }
