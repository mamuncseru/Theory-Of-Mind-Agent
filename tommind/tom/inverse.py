"""Inverse planning: reading goals and beliefs back out of behaviour.

Perspective taking (Phase 5) is deductive — it works out what the other agent
*could* have seen. This is the other direction: given what they actually did,
which explanation fits?

The hypothesis space is a product of two things:

* a **goal** — what they are trying to achieve, from a candidate set;
* a **stance** — whose picture of the world they are acting on.
  ``TRACKED`` is the belief perspective taking attributed to them, stale bits and
  all. ``INFORMED`` is the ego's own belief projected onto them: "they know what
  I know."

Carrying both stances is what makes the false-belief conclusion *empirical*
rather than merely deductive. The ego does not only reason "she cannot have seen
me move it, so she must think it is still in box1" — it also watches her walk,
and if she heads for box1 the ``TRACKED`` stance gains posterior mass while
``INFORMED`` loses it. If she turns towards box2 instead, the ego revises: she
must have found out somehow. A purely deductive model cannot recover from that.

The likelihood is the Phase-4 planner's own softmax, evaluated in the belief the
hypothesis proposes. Behaviour and inference therefore share one cost model,
which is the only way the inference is fitting the agent that actually exists.

The update cycle is deliberately three-part and ordered, because the
distribution used to *predict* must be the same one used to *score*:

    sync(...)    roll every hypothesis' belief forward on the new observation
    predict()    mixture over hypotheses — this is the prediction under test
    record(...)  fold in the likelihood of what the other actually did
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

from ..agents import Goal, Planner, WorldBelief
from ..world import Action, AgentPosFact, InContainer, ItemLocFact, Observation, Wait
from .model import TheoryOfMind

#: Acting on the belief the ego attributed to them — false bits included.
TRACKED = "tracked"
#: Acting as though they know everything the ego knows.
INFORMED = "informed"
#: Prefix for "they believe the goal item is in this particular box". One stance
#: per box, so the ego can read the *content* of a belief off a trajectory:
#: somebody walking purposefully to box2 is somebody who thinks it is in box2.
LOCATED = "located:"


def located(container: str) -> str:
    return f"{LOCATED}{container}"


def located_container(stance: str) -> str | None:
    return stance[len(LOCATED):] if stance.startswith(LOCATED) else None

#: Probability floor for an action a hypothesis considers impossible. Small
#: enough to be crushing evidence, non-zero so one surprise cannot permanently
#: eliminate an otherwise good explanation.
FLOOR = 1e-6


@dataclass(frozen=True)
class Hypothesis:
    """A candidate explanation of the other agent: this goal, that worldview."""

    goal: Goal
    stance: str

    def describe(self) -> str:
        return f"{self.goal.describe()} [{self.stance}]"


class InversePlanner:
    """Bayesian posterior over (goal, stance), and predictions from the mixture."""

    def __init__(
        self,
        tom: TheoryOfMind,
        goals: Iterable[Goal],
        stances: Sequence[str] = (TRACKED, INFORMED),
        planner: Planner | None = None,
        floor: float = FLOOR,
    ):
        self.tom = tom
        self.other_id = tom.other_id
        self.planner = planner or Planner()
        self.floor = floor
        self.stances = tuple(stances)

        self.goals: list[Goal] = list(goals)
        self.hypotheses: list[Hypothesis] = [
            Hypothesis(goal, stance) for stance in self.stances for goal in self.goals
        ]
        start = -math.log(len(self.hypotheses)) if self.hypotheses else 0.0
        self.log_posterior: dict[Hypothesis, float] = {h: start for h in self.hypotheses}

        self._beliefs: dict[str, WorldBelief] = {}
        self._cached: dict[Hypothesis, dict[Action, float]] = {}
        self._time = 0
        self.evidence_count = 0

    # -- the cycle -------------------------------------------------------

    def sync(
        self,
        ego_belief: WorldBelief,
        ego_obs: Observation,
        ego_action: Action | None = None,
    ) -> None:
        """Advance every hypothesis' belief on the latest observation."""
        self.tom.update(ego_belief, ego_obs, ego_action=ego_action)
        self._time = ego_obs.time
        self._beliefs[TRACKED] = self.tom.model
        if INFORMED in self.stances:
            self._beliefs[INFORMED] = self._project(ego_belief, ego_obs.time)
        self._cached = {}

    def predict(self) -> dict[Action, float]:
        """``P(next action)`` as a posterior-weighted mixture over hypotheses."""
        posterior = self.posterior()
        if not posterior:
            return {Wait(): 1.0}

        self._cached = {h: self._distribution(h) for h in self.hypotheses}
        mixture: dict[Action, float] = defaultdict(float)
        for hypothesis, weight in posterior.items():
            for action, probability in self._cached[hypothesis].items():
                mixture[action] += weight * probability

        total = sum(mixture.values())
        if total <= 0:
            return {Wait(): 1.0}
        return {action: p / total for action, p in mixture.items()}

    def record(self, other_action: Action | None, seen: bool) -> None:
        """Fold in the evidence of one witnessed action.

        Unwitnessed actions are not evidence and are silently skipped — scoring
        them would mean inferring from data the ego never received.
        """
        if other_action is None or not seen or not self.hypotheses:
            return
        if not self._cached:
            self._cached = {h: self._distribution(h) for h in self.hypotheses}

        self.tom.note_action(other_action)
        for hypothesis in self.hypotheses:
            likelihood = self._cached[hypothesis].get(other_action, self.floor)
            self.log_posterior[hypothesis] += math.log(max(likelihood, self.floor))
        self.evidence_count += 1
        self._normalise()
        self.tom.goal_posterior = self.goal_posterior()

    # -- readouts --------------------------------------------------------

    def posterior(self) -> dict[Hypothesis, float]:
        if not self.hypotheses:
            return {}
        top = max(self.log_posterior.values())
        weights = {h: math.exp(lp - top) for h, lp in self.log_posterior.items()}
        total = sum(weights.values())
        return {h: w / total for h, w in weights.items()}

    def goal_posterior(self) -> dict[Goal, float]:
        """Marginal over goals — *what* they want, regardless of what they know."""
        marginal: dict[Goal, float] = defaultdict(float)
        for hypothesis, weight in self.posterior().items():
            marginal[hypothesis.goal] += weight
        return dict(marginal)

    def stance_posterior(self) -> dict[str, float]:
        """Marginal over stances — how likely it is they are acting on stale news.

        A high ``TRACKED`` weight is the ego's behavioural evidence that the
        other is labouring under a false belief.
        """
        marginal: dict[str, float] = defaultdict(float)
        for hypothesis, weight in self.posterior().items():
            marginal[hypothesis.stance] += weight
        return dict(marginal)

    def map_hypothesis(self) -> Hypothesis | None:
        posterior = self.posterior()
        if not posterior:
            return None
        best = max(posterior.values())
        return min((h for h, p in posterior.items() if p == best), key=lambda h: h.describe())

    def believed_location(self, item: str) -> tuple[object | None, float]:
        """Posterior-weighted best guess at where they think ``item`` is.

        A *marginal*, not the winning hypothesis' opinion. The distinction
        matters as soon as there is more than one way to be wrong: with a flat
        posterior the argmax hypothesis is decided by a tie-break, and reporting
        its private guess as "what they believe" would hand downstream policy a
        confident fabrication. Summing the mass that lands on each location
        instead means an undecided model reports whatever the evidence actually
        supports, which is usually the tracked belief.
        """
        weights: dict[object | None, float] = defaultdict(float)
        for hypothesis, probability in self.posterior().items():
            belief = self.belief_for(hypothesis)
            location = belief.get(ItemLocFact(item)) if belief is not None else None
            weights[location] += probability
        if not weights:
            return None, 0.0
        best = max(weights.values())
        winner = next(loc for loc, w in sorted(weights.items(), key=lambda kv: str(kv[0])) if w == best)
        return winner, best

    def predicted_belief(self) -> WorldBelief | None:
        """The ego's best estimate of the other agent's belief.

        Built from the tracked belief, with the goal item's location replaced by
        the posterior marginal — so a hypothesis only overrides perspective
        taking once the behaviour actually supports it.
        """
        best = self.map_hypothesis()
        if best is None:
            return None
        base = self._beliefs.get(TRACKED)
        if base is None:
            return self.belief_for(best)

        estimate = base.copy()
        for goal in {h.goal for h in self.hypotheses}:
            location, confidence = self.believed_location(goal.item)
            if location is not None and confidence > 0.5:
                estimate.believe(ItemLocFact(goal.item), location, self._time, source="inferred")
        return estimate

    def most_likely_goal(self) -> Goal | None:
        marginal = self.goal_posterior()
        if not marginal:
            return None
        best = max(marginal.values())
        return min((g for g, p in marginal.items() if p == best), key=lambda g: g.describe())

    def describe(self) -> str:
        lines = [f"posterior over explanations of {self.other_id} ({self.evidence_count} actions seen):"]
        ranked = sorted(self.posterior().items(), key=lambda kv: (-kv[1], kv[0].describe()))
        for hypothesis, weight in ranked:
            lines.append(f"  {weight:5.1%}  {hypothesis.describe()}")
        return "\n".join(lines)

    # -- internals -------------------------------------------------------

    def belief_for(self, hypothesis: Hypothesis) -> WorldBelief | None:
        """The worldview a hypothesis proposes the other agent is acting on.

        ``tracked`` and ``informed`` are shared across goals and cached. A
        ``located:`` stance is per-hypothesis, because "they think it is in box2"
        only means something once you say *what* they think is in box2 — so it is
        built from the tracked belief with that one fact overwritten.
        """
        container = located_container(hypothesis.stance)
        if container is None:
            return self._beliefs.get(hypothesis.stance)

        base = self._beliefs.get(TRACKED)
        if base is None:
            return None
        supposed = base.copy()
        supposed.believe(ItemLocFact(hypothesis.goal.item), InContainer(container), self._time)
        return supposed

    def _distribution(self, hypothesis: Hypothesis) -> dict[Action, float]:
        belief = self.belief_for(hypothesis)
        if belief is None:
            return {Wait(): 1.0}
        return self.planner.action_distribution(belief, self.other_id, hypothesis.goal)

    def _project(self, ego_belief: WorldBelief, time: int) -> WorldBelief:
        """"They know what I know" — the ego's belief worn by the other agent.

        Their *position* is carried over from perspective tracking rather than
        from the ego's belief, so that the two stances differ in exactly one
        respect: what is believed about the world. If they differed on where the
        agent is standing too, a stance comparison would be measuring two things
        at once.
        """
        projected = ego_belief.copy()
        projected.owner = self.other_id
        tracked_pos = self.tom.model.agent_position(self.other_id)
        if tracked_pos is not None:
            projected.believe(AgentPosFact(self.other_id), tracked_pos, time)
        return projected

    def _normalise(self) -> None:
        top = max(self.log_posterior.values())
        for hypothesis in self.log_posterior:
            self.log_posterior[hypothesis] -= top
