"""An agent that acts on what it believes.

This is the piece that makes the whole experiment honest. The partner or opponent
is not a script that walks a fixed route — it perceives, updates a belief, plans
against that belief, and moves. Hand it a stale belief and it will confidently
walk to the wrong box, open it, be surprised, and start searching. None of that
is authored; it is the planner running on bad data.

Which means predicting it is a genuine inference problem, and a theory-of-mind
model that gets it right has earned something.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from ..world import Action, Observation, Wait
from .belief import BeliefUpdate, WorldBelief
from .planner import Goal, Planner


@dataclass
class ActionRecord:
    """One decision, kept for the scorer and for inverse planning to consume."""

    time: int
    agent: str
    action: Action
    surprised: bool = False


class BeliefDrivenActor:
    """Perceive → update belief → plan on that belief → act."""

    def __init__(
        self,
        agent_id: str,
        belief: WorldBelief,
        goal: Goal,
        planner: Planner | None = None,
        rng: random.Random | None = None,
        sample: bool = False,
    ):
        self.agent_id = agent_id
        self.belief = belief
        self.goal = goal
        self.planner = planner or Planner()
        #: Sampling from the softmax makes the agent noisily rational, which is
        #: what the inverse-planning likelihood already assumes. Off by default
        #: so single-episode traces stay reproducible.
        self.sample = sample
        self.rng = rng or random.Random(0)
        self.history: list[ActionRecord] = []

    # -- the loop --------------------------------------------------------

    def observe(self, obs: Observation) -> BeliefUpdate:
        return self.belief.update(obs)

    def act(self, time: int = 0) -> Action:
        if self.sample:
            distribution = self.planner.action_distribution(self.belief, self.agent_id, self.goal)
            actions = sorted(distribution, key=lambda a: a.describe())
            weights = [distribution[a] for a in actions]
            action = self.rng.choices(actions, weights=weights, k=1)[0] if actions else Wait()
        else:
            action = self.planner.next_action(self.belief, self.agent_id, self.goal)
        self.history.append(ActionRecord(time=time, agent=self.agent_id, action=action))
        return action

    # -- introspection ---------------------------------------------------

    def cost_to_go(self) -> float:
        """How far the agent *believes* it is from done."""
        return self.planner.cost_to_go(
            self.belief.imagine(),
            self.agent_id,
            self.goal,
            self.belief.ruled_out.get(_item_key(self.goal), ()),
        )

    def believes_done(self) -> bool:
        return self.cost_to_go() <= 0.0

    def describe(self) -> str:
        return f"{self.agent_id} wants to {self.goal.describe()}\n{self.belief.describe()}"


def _item_key(goal: Goal):
    from ..world import ItemLocFact

    return ItemLocFact(goal.item)
