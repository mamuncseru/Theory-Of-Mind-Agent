"""Planning inside a *believed* world.

Everything here operates on what an agent thinks is true, never on what is true.
That is the point: run the same planner on a stale belief and you get confidently
wrong behaviour, which is exactly what the theory-of-mind model has to predict.

The planner serves two masters.

* :meth:`Planner.next_action` picks what to do — a deterministic greedy policy
  over a short hierarchy (get to it → open it → pick it up → deliver it), with a
  search routine for when the goal item's location is unknown.
* :meth:`Planner.action_distribution` scores *every* available action with a
  softmax over cost-to-go. Inverse planning (Phase 6) needs a likelihood
  ``P(action | belief, goal)``, and it must come from the same cost model that
  drives behaviour, or the inference would be fitting a straw agent.

**The search heuristic.** When the item's location is unknown, the agent has to
open boxes. Cost-to-go is then the *expected* length of a sequential search:
visit the not-yet-ruled-out containers nearest-first, and assume a uniform prior
over which one holds the item. This has the properties the softmax needs — it
falls when a box is eliminated, so opening an empty box is still progress, and it
prefers the nearest unexamined box.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

from ..world import (
    Action,
    AtCell,
    Close,
    Container,
    Direction,
    Drop,
    Environment,
    FactValue,
    Held,
    InContainer,
    ItemLocFact,
    Move,
    Open,
    Position,
    Put,
    Take,
    Wait,
    WorldState,
)
from .belief import WorldBelief

#: Cost assigned to a goal the agent believes it cannot achieve at all.
UNREACHABLE = 1000.0

#: What each non-move action costs, in move-equivalents.
ACT_COST = 1.0


@dataclass(frozen=True)
class Goal:
    """Fetch ``item``; if ``dropoff`` is set, carry it there and put it down.

    One parameterised goal type covers everything the scenarios need — a
    cooperative delivery, a competitive race for a resource (``dropoff=None``,
    whoever grabs it wins), and the goal *space* that inverse planning searches
    over is just the cross product of plausible items and dropoffs.
    """

    item: str
    dropoff: Position | None = None

    def describe(self) -> str:
        where = f" to {self.dropoff}" if self.dropoff else ""
        return f"fetch {self.item}{where}"


class Planner:
    """A goal-conditioned, boundedly-rational policy over a belief."""

    def __init__(self, rationality: float = 1.5):
        #: Softmax inverse temperature. 0 is a random agent; large is greedy.
        #: Kept moderate so the likelihood stays informative rather than 0/1.
        self.rationality = rationality

    # -- behaviour -------------------------------------------------------

    def next_action(self, belief: WorldBelief, agent_id: str, goal: Goal) -> Action:
        """The greedy choice: whichever available action most reduces cost-to-go.

        Deriving behaviour from the same cost model that produces the likelihood
        keeps the two consistent by construction — a predictor that assumes
        rational pursuit of ``goal`` is assuming something true of this agent.
        """
        values = self.action_values(belief, agent_id, goal)
        if not values:
            return Wait()
        best = max(values.values())
        # Deterministic tie-break so traces are reproducible.
        return min((a for a, v in values.items() if v == best), key=lambda a: a.describe())

    def action_distribution(self, belief: WorldBelief, agent_id: str, goal: Goal) -> dict[Action, float]:
        """``P(action | belief, goal)`` under a Boltzmann-rational agent."""
        values = self.action_values(belief, agent_id, goal)
        if not values:
            return {Wait(): 1.0}
        return _softmax(values, self.rationality)

    def action_values(self, belief: WorldBelief, agent_id: str, goal: Goal) -> dict[Action, float]:
        """``-cost`` of each available action: take it, then finish optimally."""
        state = belief.imagine()
        if agent_id not in state.agents:
            return {}
        values: dict[Action, float] = {}
        for action in self.candidate_actions(state, agent_id):
            outcomes = self._outcomes(state, belief, agent_id, action, goal)
            if not outcomes:
                continue  # the agent believes this action would fail
            expected = sum(p * self.cost_to_go(after, agent_id, goal, ruled_out) for p, after, ruled_out in outcomes)
            values[action] = -(ACT_COST + expected)
        return values

    # -- the action set --------------------------------------------------

    def candidate_actions(self, state: WorldState, agent_id: str) -> list[Action]:
        """Actions worth considering from here.

        Deliberately excludes ``Tell``: the modelled agents are goal pursuers who
        do not communicate, so the prediction problem is about physical
        behaviour. The ego agent's own policy (Phase 9) adds ``Tell`` back,
        because deciding to inform someone is precisely a theory-of-mind act.
        """
        agent = state.agents[agent_id]
        actions: list[Action] = [Wait()]
        actions += [Move(d) for d, _ in state.grid.neighbours(agent.pos)]

        here = state.containers_at(agent.pos)
        for cid in here:
            container = state.containers[cid]
            actions.append(Close(cid) if container.is_open else Open(cid))

        if agent.holding is None:
            for item in state.items_at(agent.pos):
                actions.append(Take(item))
            for cid in here:
                if state.containers[cid].is_open:
                    actions += [Take(i) for i in state.contents_of(cid)]
        else:
            actions.append(Drop())
            actions += [Put(cid) for cid in here if state.containers[cid].is_open]
        return actions

    def _outcomes(
        self,
        state: WorldState,
        belief: WorldBelief,
        agent_id: str,
        action: Action,
        goal: Goal,
    ) -> list[tuple[float, WorldState, set[FactValue]]]:
        """Weighted futures that ``action`` could lead to, from the agent's own
        point of view. Returns ``[]`` if the agent believes the action fails.

        Almost everything is deterministic and yields a single future. Opening a
        box while the goal item is missing is the exception, and it has to be,
        because a single pessimistic future makes an agent *afraid to look*: if
        opening a box can only ever end in disappointment, then waiting scores
        better than searching and the agent freezes next to the very box it needs
        to check. Splitting the outcome — found it, with the prior probability
        this box is the one; still hunting, otherwise — restores the real value
        of information, and makes the value of looking come out exactly equal to
        the search cost it was budgeted at.
        """
        after = state.copy()
        result = Environment(after, turn_order=(agent_id,)).apply(agent_id, action)
        if not result.ok:
            return []

        ruled_out = set(belief.ruled_out.get(ItemLocFact(goal.item), ()))
        if not isinstance(action, Open) or goal.item in after.items:
            return [(1.0, after, ruled_out)]

        candidates = self._candidate_boxes(after, after.agents[agent_id].pos, ruled_out)
        opened = InContainer(action.container)
        if opened not in candidates:
            return [(1.0, after, ruled_out)]

        found_here = 1.0 / len(candidates)
        found = after.copy()
        found.items[goal.item] = opened

        missed = after
        missed_ruled_out = ruled_out | {opened}
        if found_here >= 1.0:
            return [(1.0, found, ruled_out)]
        return [(found_here, found, ruled_out), (1.0 - found_here, missed, missed_ruled_out)]

    def _candidate_boxes(
        self, state: WorldState, start: Position, ruled_out: set[FactValue]
    ) -> list[Container]:
        """Boxes that could still be hiding the item, nearest first.

        Only boxes are searched. Floor cells are visible from anywhere in their
        room, so an item lying in the open would already have been seen by anyone
        who had been there — a box is the only real hiding place in this world.
        """
        candidates = [
            container
            for cid, container in state.containers.items()
            if InContainer(cid) not in ruled_out and state.grid.distance(start, container.pos) is not None
        ]
        return sorted(candidates, key=lambda c: (state.grid.distance(start, c.pos), c.id))

    # -- the cost model --------------------------------------------------

    @staticmethod
    def believes_satisfied(state: WorldState, goal: Goal, agent_id: str) -> bool:
        """Is the goal met in this (possibly imagined) world?

        A delivery is done when the item is lying at the dropoff — by whoever put
        it there, which is what makes cooperative division of labour work. A bare
        fetch is done when ``agent_id`` is holding it.
        """
        location = state.items.get(goal.item)
        if goal.dropoff is None:
            return isinstance(location, Held) and location.agent == agent_id
        return isinstance(location, AtCell) and location.pos == goal.dropoff

    def cost_to_go(
        self,
        state: WorldState,
        agent_id: str,
        goal: Goal,
        ruled_out: Iterable[FactValue] = (),
    ) -> float:
        """Believed number of steps still needed to finish ``goal``."""
        agent = state.agents.get(agent_id)
        if agent is None:
            return UNREACHABLE
        grid = state.grid

        # Check for completion first. Without this the planner never notices it
        # has arrived: putting the item down at the dropoff would look like
        # throwing away a carried item and score worse than doing nothing.
        if self.believes_satisfied(state, goal, agent_id):
            return 0.0

        if agent.holding == goal.item:
            if goal.dropoff is None:
                return 0.0
            return _travel(grid, agent.pos, goal.dropoff) + ACT_COST

        # You have one pair of hands. Carrying something irrelevant costs a step
        # to put down before the goal item can be picked up — without this, the
        # planner sees grabbing junk as free and will happily take and drop an
        # unrelated item forever, since neither move changes the distance to the
        # thing it actually wants.
        encumbered = ACT_COST if agent.holding is not None else 0.0

        location = state.items.get(goal.item)
        if location is None:
            return encumbered + self._search_cost(state, agent.pos, goal, set(ruled_out))

        match location:
            case Held():
                return UNREACHABLE  # somebody else has it
            case AtCell(pos=pos):
                return (
                    encumbered
                    + _travel(grid, agent.pos, pos)
                    + ACT_COST
                    + self._delivery(grid, pos, goal)
                )
            case InContainer(container=cid):
                container = state.containers.get(cid)
                if container is None:
                    return UNREACHABLE
                opening = 0.0 if container.is_open else ACT_COST
                return (
                    encumbered
                    + _travel(grid, agent.pos, container.pos)
                    + opening
                    + ACT_COST
                    + self._delivery(grid, container.pos, goal)
                )
        return UNREACHABLE

    def _delivery(self, grid, pickup: Position, goal: Goal) -> float:
        if goal.dropoff is None:
            return 0.0
        return _travel(grid, pickup, goal.dropoff) + ACT_COST

    def _search_cost(
        self,
        state: WorldState,
        start: Position,
        goal: Goal,
        ruled_out: set[FactValue],
    ) -> float:
        """Expected cost of a nearest-first sweep of the boxes still in play.

        Candidates are searched in distance order under a uniform prior over
        which one holds the item, so the expectation is the mean of the
        cumulative cost of stopping at each candidate in turn.
        """
        remaining = self._candidate_boxes(state, start, ruled_out)
        if not remaining:
            return UNREACHABLE

        cumulative = 0.0
        here = start
        totals: list[float] = []
        for container in remaining:
            cumulative += _travel(state.grid, here, container.pos)
            cumulative += 0.0 if container.is_open else ACT_COST
            totals.append(cumulative + ACT_COST + self._delivery(state.grid, container.pos, goal))
            here = container.pos
        return sum(totals) / len(totals)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _travel(grid, source: Position, target: Position) -> float:
    steps = grid.distance(source, target)
    return UNREACHABLE if steps is None else float(steps)


def _softmax(values: Mapping[Action, float], beta: float) -> dict[Action, float]:
    if beta <= 0:
        weight = 1.0 / len(values)
        return {action: weight for action in values}
    top = max(values.values())
    weights = {action: math.exp(beta * (value - top)) for action, value in values.items()}
    total = sum(weights.values())
    return {action: weight / total for action, weight in weights.items()}


def most_likely(distribution: Mapping[Action, float]) -> Action:
    """Argmax with a deterministic tie-break."""
    if not distribution:
        return Wait()
    best = max(distribution.values())
    return min((a for a, p in distribution.items() if p == best), key=lambda a: a.describe())
