"""The simulator: what each agent gets to see, and what actions do.

Two things here carry most of the project's weight.

**The observation model** decides who learns what, and therefore where false
beliefs come from. An agent sees every cell of every room it stands in; it sees
the contents of a container only while that container is open. Nothing else
reaches it. Move an item while someone is in another room and their belief goes
stale on its own.

**Negative evidence** is the other half. An observation reports not just what was
seen but *where the agent looked* — which cells and which open containers were
fully enumerated. Without that, an agent who opens a box and finds it empty would
go on believing the ball is inside, and would never search anywhere else. With
it, a false belief gets falsified exactly when the agent bumps into reality,
which is what makes the behaviour worth predicting.

Turn semantics: every agent chooses its action from the state at the top of the
step, then the actions resolve in a fixed order. Conflicts (two agents grabbing
one item) go to whoever comes first in the turn order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

from .actions import (
    Action,
    ActionResult,
    Close,
    Drop,
    Move,
    Open,
    Put,
    Take,
    Tell,
    Wait,
)
from .types import (
    AgentPosFact,
    AtCell,
    ContainerOpenFact,
    FactKey,
    FactValue,
    Held,
    InContainer,
    ItemLocFact,
    Position,
    WorldState,
)


@dataclass(frozen=True)
class Message:
    """A fact asserted by one agent to another."""

    speaker: str
    fact: FactKey
    value: FactValue


@dataclass(frozen=True)
class Observation:
    """Everything one agent perceives at one timestep.

    ``facts`` is what was seen. ``visible_cells`` and ``open_containers`` are
    where the agent *looked*, which lets a belief update rule conclude "the ball
    is not here" from the absence of the ball in ``facts``.
    """

    agent: str
    time: int
    pos: Position
    holding: str | None = None
    visible_cells: frozenset[Position] = frozenset()
    open_containers: frozenset[str] = frozenset()
    facts: Mapping[FactKey, FactValue] = field(default_factory=dict)
    messages: tuple[Message, ...] = ()

    def sees_agent(self, agent_id: str) -> bool:
        return AgentPosFact(agent_id) in self.facts

    def item_seen_at(self, item: str) -> FactValue | None:
        return self.facts.get(ItemLocFact(item))


class Environment:
    """Applies actions to a :class:`WorldState` and hands out observations."""

    def __init__(self, state: WorldState, turn_order: Sequence[str] | None = None):
        self.state = state
        self.turn_order: tuple[str, ...] = tuple(turn_order or sorted(state.agents))
        unknown = set(self.turn_order) - set(state.agents)
        if unknown:
            raise ValueError(f"turn order names unknown agents: {sorted(unknown)}")
        self._pending: dict[str, list[Message]] = {a: [] for a in state.agents}

    # -- perception ------------------------------------------------------

    def observe(self, agent_id: str) -> Observation:
        """What ``agent_id`` perceives from where it currently stands."""
        state = self.state
        agent = state.agents[agent_id]
        visible = state.grid.visible_from(agent.pos)

        facts: dict[FactKey, FactValue] = {}
        visible_agents = {agent_id}
        for other_id, other in state.agents.items():
            if other.pos in visible:
                facts[AgentPosFact(other_id)] = other.pos
                visible_agents.add(other_id)

        open_containers: set[str] = set()
        for cid, container in state.containers.items():
            if container.pos in visible:
                facts[ContainerOpenFact(cid)] = container.is_open
                if container.is_open:
                    open_containers.add(cid)

        for item, loc in state.items.items():
            if isinstance(loc, AtCell) and loc.pos in visible:
                facts[ItemLocFact(item)] = loc
            elif isinstance(loc, InContainer) and loc.container in open_containers:
                facts[ItemLocFact(item)] = loc
            elif isinstance(loc, Held) and loc.agent in visible_agents:
                facts[ItemLocFact(item)] = loc

        messages = tuple(self._pending.get(agent_id, ()))
        return Observation(
            agent=agent_id,
            time=state.time,
            pos=agent.pos,
            holding=agent.holding,
            visible_cells=visible,
            open_containers=frozenset(open_containers),
            facts=facts,
            messages=messages,
        )

    def observations(self) -> dict[str, Observation]:
        return {a: self.observe(a) for a in self.state.agents}

    # -- transition ------------------------------------------------------

    def step(self, actions: Mapping[str, Action]) -> dict[str, ActionResult]:
        """Resolve one timestep. Actions were chosen against the state at entry."""
        self._pending = {a: [] for a in self.state.agents}
        results: dict[str, ActionResult] = {}
        for agent_id in self.turn_order:
            action = actions.get(agent_id)
            if action is None:
                continue
            results[agent_id] = self.apply(agent_id, action)
        self.state.time += 1
        return results

    def apply(self, agent_id: str, action: Action) -> ActionResult:
        """Apply a single action. Illegal actions fail quietly and change nothing.

        An agent acting on a false belief will try impossible things constantly —
        that is not an error, it is the signal.
        """
        state = self.state
        agent = state.agents.get(agent_id)
        if agent is None:
            return ActionResult.failure(f"no such agent {agent_id!r}")

        match action:
            case Wait():
                return ActionResult.success()

            case Move(direction=direction):
                target = agent.pos.step(direction)
                if not state.grid.is_passable(target):
                    return ActionResult.failure(f"cannot move {direction.value} into {target}")
                state.agents[agent_id] = agent.moved(target)
                return ActionResult.success()

            case Open(container=cid) | Close(container=cid):
                container = state.containers.get(cid)
                if container is None:
                    return ActionResult.failure(f"no such container {cid!r}")
                if container.pos != agent.pos:
                    return ActionResult.failure(f"{cid} is not here")
                want_open = isinstance(action, Open)
                if container.is_open == want_open:
                    return ActionResult.failure(f"{cid} is already {'open' if want_open else 'closed'}")
                state.containers[cid] = container.opened(want_open)
                return ActionResult.success()

            case Take(item=item):
                if agent.holding is not None:
                    return ActionResult.failure(f"already holding {agent.holding}")
                loc = state.items.get(item)
                if loc is None:
                    return ActionResult.failure(f"no such item {item!r}")
                if isinstance(loc, AtCell):
                    if loc.pos != agent.pos:
                        return ActionResult.failure(f"{item} is not here")
                elif isinstance(loc, InContainer):
                    container = state.containers.get(loc.container)
                    if container is None or container.pos != agent.pos:
                        return ActionResult.failure(f"{item} is not here")
                    if not container.is_open:
                        return ActionResult.failure(f"{loc.container} is closed")
                else:
                    return ActionResult.failure(f"{item} is held by {loc.agent}")
                state.items[item] = Held(agent_id)
                state.agents[agent_id] = agent.carrying(item)
                return ActionResult.success()

            case Drop():
                if agent.holding is None:
                    return ActionResult.failure("not holding anything")
                state.items[agent.holding] = AtCell(agent.pos)
                state.agents[agent_id] = agent.carrying(None)
                return ActionResult.success()

            case Put(container=cid):
                if agent.holding is None:
                    return ActionResult.failure("not holding anything")
                container = state.containers.get(cid)
                if container is None:
                    return ActionResult.failure(f"no such container {cid!r}")
                if container.pos != agent.pos:
                    return ActionResult.failure(f"{cid} is not here")
                if not container.is_open:
                    return ActionResult.failure(f"{cid} is closed")
                state.items[agent.holding] = InContainer(cid)
                state.agents[agent_id] = agent.carrying(None)
                return ActionResult.success()

            case Tell(listener=listener, fact=fact, value=value):
                other = state.agents.get(listener)
                if other is None:
                    return ActionResult.failure(f"no such agent {listener!r}")
                if other.pos not in state.grid.visible_from(agent.pos):
                    return ActionResult.failure(f"{listener} is out of earshot")
                self._pending.setdefault(listener, []).append(
                    Message(speaker=agent_id, fact=fact, value=value)
                )
                return ActionResult.success()

        return ActionResult.failure(f"unhandled action {action!r}")

    # -- convenience -----------------------------------------------------

    def legal_moves(self, agent_id: str) -> list[Move]:
        agent = self.state.agents[agent_id]
        return [Move(d) for d, _ in self.state.grid.neighbours(agent.pos)]

    def copy(self) -> "Environment":
        """A detached environment sharing the map but not the state."""
        return Environment(self.state.copy(), self.turn_order)


def cells_of_rooms(state: WorldState, room_ids: Iterable[str]) -> frozenset[Position]:
    cells: set[Position] = set()
    for room_id in room_ids:
        cells |= state.grid.room_cells(room_id)
    return frozenset(cells)
