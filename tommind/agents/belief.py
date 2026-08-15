"""Belief: what an agent takes the world to be.

A belief is a **last-observed-value store**. Every fact carries the value the
agent last had evidence for and when. Nothing decays on its own and nothing is
magically refreshed, so a belief goes stale precisely when the world changes out
of sight. That is the whole mechanism behind false belief in this project — there
is no flag anywhere that says "this belief is false".

Three things update a belief:

* **Positive evidence** — you saw it, so that is where it is.
* **Negative evidence** — you looked somewhere and it was not there. Recorded as
  a *ruled-out* value rather than by simply forgetting, because an agent that
  merely forgets will search the same empty box forever. Ruling out is what makes
  a searcher move on to the next candidate, and that is behaviour worth
  predicting.
* **Testimony** — somebody told you. Believed on receipt; :class:`WorldBelief`
  keeps the provenance so a downstream policy could choose to discount it.

The store is deliberately dumb. All the cleverness about *someone else's* belief
lives in :mod:`tommind.tom`, which drives one of these per modelled agent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Iterator, Mapping

from ..world import (
    AgentPosFact,
    AgentState,
    AtCell,
    Container,
    ContainerOpenFact,
    FactKey,
    FactValue,
    GridMap,
    Held,
    InContainer,
    ItemLocFact,
    ItemLocation,
    Message,
    Observation,
    Position,
    WorldState,
    describe_value,
)

OBSERVED = "observed"
TOLD = "told"
PRIOR = "prior"


@dataclass(frozen=True)
class BeliefEntry:
    """A held belief, with when and how it was acquired."""

    value: FactValue
    time: int
    source: str = OBSERVED

    def describe(self) -> str:
        return f"{describe_value(self.value)} (as of t={self.time}, {self.source})"


class WorldBelief:
    """One agent's picture of the world.

    Absence of a key means *unknown* — genuinely no opinion, which is different
    from believing something wrong. Both states matter: unknown drives search,
    wrong drives confident error.
    """

    def __init__(self, owner: str, grid: GridMap, container_positions: Mapping[str, Position] = ()):
        self.owner = owner
        self.grid = grid
        self.facts: dict[FactKey, BeliefEntry] = {}
        self.ruled_out: dict[FactKey, set[FactValue]] = {}
        self.last_update: int = -1
        # Where the boxes are is part of the static layout, so it is common
        # knowledge. Only whether a box is open, and what is inside, is learned.
        self.container_positions: dict[str, Position] = dict(container_positions or {})

    # -- access ----------------------------------------------------------

    def get(self, key: FactKey) -> FactValue | None:
        entry = self.facts.get(key)
        return entry.value if entry else None

    def entry(self, key: FactKey) -> BeliefEntry | None:
        return self.facts.get(key)

    def knows(self, key: FactKey) -> bool:
        return key in self.facts

    def is_ruled_out(self, key: FactKey, value: FactValue) -> bool:
        return value in self.ruled_out.get(key, ())

    def item_location(self, item: str) -> FactValue | None:
        return self.get(ItemLocFact(item))

    def agent_position(self, agent: str) -> Position | None:
        value = self.get(AgentPosFact(agent))
        return value if isinstance(value, Position) else None

    def container_is_open(self, container: str) -> bool:
        """Unknown containers are assumed closed — you have to open them anyway,
        so the pessimistic default never makes a plan wrong, only longer."""
        value = self.get(ContainerOpenFact(container))
        return bool(value)

    def keys(self) -> Iterator[FactKey]:
        yield from self.facts

    def __len__(self) -> int:
        return len(self.facts)

    # -- mutation --------------------------------------------------------

    def believe(self, key: FactKey, value: FactValue, time: int, source: str = OBSERVED) -> None:
        """Adopt a value. Direct evidence for a value un-rules it out."""
        self.facts[key] = BeliefEntry(value=value, time=time, source=source)
        self.ruled_out.get(key, set()).discard(value)

    def rule_out(self, key: FactKey, value: FactValue) -> None:
        """Record that a value does *not* hold, dropping it if currently believed."""
        self.ruled_out.setdefault(key, set()).add(value)
        entry = self.facts.get(key)
        if entry is not None and entry.value == value:
            del self.facts[key]

    def copy(self) -> "WorldBelief":
        clone = WorldBelief(self.owner, self.grid, self.container_positions)
        clone.facts = dict(self.facts)
        clone.ruled_out = {k: set(v) for k, v in self.ruled_out.items()}
        clone.last_update = self.last_update
        return clone

    # -- the update rule -------------------------------------------------

    def update(self, obs: Observation) -> "BeliefUpdate":
        """Fold one observation in. Returns a record of what changed, which the
        ToM model reuses to reason about what *another* agent just learned."""
        change = BeliefUpdate(time=obs.time)

        for key, value in obs.facts.items():
            previous = self.get(key)
            if previous != value:
                change.revised[key] = (previous, value)
            self.believe(key, value, obs.time, OBSERVED)
            change.confirmed.add(key)

        for key, value in self._falsified_by(obs):
            self.rule_out(key, value)
            change.eliminated.setdefault(key, set()).add(value)

        for message in obs.messages:
            previous = self.get(message.fact)
            if previous != message.value:
                change.revised[message.fact] = (previous, message.value)
            self.believe(message.fact, message.value, obs.time, TOLD)
            change.told.append(message)

        self.last_update = obs.time
        return change

    def _falsified_by(self, obs: Observation) -> Iterator[tuple[FactKey, FactValue]]:
        """Beliefs the agent just looked straight at and disproved.

        A place counts as *looked at* if it was in view (a floor cell), or was a
        container observed while open, or was an agent in view. Anything the
        agent could not have checked is left alone — that is how a false belief
        survives.
        """
        visible_agents = {key.agent for key in obs.facts if isinstance(key, AgentPosFact)}
        visible_agents.add(obs.agent)

        for key, entry in list(self.facts.items()):
            if key in obs.facts:
                continue  # directly confirmed or corrected this tick
            match key, entry.value:
                case ItemLocFact(), AtCell(pos=pos) if pos in obs.visible_cells:
                    yield key, entry.value
                case ItemLocFact(), InContainer(container=cid) if cid in obs.open_containers:
                    yield key, entry.value
                case ItemLocFact(), Held(agent=holder) if holder in visible_agents:
                    yield key, entry.value
                case AgentPosFact(), Position() as pos if pos in obs.visible_cells:
                    yield key, entry.value
                case _:
                    continue

    # -- bridging to the planner ----------------------------------------

    def imagine(self) -> WorldState:
        """Materialise the believed world as a :class:`WorldState` the planner can
        search over.

        Every container appears, because where the boxes are is common knowledge;
        one whose open-state has never been observed shows up closed. Items are a
        different matter: an item whose location is unknown is simply **absent**,
        and the planner reads that absence as "go and search for it". That is the
        one place where ignorance and false belief take different paths.
        """
        items: dict[str, ItemLocation] = {}
        agents: dict[str, AgentState] = {}
        containers = {
            cid: Container(cid, pos, self.container_is_open(cid))
            for cid, pos in self.container_positions.items()
        }

        for key, entry in self.facts.items():
            match key:
                case ItemLocFact(item=item):
                    items[item] = entry.value
                case AgentPosFact(agent=agent):
                    agents[agent] = AgentState(agent, entry.value, self._holding(agent))

        state = WorldState(grid=self.grid, items=items, containers=containers, agents=agents)
        state.time = max(self.last_update, 0)
        return state

    def _holding(self, agent: str) -> str | None:
        for key, entry in self.facts.items():
            if isinstance(key, ItemLocFact) and isinstance(entry.value, Held) and entry.value.agent == agent:
                return key.item
        return None

    # container geometry is injected once by whoever builds the belief
    container_positions: Mapping[str, Position] = {}

    # -- inspection ------------------------------------------------------

    def divergence(self, truth: Mapping[FactKey, FactValue]) -> dict[FactKey, tuple[FactValue, FactValue]]:
        """Keys where this belief is *confidently wrong*: held, and contradicted.

        Unknown facts are not divergences — ignorance is not false belief.
        """
        return {
            key: (entry.value, truth[key])
            for key, entry in self.facts.items()
            if key in truth and truth[key] != entry.value
        }

    def has_false_belief(self, truth: Mapping[FactKey, FactValue]) -> bool:
        return bool(self.divergence(truth))

    def agrees_with(self, other: "WorldBelief", keys: Iterable[FactKey]) -> bool:
        return all(self.get(k) == other.get(k) for k in keys)

    def describe(self) -> str:
        lines = [f"belief of {self.owner} (t={self.last_update}):"]
        for key in sorted(self.facts, key=lambda k: k.describe()):
            lines.append(f"  {key.describe()}: {self.facts[key].describe()}")
        for key, values in sorted(self.ruled_out.items(), key=lambda kv: kv[0].describe()):
            if values:
                shown = ", ".join(sorted(describe_value(v) for v in values))
                lines.append(f"  {key.describe()}: ruled out {shown}")
        return "\n".join(lines)


@dataclass
class BeliefUpdate:
    """What one observation did to a belief."""

    time: int
    confirmed: set[FactKey] = field(default_factory=set)
    revised: dict[FactKey, tuple[FactValue | None, FactValue]] = field(default_factory=dict)
    eliminated: dict[FactKey, set[FactValue]] = field(default_factory=dict)
    told: list[Message] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.revised or self.eliminated or self.told)


def belief_from_state(
    owner: str,
    state: WorldState,
    keys: Iterable[FactKey] | None = None,
    time: int = 0,
    source: str = PRIOR,
) -> WorldBelief:
    """Seed a belief from ground truth — used to give an agent a starting brief
    (scenarios often begin with everyone having watched the ball go into box1)."""
    from ..world import world_facts

    belief = WorldBelief(owner, state.grid, {cid: box.pos for cid, box in state.containers.items()})
    truth = world_facts(state)
    for key in keys if keys is not None else truth:
        if key in truth:
            belief.believe(key, truth[key], time, source)
    belief.last_update = time
    return belief


def empty_belief(owner: str, state: WorldState) -> WorldBelief:
    """A belief that knows the layout but no dynamic fact."""
    return WorldBelief(owner, state.grid, {cid: box.pos for cid, box in state.containers.items()})
