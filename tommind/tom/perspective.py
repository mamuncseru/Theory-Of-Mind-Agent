"""Perspective taking: working out what somebody else got to see.

This is the forward half of the theory of mind. Given where the other agent was
standing, which cells could they have observed — and of those, which do *I* know
the contents of well enough to attribute a belief about?

Both halves of that question matter, and the second is the one that is easy to
get wrong. An omniscient modeller would simply copy ground truth into the other
agent's head for every cell they could see. But the ego is not omniscient. It can
only credit the other with knowing something it knows itself. So the region an
observation gets attributed over is the **common ground**:

    what the other could see  ∩  what I could see

Inside that region the ego saw the same things the other did, so it can say with
confidence both what the other learned and — through negative evidence — what the
other ruled out. Outside it the ego says nothing, and the modelled belief stays
frozen.

Freezing is not a failure mode; it is the entire mechanism. When the other walks
out of the room the common ground goes empty, so whatever the ego does next
updates nobody's model but its own. That is how the ego comes to attribute a
false belief without ever being told to.
"""

from __future__ import annotations

from typing import Mapping

from ..world import (
    Action,
    AgentPosFact,
    AtCell,
    ContainerOpenFact,
    FactKey,
    FactValue,
    GridMap,
    Held,
    InContainer,
    ItemLocFact,
    Message,
    Observation,
    Position,
    Tell,
)


def common_ground(grid: GridMap, ego_obs: Observation, other_pos: Position) -> frozenset[Position]:
    """Cells that both the ego and an agent at ``other_pos`` could see."""
    return frozenset(grid.visible_from(other_pos) & ego_obs.visible_cells)


def attributed_observation(
    other_id: str,
    other_pos: Position | None,
    ego_obs: Observation,
    grid: GridMap,
    container_positions: Mapping[str, Position],
    ego_action: Action | None = None,
) -> Observation:
    """The observation the ego is willing to credit ``other_id`` with receiving.

    ``other_pos`` of ``None`` means the ego has lost track of the other agent. It
    then attributes nothing — the modelled belief goes stale, exactly as the real
    one does.
    """
    messages = _messages_from(ego_action, other_id)

    if other_pos is None:
        return Observation(
            agent=other_id,
            time=ego_obs.time,
            pos=Position(-1, -1),
            visible_cells=frozenset(),
            open_containers=frozenset(),
            facts={},
            messages=messages,
        )

    shared = common_ground(grid, ego_obs, other_pos)
    open_here = frozenset(
        cid
        for cid in ego_obs.open_containers
        if container_positions.get(cid) in shared
    )

    # Who is standing inside the shared region — needed to decide whether the
    # other agent could see what a given person is carrying.
    visible_holders = frozenset(
        key.agent
        for key, value in ego_obs.facts.items()
        if isinstance(key, AgentPosFact) and value in shared
    )

    facts: dict[FactKey, FactValue] = {}
    for key, value in ego_obs.facts.items():
        if _observable_in(key, value, shared, open_here, visible_holders, container_positions):
            facts[key] = value

    # Whatever else is uncertain, an agent always knows where it is standing.
    facts[AgentPosFact(other_id)] = other_pos

    return Observation(
        agent=other_id,
        time=ego_obs.time,
        pos=other_pos,
        visible_cells=shared,
        open_containers=open_here,
        facts=facts,
        messages=messages,
    )


def _observable_in(
    key: FactKey,
    value: FactValue,
    shared: frozenset[Position],
    open_here: frozenset[str],
    visible_holders: frozenset[str],
    container_positions: Mapping[str, Position],
) -> bool:
    """Would a fact the ego observed also have reached someone in ``shared``?

    Mirrors the simulator's own observation rules, one clause per fact type.
    """
    match key, value:
        case AgentPosFact(), Position() as pos:
            return pos in shared
        case ContainerOpenFact(container=cid), _:
            return container_positions.get(cid) in shared
        case ItemLocFact(), AtCell(pos=pos):
            return pos in shared
        case ItemLocFact(), InContainer(container=cid):
            return cid in open_here
        case ItemLocFact(), Held(agent=holder):
            # You can only see what someone is carrying if you can see them.
            return holder in visible_holders
    return False


def _messages_from(ego_action: Action | None, other_id: str) -> tuple[Message, ...]:
    """If the ego just told the other something, the ego knows they now know it."""
    if isinstance(ego_action, Tell) and ego_action.listener == other_id:
        return (Message(speaker="ego", fact=ego_action.fact, value=ego_action.value),)
    return ()
