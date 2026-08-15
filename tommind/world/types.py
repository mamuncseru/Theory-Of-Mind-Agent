"""Core datatypes for the partially observable gridworld.

The split that matters here is **static map** vs. **dynamic state**:

* :class:`GridMap` is the immutable layout — walls, rooms, which cells are
  visible from where. It is built once per scenario and shared by reference.
* :class:`WorldState` is everything that changes — where items are, which
  containers are open, where the agents stand.

Inverse planning (Phase 6) needs to roll many hypothetical futures forward, so
:meth:`WorldState.copy` must be cheap. It is: the state is three small dicts of
frozen values, and the map is never copied.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Iterator, Mapping


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------


@dataclass(frozen=True, order=True)
class Position:
    """A cell in the grid. Frozen so it can key dicts and live in sets."""

    x: int
    y: int

    def step(self, direction: "Direction") -> "Position":
        dx, dy = direction.delta
        return Position(self.x + dx, self.y + dy)

    def manhattan(self, other: "Position") -> int:
        return abs(self.x - other.x) + abs(self.y - other.y)

    def __repr__(self) -> str:  # keeps traces and reports readable
        return f"({self.x},{self.y})"


class Direction(Enum):
    NORTH = "north"
    SOUTH = "south"
    EAST = "east"
    WEST = "west"

    @property
    def delta(self) -> tuple[int, int]:
        return _DELTAS[self]


_DELTAS = {
    Direction.NORTH: (0, -1),
    Direction.SOUTH: (0, 1),
    Direction.EAST: (1, 0),
    Direction.WEST: (-1, 0),
}


@dataclass(frozen=True)
class Room:
    """A named set of cells. Everything inside a room is mutually visible."""

    id: str
    cells: frozenset[Position]

    def __len__(self) -> int:
        return len(self.cells)


class GridMap:
    """Static layout: walls, rooms, and precomputed visibility.

    A cell may belong to more than one room — that is how doorways work. Standing
    in a doorway you are in both rooms at once and can see into both, which keeps
    "who could have seen what" physically sensible without needing raycasting.
    """

    def __init__(self, width: int, height: int, rooms: Iterable[Room], walls: Iterable[Position]):
        self.width = width
        self.height = height
        self.rooms: dict[str, Room] = {r.id: r for r in rooms}
        self.walls: frozenset[Position] = frozenset(walls)

        rooms_of: dict[Position, list[str]] = {}
        for room in self.rooms.values():
            for cell in room.cells:
                if cell in self.walls:
                    raise ValueError(f"room {room.id!r} claims wall cell {cell}")
                rooms_of.setdefault(cell, []).append(room.id)
        self.rooms_of: dict[Position, tuple[str, ...]] = {
            cell: tuple(sorted(ids)) for cell, ids in rooms_of.items()
        }

        # Visibility is a pure function of the layout, so precompute it once.
        self._distances: dict[Position, dict[Position, int]] = {}
        self._visible: dict[Position, frozenset[Position]] = {}
        for cell, room_ids in self.rooms_of.items():
            seen: set[Position] = set()
            for room_id in room_ids:
                seen |= self.rooms[room_id].cells
            self._visible[cell] = frozenset(seen)

    # -- queries ---------------------------------------------------------

    def in_bounds(self, pos: Position) -> bool:
        return 0 <= pos.x < self.width and 0 <= pos.y < self.height

    def is_passable(self, pos: Position) -> bool:
        """Walkable cells are in-bounds, not walls, and belong to some room."""
        return self.in_bounds(pos) and pos not in self.walls and pos in self.rooms_of

    def rooms_at(self, pos: Position) -> tuple[str, ...]:
        return self.rooms_of.get(pos, ())

    def visible_from(self, pos: Position) -> frozenset[Position]:
        """Every cell an agent standing at ``pos`` can see."""
        return self._visible.get(pos, frozenset())

    def neighbours(self, pos: Position) -> Iterator[tuple[Direction, Position]]:
        for direction in Direction:
            nxt = pos.step(direction)
            if self.is_passable(nxt):
                yield direction, nxt

    def cells(self) -> Iterator[Position]:
        yield from self.rooms_of

    def room_cells(self, room_id: str) -> frozenset[Position]:
        return self.rooms[room_id].cells

    # -- pathfinding -----------------------------------------------------
    #
    # The map is static and tiny, so a breadth-first flood from each source is
    # both exact and cheap. Results are memoised on the instance: planners call
    # this thousands of times while evaluating hypothetical futures.

    def distance_map(self, source: Position) -> dict[Position, int]:
        """Step counts from ``source`` to every reachable cell."""
        cached = self._distances.get(source)
        if cached is not None:
            return cached

        dist = {source: 0}
        frontier = deque([source])
        while frontier:
            cell = frontier.popleft()
            for _, nxt in self.neighbours(cell):
                if nxt not in dist:
                    dist[nxt] = dist[cell] + 1
                    frontier.append(nxt)
        self._distances[source] = dist
        return dist

    def distance(self, source: Position, target: Position) -> int | None:
        """Steps between two cells, or ``None`` if there is no route."""
        return self.distance_map(target).get(source)

    def step_towards(self, source: Position, target: Position) -> Direction | None:
        """The first move of a shortest path, or ``None`` if already there or
        unreachable. Ties break on a fixed direction order, so plans are
        reproducible."""
        if source == target:
            return None
        dist = self.distance_map(target)
        if source not in dist:
            return None
        best = dist[source]
        for direction in Direction:
            nxt = source.step(direction)
            if dist.get(nxt, best) < best:
                return direction
        return None

    # -- construction ----------------------------------------------------

    @classmethod
    def from_ascii(cls, layout: str) -> "GridMap":
        """Build a map from an ASCII sketch.

        ``#`` (or a space) is a wall; any other character labels the room that
        cell belongs to. ``+`` marks a doorway, which joins every room
        orthogonally adjacent to it.

        ```
        ##########
        #AAAA#BBB#
        #AAAA+BBB#
        #AAAA#BBB#
        ##########
        ```
        """
        lines = [line for line in layout.strip("\n").splitlines() if line.strip()]
        if not lines:
            raise ValueError("empty layout")
        height = len(lines)
        width = max(len(line) for line in lines)

        walls: set[Position] = set()
        labelled: dict[Position, str] = {}
        doors: set[Position] = set()

        for y, line in enumerate(lines):
            for x in range(width):
                pos = Position(x, y)
                char = line[x] if x < len(line) else "#"
                if char in "# ":
                    walls.add(pos)
                elif char == "+":
                    doors.add(pos)
                else:
                    labelled[pos] = char

        # A doorway joins the rooms of its orthogonal neighbours.
        members: dict[str, set[Position]] = {}
        for pos, label in labelled.items():
            members.setdefault(label, set()).add(pos)
        for door in doors:
            adjacent = {labelled[n] for _, n in _ortho(door) if n in labelled}
            if not adjacent:
                raise ValueError(f"doorway at {door} connects no rooms")
            for label in adjacent:
                members[label].add(door)

        rooms = [Room(id=label, cells=frozenset(cells)) for label, cells in sorted(members.items())]
        return cls(width=width, height=height, rooms=rooms, walls=walls)


def _ortho(pos: Position) -> Iterator[tuple[Direction, Position]]:
    for direction in Direction:
        yield direction, pos.step(direction)


# --------------------------------------------------------------------------
# entities
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class AtCell:
    """An item lying on the floor."""

    pos: Position

    def describe(self) -> str:
        return f"on the floor at {self.pos}"


@dataclass(frozen=True)
class InContainer:
    """An item inside a container (invisible unless the container is open)."""

    container: str

    def describe(self) -> str:
        return f"in {self.container}"


@dataclass(frozen=True)
class Held:
    """An item carried by an agent."""

    agent: str

    def describe(self) -> str:
        return f"held by {self.agent}"


ItemLocation = AtCell | InContainer | Held


@dataclass(frozen=True)
class Container:
    """An opaque box. Contents are observable only while ``is_open``."""

    id: str
    pos: Position
    is_open: bool = False

    def opened(self, is_open: bool) -> "Container":
        return Container(id=self.id, pos=self.pos, is_open=is_open)


@dataclass(frozen=True)
class AgentState:
    id: str
    pos: Position
    holding: str | None = None

    def moved(self, pos: Position) -> "AgentState":
        return AgentState(id=self.id, pos=pos, holding=self.holding)

    def carrying(self, item: str | None) -> "AgentState":
        return AgentState(id=self.id, pos=self.pos, holding=item)


@dataclass
class WorldState:
    """The mutable part of the world. Copying is cheap by construction."""

    grid: GridMap
    items: dict[str, ItemLocation] = field(default_factory=dict)
    containers: dict[str, Container] = field(default_factory=dict)
    agents: dict[str, AgentState] = field(default_factory=dict)
    time: int = 0

    def copy(self) -> "WorldState":
        """Shallow-copy the dicts; every value they hold is frozen."""
        return WorldState(
            grid=self.grid,
            items=dict(self.items),
            containers=dict(self.containers),
            agents=dict(self.agents),
            time=self.time,
        )

    # -- queries ---------------------------------------------------------

    def item_position(self, item: str) -> Position | None:
        """Where an item physically sits, resolving containers and carriers."""
        loc = self.items.get(item)
        if isinstance(loc, AtCell):
            return loc.pos
        if isinstance(loc, InContainer):
            container = self.containers.get(loc.container)
            return container.pos if container else None
        if isinstance(loc, Held):
            agent = self.agents.get(loc.agent)
            return agent.pos if agent else None
        return None

    def items_at(self, pos: Position) -> list[str]:
        return sorted(i for i in self.items if isinstance(self.items[i], AtCell) and self.items[i].pos == pos)

    def containers_at(self, pos: Position) -> list[str]:
        return sorted(c for c, box in self.containers.items() if box.pos == pos)

    def contents_of(self, container: str) -> list[str]:
        return sorted(
            i for i, loc in self.items.items() if isinstance(loc, InContainer) and loc.container == container
        )

    def occupant_ids(self) -> list[str]:
        return sorted(self.agents)


# --------------------------------------------------------------------------
# facts — the atoms of knowledge
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ItemLocFact:
    """'Where is item X?' — the fact type false beliefs are made of."""

    item: str

    def describe(self) -> str:
        return f"location of {self.item}"


@dataclass(frozen=True)
class ContainerOpenFact:
    container: str

    def describe(self) -> str:
        return f"open-state of {self.container}"


@dataclass(frozen=True)
class AgentPosFact:
    agent: str

    def describe(self) -> str:
        return f"position of {self.agent}"


FactKey = ItemLocFact | ContainerOpenFact | AgentPosFact
FactValue = ItemLocation | bool | Position


def world_facts(state: WorldState) -> dict[FactKey, FactValue]:
    """The complete, god's-eye fact table. Used as ground truth by the scorer —
    never handed to an agent."""
    facts: dict[FactKey, FactValue] = {}
    for item, loc in state.items.items():
        facts[ItemLocFact(item)] = loc
    for cid, container in state.containers.items():
        facts[ContainerOpenFact(cid)] = container.is_open
    for aid, agent in state.agents.items():
        facts[AgentPosFact(aid)] = agent.pos
    return facts


def describe_value(value: FactValue) -> str:
    if isinstance(value, (AtCell, InContainer, Held)):
        return value.describe()
    if isinstance(value, Position):
        return str(value)
    return "open" if value else "closed"


def facts_agree(a: Mapping[FactKey, FactValue], b: Mapping[FactKey, FactValue], keys: Iterable[FactKey]) -> bool:
    return all(a.get(k) == b.get(k) for k in keys)
