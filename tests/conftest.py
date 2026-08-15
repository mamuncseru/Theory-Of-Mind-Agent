"""Shared fixtures.

``two_room_world`` is the Sally–Anne skeleton used all over the suite: two rooms
joined by a doorway, two opaque boxes in room A, one in room B, a ball in box1,
Alice in A and Bob in B.

```
   0123456789
0  ##########
1  #AAAA#BBB#
2  #AAAA+BBB#
3  #AAAA#BBB#
4  ##########
```
"""

import pytest

from tommind.world import (
    AgentState,
    Container,
    Environment,
    GridMap,
    InContainer,
    Position,
    WorldState,
)

TWO_ROOM_LAYOUT = """
##########
#AAAA#BBB#
#AAAA+BBB#
#AAAA#BBB#
##########
"""

DOOR = Position(5, 2)
BOX1 = Position(1, 1)
BOX2 = Position(3, 3)
BOX3 = Position(7, 1)


@pytest.fixture
def grid() -> GridMap:
    return GridMap.from_ascii(TWO_ROOM_LAYOUT)


@pytest.fixture
def two_room_world(grid) -> WorldState:
    return WorldState(
        grid=grid,
        items={"ball": InContainer("box1")},
        containers={
            "box1": Container("box1", BOX1),
            "box2": Container("box2", BOX2),
            "box3": Container("box3", BOX3),
        },
        agents={
            "alice": AgentState("alice", Position(1, 2)),
            "bob": AgentState("bob", Position(7, 3)),
        },
    )


@pytest.fixture
def env(two_room_world) -> Environment:
    return Environment(two_room_world, turn_order=("alice", "bob"))


@pytest.fixture
def walk():
    """Drive an agent along a path of actions, asserting every step succeeds."""

    def _walk(environment: Environment, agent: str, *actions):
        for action in actions:
            result = environment.apply(agent, action)
            assert result.ok, f"{agent} failed to {action.describe()}: {result.reason}"

    return _walk
