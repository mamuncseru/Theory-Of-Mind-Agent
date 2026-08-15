"""Phase 1: the static map, the entity model, and the fact table."""

import pytest

from tommind.world import (
    AgentPosFact,
    AgentState,
    AtCell,
    Container,
    ContainerOpenFact,
    Direction,
    GridMap,
    Held,
    InContainer,
    ItemLocFact,
    Position,
    WorldState,
    describe_value,
    world_facts,
)

TWO_ROOMS = """
##########
#AAAA#BBB#
#AAAA+BBB#
#AAAA#BBB#
##########
"""


@pytest.fixture
def grid() -> GridMap:
    return GridMap.from_ascii(TWO_ROOMS)


# -- geometry ------------------------------------------------------------


def test_position_step_and_distance():
    assert Position(2, 2).step(Direction.NORTH) == Position(2, 1)
    assert Position(2, 2).step(Direction.EAST) == Position(3, 2)
    assert Position(0, 0).manhattan(Position(3, 4)) == 7


def test_ascii_layout_dimensions(grid):
    assert (grid.width, grid.height) == (10, 5)
    assert set(grid.rooms) == {"A", "B"}


def test_walls_are_not_passable(grid):
    assert not grid.is_passable(Position(0, 0))
    assert not grid.is_passable(Position(5, 1))  # wall segment between rooms
    assert grid.is_passable(Position(1, 1))


def test_out_of_bounds_is_not_passable(grid):
    assert not grid.is_passable(Position(-1, 1))
    assert not grid.is_passable(Position(99, 1))


def test_doorway_belongs_to_both_rooms(grid):
    door = Position(5, 2)
    assert grid.rooms_at(door) == ("A", "B")
    assert door in grid.room_cells("A")
    assert door in grid.room_cells("B")


def test_visibility_is_room_scoped(grid):
    inside_a = Position(1, 1)
    visible = grid.visible_from(inside_a)
    assert Position(4, 3) in visible  # far corner of the same room
    assert Position(6, 1) not in visible  # room B is hidden


def test_doorway_sees_into_both_rooms(grid):
    visible = grid.visible_from(Position(5, 2))
    assert Position(1, 1) in visible
    assert Position(7, 3) in visible


def test_neighbours_respect_walls(grid):
    corner = Position(1, 1)
    dirs = {d for d, _ in grid.neighbours(corner)}
    assert dirs == {Direction.SOUTH, Direction.EAST}


def test_doorway_connects_the_two_rooms(grid):
    reachable = {p for _, p in grid.neighbours(Position(5, 2))}
    assert Position(4, 2) in reachable
    assert Position(6, 2) in reachable


def test_distance_counts_steps_not_crow_flies(grid):
    # (1,1) -> (6,1) is 5 apart in a straight line, but the wall forces a detour
    # down to the doorway at (5,2) and back up.
    assert Position(1, 1).manhattan(Position(6, 1)) == 5
    assert grid.distance(Position(1, 1), Position(6, 1)) == 7


def test_distance_to_self_is_zero(grid):
    assert grid.distance(Position(1, 1), Position(1, 1)) == 0


def test_distance_to_a_wall_is_none(grid):
    assert grid.distance(Position(1, 1), Position(0, 0)) is None


def test_step_towards_follows_a_shortest_path(grid):
    here, there = Position(1, 1), Position(7, 3)
    steps = 0
    while here != there:
        direction = grid.step_towards(here, there)
        assert direction is not None
        here = here.step(direction)
        steps += 1
        assert steps < 50, "walked in a circle"
    assert steps == grid.distance(Position(1, 1), there)


def test_step_towards_at_the_destination_is_none(grid):
    assert grid.step_towards(Position(1, 1), Position(1, 1)) is None


def test_step_towards_unreachable_is_none(grid):
    assert grid.step_towards(Position(1, 1), Position(0, 0)) is None


def test_distance_map_is_memoised(grid):
    first = grid.distance_map(Position(1, 1))
    assert grid.distance_map(Position(1, 1)) is first


def test_layout_rejects_orphan_doorway():
    with pytest.raises(ValueError, match="connects no rooms"):
        GridMap.from_ascii("###\n#+#\n###")


def test_layout_rejects_empty():
    with pytest.raises(ValueError, match="empty layout"):
        GridMap.from_ascii("\n\n")


def test_ragged_lines_are_padded_with_wall(grid):
    ragged = GridMap.from_ascii("####\n#AA\n####")
    assert not ragged.is_passable(Position(3, 1))


# -- state ---------------------------------------------------------------


@pytest.fixture
def state(grid) -> WorldState:
    return WorldState(
        grid=grid,
        items={"ball": InContainer("box1"), "key": AtCell(Position(7, 1)), "map": Held("alice")},
        containers={
            "box1": Container("box1", Position(1, 3)),
            "box2": Container("box2", Position(3, 3), is_open=True),
        },
        agents={"alice": AgentState("alice", Position(1, 1)), "bob": AgentState("bob", Position(7, 3))},
    )


def test_item_position_resolves_through_container(state):
    assert state.item_position("ball") == Position(1, 3)


def test_item_position_resolves_through_carrier(state):
    assert state.item_position("map") == Position(1, 1)


def test_item_position_of_floor_item(state):
    assert state.item_position("key") == Position(7, 1)


def test_item_position_of_unknown_item(state):
    assert state.item_position("ghost") is None


def test_queries_by_cell(state):
    assert state.items_at(Position(7, 1)) == ["key"]
    assert state.containers_at(Position(1, 3)) == ["box1"]
    assert state.contents_of("box1") == ["ball"]
    assert state.contents_of("box2") == []


def test_copy_is_independent(state):
    clone = state.copy()
    clone.items["ball"] = AtCell(Position(2, 2))
    clone.agents["alice"] = state.agents["alice"].moved(Position(2, 2))
    assert state.items["ball"] == InContainer("box1")
    assert state.agents["alice"].pos == Position(1, 1)


def test_copy_shares_the_map(state):
    assert state.copy().grid is state.grid


def test_entity_updates_are_functional(state):
    agent = state.agents["alice"]
    assert agent.moved(Position(2, 2)).holding is None
    assert agent.carrying("key").holding == "key"
    assert agent.pos == Position(1, 1), "original must be untouched"
    assert state.containers["box1"].opened(True).is_open


# -- facts ---------------------------------------------------------------


def test_world_facts_cover_every_dynamic_element(state):
    facts = world_facts(state)
    assert facts[ItemLocFact("ball")] == InContainer("box1")
    assert facts[ContainerOpenFact("box2")] is True
    assert facts[AgentPosFact("bob")] == Position(7, 3)
    assert len(facts) == 3 + 2 + 2


def test_fact_keys_are_hashable_and_structural():
    assert ItemLocFact("ball") == ItemLocFact("ball")
    assert len({ItemLocFact("ball"), ItemLocFact("ball")}) == 1
    assert ItemLocFact("ball") != ContainerOpenFact("ball")


def test_describe_value_renders_each_kind():
    assert describe_value(AtCell(Position(1, 2))) == "on the floor at (1,2)"
    assert describe_value(InContainer("box1")) == "in box1"
    assert describe_value(Held("bob")) == "held by bob"
    assert describe_value(True) == "open"
    assert describe_value(Position(3, 4)) == "(3,4)"
