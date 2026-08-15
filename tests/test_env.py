"""Phase 2: observations and transition semantics."""

import pytest

from tommind.world import (
    AgentPosFact,
    AgentState,
    AtCell,
    Close,
    ContainerOpenFact,
    Direction,
    Drop,
    Environment,
    Held,
    InContainer,
    ItemLocFact,
    Move,
    Open,
    Position,
    Put,
    Take,
    Tell,
    Wait,
)

from .conftest import BOX1, BOX2, DOOR

N, S, E, W = Direction.NORTH, Direction.SOUTH, Direction.EAST, Direction.WEST


# -- observation ---------------------------------------------------------


def test_agents_in_different_rooms_cannot_see_each_other(env):
    assert not env.observe("alice").sees_agent("bob")
    assert not env.observe("bob").sees_agent("alice")


def test_agent_sees_its_own_room(env):
    obs = env.observe("alice")
    assert obs.facts[ContainerOpenFact("box1")] is False
    assert obs.facts[ContainerOpenFact("box2")] is False
    assert ContainerOpenFact("box3") not in obs.facts, "box3 is in the other room"


def test_closed_container_hides_its_contents(env):
    assert ItemLocFact("ball") not in env.observe("alice").facts
    assert env.observe("alice").open_containers == frozenset()


def test_open_container_reveals_contents(env, walk):
    walk(env, "alice", Move(N), Open("box1"))
    obs = env.observe("alice")
    assert obs.facts[ItemLocFact("ball")] == InContainer("box1")
    assert obs.open_containers == frozenset({"box1"})


def test_open_container_in_another_room_is_not_observed(env, walk):
    walk(env, "bob", Move(N), Move(N), Open("box3"))
    assert "box3" not in env.observe("alice").open_containers


def test_doorway_sees_into_both_rooms(env, walk):
    walk(env, "alice", Move(E), Move(E), Move(E), Move(E))
    obs = env.observe("alice")
    assert obs.pos == DOOR
    assert obs.sees_agent("bob")
    assert ContainerOpenFact("box1") in obs.facts
    assert ContainerOpenFact("box3") in obs.facts


def test_held_items_are_visible_to_onlookers(env, walk):
    walk(env, "alice", Move(N), Open("box1"), Take("ball"))
    walk(env, "bob", Move(N), Move(W), Move(W))  # bob steps into the doorway
    assert env.observe("bob").facts[ItemLocFact("ball")] == Held("alice")


def test_floor_items_are_visible_in_room(env, walk):
    walk(env, "alice", Move(N), Open("box1"), Take("ball"), Drop())
    assert env.observe("alice").facts[ItemLocFact("ball")] == AtCell(BOX1)


def test_observation_reports_where_the_agent_looked(env, walk):
    walk(env, "alice", Move(N), Open("box1"))
    obs = env.observe("alice")
    assert BOX2 in obs.visible_cells, "same room, so it was looked at"
    assert Position(7, 1) not in obs.visible_cells
    assert obs.open_containers == frozenset({"box1"})


def test_observation_carries_position_and_load(env, walk):
    walk(env, "alice", Move(N), Open("box1"), Take("ball"))
    obs = env.observe("alice")
    assert (obs.pos, obs.holding) == (BOX1, "ball")


# -- movement ------------------------------------------------------------


def test_move_into_wall_fails_and_changes_nothing(env):
    before = env.state.agents["alice"].pos
    result = env.apply("alice", Move(W))
    assert not result.ok and "cannot move" in result.reason
    assert env.state.agents["alice"].pos == before


def test_move_through_doorway_between_rooms(env, walk):
    walk(env, "alice", Move(E), Move(E), Move(E), Move(E), Move(E))
    assert env.state.agents["alice"].pos == Position(6, 2)


# -- containers ----------------------------------------------------------


def test_open_requires_being_on_the_container_cell(env):
    result = env.apply("alice", Open("box1"))
    assert not result.ok and "not here" in result.reason


def test_open_then_close(env, walk):
    walk(env, "alice", Move(N), Open("box1"))
    assert env.state.containers["box1"].is_open
    walk(env, "alice", Close("box1"))
    assert not env.state.containers["box1"].is_open


def test_reopening_an_open_container_fails(env, walk):
    walk(env, "alice", Move(N), Open("box1"))
    assert not env.apply("alice", Open("box1")).ok


def test_unknown_container(env):
    assert not env.apply("alice", Open("box9")).ok


# -- carrying ------------------------------------------------------------


def test_take_from_closed_container_fails(env, walk):
    walk(env, "alice", Move(N))
    result = env.apply("alice", Take("ball"))
    assert not result.ok and "closed" in result.reason


def test_take_from_a_distance_fails(env):
    assert not env.apply("alice", Take("ball")).ok


def test_take_then_put_into_another_container(env, walk):
    walk(env, "alice", Move(N), Open("box1"), Take("ball"))
    assert env.state.items["ball"] == Held("alice")
    walk(env, "alice", Move(S), Move(S), Move(E), Move(E), Open("box2"), Put("box2"))
    assert env.state.items["ball"] == InContainer("box2")
    assert env.state.agents["alice"].holding is None


def test_put_into_closed_container_fails(env, walk):
    walk(env, "alice", Move(N), Open("box1"), Take("ball"), Move(S), Move(S), Move(E), Move(E))
    result = env.apply("alice", Put("box2"))
    assert not result.ok and "closed" in result.reason


def test_cannot_carry_two_items(env, walk):
    env.state.items["key"] = AtCell(BOX1)
    walk(env, "alice", Move(N), Open("box1"), Take("ball"))
    assert not env.apply("alice", Take("key")).ok


def test_cannot_take_an_item_someone_else_holds(env, walk):
    walk(env, "alice", Move(N), Open("box1"), Take("ball"))
    walk(env, "bob", Move(N), Move(W), Move(W))
    result = env.apply("bob", Take("ball"))
    assert not result.ok and "held by alice" in result.reason


def test_drop_with_empty_hands_fails(env):
    assert not env.apply("alice", Drop()).ok


# -- communication -------------------------------------------------------


def test_tell_reaches_a_listener_in_the_same_room(env, walk):
    walk(env, "bob", Move(N), Move(W), Move(W))  # doorway: shares a room with alice
    env.step({"alice": Wait(), "bob": Tell("alice", ItemLocFact("ball"), InContainer("box2"))})
    messages = env.observe("alice").messages
    assert len(messages) == 1
    assert (messages[0].speaker, messages[0].value) == ("bob", InContainer("box2"))


def test_tell_across_rooms_fails(env):
    result = env.apply("bob", Tell("alice", ItemLocFact("ball"), InContainer("box2")))
    assert not result.ok and "out of earshot" in result.reason


def test_messages_do_not_persist_past_a_step(env, walk):
    walk(env, "bob", Move(N), Move(W), Move(W))
    env.step({"bob": Tell("alice", ItemLocFact("ball"), InContainer("box2"))})
    assert len(env.observe("alice").messages) == 1
    env.step({"bob": Wait()})
    assert env.observe("alice").messages == ()


# -- stepping ------------------------------------------------------------


def test_step_advances_time_and_returns_per_agent_results(env):
    results = env.step({"alice": Move(N), "bob": Move(W)})
    assert env.state.time == 1
    assert results["alice"].ok and results["bob"].ok


def test_step_tolerates_a_missing_action(env):
    results = env.step({"alice": Wait()})
    assert set(results) == {"alice"}


def test_turn_order_resolves_contention(two_room_world, walk):
    """Both agents reach for the ball on the same step; the earlier one wins."""
    two_room_world.agents["bob"] = AgentState("bob", BOX1)
    two_room_world.agents["alice"] = AgentState("alice", BOX1)
    two_room_world.containers["box1"] = two_room_world.containers["box1"].opened(True)
    env = Environment(two_room_world, turn_order=("bob", "alice"))
    results = env.step({"alice": Take("ball"), "bob": Take("ball")})
    assert env.state.items["ball"] == Held("bob")
    assert results["bob"].ok and not results["alice"].ok


def test_unknown_agent_in_turn_order_is_rejected(two_room_world):
    with pytest.raises(ValueError, match="unknown agents"):
        Environment(two_room_world, turn_order=("alice", "carol"))


def test_action_on_unknown_agent_fails(env):
    assert not env.apply("carol", Wait()).ok


def test_copy_detaches_state_but_shares_map(env, walk):
    clone = env.copy()
    walk(clone, "alice", Move(N))
    assert env.state.agents["alice"].pos == Position(1, 2)
    assert clone.state.grid is env.state.grid


def test_legal_moves_exclude_walls(env):
    assert {m.direction for m in env.legal_moves("alice")} == {N, S, E}
