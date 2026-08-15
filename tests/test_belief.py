"""Phase 3: the belief store, and the Sally-Anne structure falling out of it."""

import pytest

from tommind.agents.belief import (
    OBSERVED,
    PRIOR,
    TOLD,
    WorldBelief,
    belief_from_state,
    empty_belief,
)
from tommind.world import (
    AgentPosFact,
    AtCell,
    ContainerOpenFact,
    Direction,
    Drop,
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
    world_facts,
)

from .conftest import BOX1, BOX2, DOOR

N, S, E, W = Direction.NORTH, Direction.SOUTH, Direction.EAST, Direction.WEST


@pytest.fixture
def alice(env) -> WorldBelief:
    belief = empty_belief("alice", env.state)
    belief.update(env.observe("alice"))
    return belief


# -- the basics ----------------------------------------------------------


def test_unknown_is_not_the_same_as_wrong(alice):
    assert not alice.knows(ItemLocFact("ball")), "the box is shut"
    assert alice.item_location("ball") is None
    assert not alice.has_false_belief({ItemLocFact("ball"): InContainer("box1")})


def test_observation_is_adopted(env, alice, walk):
    walk(env, "alice", Move(N), Open("box1"))
    alice.update(env.observe("alice"))
    assert alice.item_location("ball") == InContainer("box1")
    assert alice.entry(ItemLocFact("ball")).source == OBSERVED


def test_belief_records_when_it_was_acquired(env, alice, walk):
    walk(env, "alice", Move(N), Open("box1"))
    env.state.time = 4
    alice.update(env.observe("alice"))
    assert alice.entry(ItemLocFact("ball")).time == 4


def test_unobserved_container_defaults_to_closed(alice):
    assert not alice.container_is_open("box3"), "never seen, so assumed shut"


def test_agent_always_knows_where_it_stands(alice):
    assert alice.agent_position("alice") == Position(1, 2)
    assert alice.agent_position("bob") is None


# -- negative evidence ---------------------------------------------------


def test_looking_in_an_empty_box_rules_that_box_out(env, alice, walk):
    """Alice believes the ball is in box1. Bob has secretly moved it. She looks."""
    env.state.items["ball"] = InContainer("box2")
    alice.believe(ItemLocFact("ball"), InContainer("box1"), time=0)

    walk(env, "alice", Move(N), Open("box1"))
    alice.update(env.observe("alice"))

    assert alice.item_location("ball") is None, "no longer believed to be in box1"
    assert alice.is_ruled_out(ItemLocFact("ball"), InContainer("box1"))


def test_a_closed_box_rules_out_nothing(env, alice, walk):
    """Standing next to a shut box tells you nothing about its contents."""
    alice.believe(ItemLocFact("ball"), InContainer("box2"), time=0)
    walk(env, "alice", Move(N))
    alice.update(env.observe("alice"))
    assert alice.item_location("ball") == InContainer("box2"), "box2 is shut; belief survives"


def test_scanning_a_room_rules_out_floor_cells(env, alice):
    alice.believe(ItemLocFact("ball"), AtCell(Position(2, 2)), time=0)
    alice.update(env.observe("alice"))
    assert alice.is_ruled_out(ItemLocFact("ball"), AtCell(Position(2, 2)))


def test_seeing_someone_empty_handed_rules_out_that_they_hold_it(env, alice, walk):
    alice.believe(ItemLocFact("ball"), Held("bob"), time=0)
    walk(env, "bob", Move(N), Move(W), Move(W))  # bob arrives in the doorway
    alice.update(env.observe("alice"))
    assert alice.is_ruled_out(ItemLocFact("ball"), Held("bob"))


def test_absent_agent_position_is_ruled_out(env, alice, walk):
    alice.believe(AgentPosFact("bob"), Position(2, 2), time=0)
    alice.update(env.observe("alice"))
    assert alice.agent_position("bob") is None


def test_out_of_sight_beliefs_are_left_alone(env, alice, walk):
    alice.believe(ItemLocFact("ball"), AtCell(Position(7, 1)), time=0)
    alice.update(env.observe("alice"))
    assert alice.item_location("ball") == AtCell(Position(7, 1)), "room B was never in view"


def test_seeing_the_value_again_un_rules_it_out(env, alice, walk):
    alice.rule_out(ItemLocFact("ball"), InContainer("box1"))
    walk(env, "alice", Move(N), Open("box1"))
    alice.update(env.observe("alice"))
    assert alice.item_location("ball") == InContainer("box1")
    assert not alice.is_ruled_out(ItemLocFact("ball"), InContainer("box1"))


# -- testimony -----------------------------------------------------------


def test_being_told_updates_the_belief(env, alice, walk):
    alice.believe(ItemLocFact("ball"), InContainer("box1"), time=0)
    walk(env, "bob", Move(N), Move(W), Move(W))
    env.step({"bob": Tell("alice", ItemLocFact("ball"), InContainer("box2"))})
    alice.update(env.observe("alice"))
    assert alice.item_location("ball") == InContainer("box2")
    assert alice.entry(ItemLocFact("ball")).source == TOLD


# -- the update record ---------------------------------------------------


def test_update_reports_revisions(env, alice, walk):
    alice.believe(ItemLocFact("ball"), InContainer("box2"), time=0)
    walk(env, "alice", Move(N), Open("box1"))
    change = alice.update(env.observe("alice"))
    assert change.changed
    assert change.revised[ItemLocFact("ball")] == (InContainer("box2"), InContainer("box1"))


def test_update_reports_eliminations(env, alice, walk):
    env.state.items["ball"] = InContainer("box2")
    alice.believe(ItemLocFact("ball"), InContainer("box1"), time=0)
    walk(env, "alice", Move(N), Open("box1"))
    change = alice.update(env.observe("alice"))
    assert change.eliminated[ItemLocFact("ball")] == {InContainer("box1")}


def test_uneventful_update_changes_nothing(env, alice):
    assert not alice.update(env.observe("alice")).changed


# -- divergence from truth (what the scorer uses) -----------------------


def test_divergence_counts_wrong_beliefs_only(env, alice):
    alice.believe(ItemLocFact("ball"), InContainer("box2"), time=0)
    truth = world_facts(env.state)
    diff = alice.divergence(truth)
    assert diff == {ItemLocFact("ball"): (InContainer("box2"), InContainer("box1"))}
    assert alice.has_false_belief(truth)


def test_ignorance_is_not_false_belief(env, alice):
    assert not alice.has_false_belief(world_facts(env.state))


# -- imagining the believed world ---------------------------------------


def test_imagined_world_contains_only_believed_items(env, alice, walk):
    imagined = alice.imagine()
    assert "ball" not in imagined.items, "location unknown, so the planner must search"
    walk(env, "alice", Move(N), Open("box1"))
    alice.update(env.observe("alice"))
    assert alice.imagine().items["ball"] == InContainer("box1")


def test_imagined_world_knows_where_every_box_is(alice):
    imagined = alice.imagine()
    assert set(imagined.containers) == {"box1", "box2", "box3"}
    assert imagined.containers["box3"].pos == Position(7, 1)
    assert not imagined.containers["box3"].is_open, "unseen, so assumed shut"


def test_imagined_world_reflects_believed_open_state(env, alice, walk):
    walk(env, "alice", Move(N), Open("box1"))
    alice.update(env.observe("alice"))
    assert alice.imagine().containers["box1"].is_open


def test_imagined_world_carries_the_holder(env, alice, walk):
    walk(env, "alice", Move(N), Open("box1"), Take("ball"))
    alice.update(env.observe("alice"))
    imagined = alice.imagine()
    assert imagined.agents["alice"].holding == "ball"
    assert imagined.item_position("ball") == BOX1


def test_imagined_world_omits_unseen_agents(alice):
    assert "bob" not in alice.imagine().agents


# -- seeding -------------------------------------------------------------


def test_belief_from_state_copies_ground_truth(env):
    belief = belief_from_state("alice", env.state)
    assert belief.item_location("ball") == InContainer("box1")
    assert belief.entry(ItemLocFact("ball")).source == PRIOR


def test_belief_from_state_can_be_restricted_to_some_facts(env):
    belief = belief_from_state("alice", env.state, keys=[ItemLocFact("ball")])
    assert len(belief) == 1
    assert not belief.knows(AgentPosFact("bob"))


def test_copy_is_independent(env, alice):
    clone = alice.copy()
    clone.believe(ItemLocFact("ball"), AtCell(BOX2), time=1)
    clone.rule_out(ContainerOpenFact("box1"), True)
    assert alice.item_location("ball") is None
    assert not alice.is_ruled_out(ContainerOpenFact("box1"), True)
    assert clone.container_positions == alice.container_positions


def test_describe_is_readable(env, alice, walk):
    walk(env, "alice", Move(N), Open("box1"))
    alice.update(env.observe("alice"))
    alice.rule_out(ItemLocFact("ball"), InContainer("box3"))
    text = alice.describe()
    assert "belief of alice" in text
    assert "location of ball" in text
    assert "ruled out in box3" in text


# -- the whole point -----------------------------------------------------


def test_sally_anne(env):
    """The canonical false-belief trace, with nothing scripted about the belief.

    Alice watches the ball go into box1 and leaves. Bob moves it to box2 while
    she is out. Her belief is wrong *because no observation ever reached her*.
    """
    alice = empty_belief("alice", env.state)
    bob = empty_belief("bob", env.state)

    def tick(actions):
        results = env.step(actions)
        for who, result in results.items():
            assert result.ok, f"{who} failed to {actions[who].describe()}: {result.reason}"
        alice.update(env.observe("alice"))
        bob.update(env.observe("bob"))

    # Alice opens box1 and sees the ball.
    tick({"alice": Move(N), "bob": Wait()})
    tick({"alice": Open("box1"), "bob": Wait()})
    assert alice.item_location("ball") == InContainer("box1")

    # Alice walks out to room B. Bob walks in to room A.
    for action in (Move(S), Move(E), Move(E), Move(E), Move(E)):
        tick({"alice": action, "bob": Wait()})
    assert env.state.agents["alice"].pos == DOOR

    tick({"alice": Move(E), "bob": Move(N)})
    tick({"alice": Wait(), "bob": Move(W)})
    tick({"alice": Wait(), "bob": Move(W)})
    assert env.state.agents["alice"].pos not in env.state.grid.room_cells("A")

    # Out of Alice's sight, Bob crosses room A and moves the ball to box2.
    for action in (
        Move(W), Move(W), Move(W), Move(W), Move(N),  # doorway -> box1
        Take("ball"),
        Move(S), Move(S), Move(E), Move(E),           # box1 -> box2
        Open("box2"),
        Put("box2"),
    ):
        tick({"alice": Wait(), "bob": action})

    truth = world_facts(env.state)
    assert truth[ItemLocFact("ball")] == InContainer("box2")

    # Bob, who watched himself do it, is right. Alice is wrong.
    assert not bob.has_false_belief(truth)
    assert alice.item_location("ball") == InContainer("box1")
    assert alice.divergence(truth)[ItemLocFact("ball")] == (InContainer("box1"), InContainer("box2"))
