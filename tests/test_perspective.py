"""Phase 5: perspective taking — what the ego credits the other with seeing."""

import pytest

from tommind.agents import WorldBelief, belief_from_state, empty_belief
from tommind.tom import TheoryOfMind, attributed_observation, common_ground
from tommind.world import (
    AgentPosFact,
    AgentState,
    AtCell,
    ContainerOpenFact,
    Direction,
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

from .conftest import BOX1, BOX2, BOX3, DOOR

N, S, E, W = Direction.NORTH, Direction.SOUTH, Direction.EAST, Direction.WEST


@pytest.fixture
def boxes(env) -> dict:
    return {cid: box.pos for cid, box in env.state.containers.items()}


@pytest.fixture
def pair(env):
    """Bob is the ego, in room A with Alice; he models her."""
    env.state.agents["bob"] = AgentState("bob", Position(2, 2))
    bob = empty_belief("bob", env.state)
    bob.update(env.observe("bob"))
    tom = TheoryOfMind("bob", "alice", env.state.grid, {c: b.pos for c, b in env.state.containers.items()})
    return bob, tom


def run(env, bob, tom, alice_action=None, bob_action=None):
    """Step the world and advance both Bob's belief and his model of Alice."""
    actions = {}
    if alice_action is not None:
        actions["alice"] = alice_action
    if bob_action is not None:
        actions["bob"] = bob_action
    env.step(actions)
    obs = env.observe("bob")
    bob.update(obs)
    tom.update(bob, obs, ego_action=bob_action, other_action=alice_action)
    return obs


# -- common ground -------------------------------------------------------


def test_common_ground_in_the_same_room_is_the_room(env):
    obs = env.observe("alice")
    shared = common_ground(env.state.grid, obs, Position(3, 3))
    assert shared == env.state.grid.room_cells("A")


def test_common_ground_across_rooms_is_just_the_doorway(env):
    """Both rooms can see into the doorway, so that one cell stays shared — and
    it should, since anything left there really is in view of both."""
    obs = env.observe("alice")
    shared = common_ground(env.state.grid, obs, Position(7, 3))
    assert shared == frozenset({DOOR})


def test_nothing_in_the_other_room_is_common_ground(env):
    shared = common_ground(env.state.grid, env.observe("alice"), Position(7, 3))
    assert not (shared & env.state.grid.room_cells("B") - {DOOR})
    assert BOX3 not in shared


def test_common_ground_with_someone_in_the_doorway_is_your_room_only(env):
    """They can see into both rooms; the ego can vouch only for its own."""
    obs = env.observe("alice")
    shared = common_ground(env.state.grid, obs, DOOR)
    assert shared == env.state.grid.room_cells("A")
    assert Position(7, 1) not in shared


# -- attribution ---------------------------------------------------------


def test_attributes_what_both_could_see(env, boxes, walk):
    walk(env, "alice", Move(N), Open("box1"))
    obs = env.observe("alice")
    attributed = attributed_observation("bob", Position(3, 3), obs, env.state.grid, boxes)
    assert attributed.facts[ItemLocFact("ball")] == InContainer("box1")
    assert attributed.facts[ContainerOpenFact("box2")] is False


def test_never_attributes_what_the_ego_cannot_see(env, boxes, walk):
    """The ego is not omniscient; it cannot credit knowledge it lacks itself."""
    walk(env, "bob", Move(N), Move(N), Open("box3"))
    obs = env.observe("alice")  # alice is in room A and knows nothing of box3
    attributed = attributed_observation("bob", Position(7, 1), obs, env.state.grid, boxes)
    assert ContainerOpenFact("box3") not in attributed.facts


def test_attributes_nothing_when_the_other_is_out_of_sight(env, boxes, walk):
    walk(env, "alice", Move(N), Open("box1"))
    attributed = attributed_observation("bob", None, env.observe("alice"), env.state.grid, boxes)
    assert attributed.facts == {}
    assert attributed.visible_cells == frozenset()


def test_the_other_is_always_credited_with_knowing_where_it_stands(env, boxes):
    attributed = attributed_observation("bob", Position(3, 3), env.observe("alice"), env.state.grid, boxes)
    assert attributed.facts[AgentPosFact("bob")] == Position(3, 3)


def test_container_contents_are_attributed_only_when_open(env, boxes, walk):
    walk(env, "alice", Move(N))
    shut = attributed_observation("bob", Position(3, 3), env.observe("alice"), env.state.grid, boxes)
    assert ItemLocFact("ball") not in shut.facts
    walk(env, "alice", Open("box1"))
    opened = attributed_observation("bob", Position(3, 3), env.observe("alice"), env.state.grid, boxes)
    assert opened.facts[ItemLocFact("ball")] == InContainer("box1")


def test_carried_items_are_attributed_only_if_the_carrier_is_in_view(env, boxes, walk):
    """Alice holds the ball. Bob is modelled from the doorway — same room, so he
    sees her; from room B he would not."""
    walk(env, "alice", Move(N), Open("box1"), Take("ball"))
    obs = env.observe("alice")
    assert obs.facts[ItemLocFact("ball")] == Held("alice")
    seen = attributed_observation("bob", DOOR, obs, env.state.grid, boxes)
    assert seen.facts[ItemLocFact("ball")] == Held("alice")


def test_a_tell_is_credited_to_the_listener(env, boxes):
    told = attributed_observation(
        "bob", Position(3, 3), env.observe("alice"), env.state.grid, boxes,
        ego_action=Tell("bob", ItemLocFact("ball"), InContainer("box2")),
    )
    assert told.messages[0].value == InContainer("box2")


def test_a_tell_to_someone_else_is_not_credited(env, boxes):
    told = attributed_observation(
        "bob", Position(3, 3), env.observe("alice"), env.state.grid, boxes,
        ego_action=Tell("carol", ItemLocFact("ball"), InContainer("box2")),
    )
    assert told.messages == ()


# -- the model over time -------------------------------------------------


def test_joint_observation_becomes_shared_knowledge(env, pair):
    bob, tom = pair
    run(env, bob, tom, alice_action=Move(N))
    run(env, bob, tom, alice_action=Open("box1"))
    assert tom.believes(ItemLocFact("ball")) == InContainer("box1")
    assert not tom.attributed_false_beliefs(bob)


def test_model_freezes_when_the_other_leaves(env, pair):
    bob, tom = pair
    run(env, bob, tom, alice_action=Move(N))
    run(env, bob, tom, alice_action=Open("box1"))
    for action in (Move(S), Move(E), Move(E), Move(E), Move(E), Move(E)):
        run(env, bob, tom, alice_action=action)
    assert not tom.history[-1].other_seen
    assert tom.history[-1].attributed_facts == 0


def test_witnessed_actions_only_include_what_the_ego_saw(env, pair):
    bob, tom = pair
    run(env, bob, tom, alice_action=Move(N))
    seen_in_room = len(tom.witnessed)
    for action in (Move(S), Move(E), Move(E), Move(E), Move(E), Move(E)):
        run(env, bob, tom, alice_action=action)
    run(env, bob, tom, alice_action=Wait())
    assert seen_in_room == 1
    assert len(tom.witnessed) < 8, "actions taken out of sight are not evidence"


def stage_false_belief(env, bob, tom, alice=None):
    """Alice watches the ball go into box1 and leaves for room B; Bob then moves
    it to box2 behind her back. Nothing about the resulting belief is scripted —
    it is all observation model."""

    def tick(alice_action=None, bob_action=None):
        run(env, bob, tom, alice_action=alice_action, bob_action=bob_action)
        if alice is not None:
            alice.update(env.observe("alice"))

    tick(alice_action=Move(N))
    tick(alice_action=Open("box1"))
    for action in (Move(S), Move(E), Move(E), Move(E), Move(E), Move(E)):
        tick(alice_action=action)  # (1,1) -> ... -> (6,2), out of room A
    for action in (
        Move(W), Move(N), Take("ball"),        # (2,2) -> box1, pick up
        Move(S), Move(S), Move(E), Move(E),    # -> box2
        Open("box2"), Put("box2"),
    ):
        tick(bob_action=action)
    return tick


def test_ego_attributes_a_false_belief_it_created(env, pair):
    """The heart of Phase 5. Bob moves the ball while Alice is away, and works
    out on his own that she is now wrong — nothing tells him so."""
    bob, tom = pair
    stage_false_belief(env, bob, tom)
    wrong = tom.attributed_false_beliefs(bob)
    assert wrong[ItemLocFact("ball")] == (InContainer("box1"), InContainer("box2"))


def test_the_attribution_matches_what_she_actually_believes(env, pair):
    """Same trace, but scored against Alice's real internal state."""
    bob, tom = pair
    alice = empty_belief("alice", env.state)
    stage_false_belief(env, bob, tom, alice)
    assert tom.believes(ItemLocFact("ball")) == alice.item_location("ball")
    assert alice.item_location("ball") == InContainer("box1"), "and she really is wrong"


def test_telling_her_repairs_both_her_belief_and_the_model(env, pair):
    """Bob crosses to the doorway, where he can see Alice, and puts her right."""
    bob, tom = pair
    alice = empty_belief("alice", env.state)
    tick = stage_false_belief(env, bob, tom, alice)
    assert ItemLocFact("ball") in tom.attributed_false_beliefs(bob)

    for action in (Move(E), Move(N), Move(E)):  # box2 -> doorway
        tick(bob_action=action)
    tick(bob_action=Tell("alice", ItemLocFact("ball"), InContainer("box2")))

    assert tom.believes(ItemLocFact("ball")) == InContainer("box2")
    assert ItemLocFact("ball") not in tom.attributed_false_beliefs(bob)
    assert alice.item_location("ball") == InContainer("box2"), "she really was told"


# -- what the ego does with it -------------------------------------------


def test_ignorance_on_the_ego_side_is_not_an_attributed_error(env, pair):
    bob, tom = pair
    tom.model.believe(ItemLocFact("ball"), InContainer("box3"), time=0)
    assert not bob.knows(ItemLocFact("ball"))
    assert not tom.attributed_false_beliefs(bob), "bob has no grounds to call her wrong"


def test_knowledge_gaps_cover_both_wrong_and_unaware(env, pair):
    bob, tom = pair
    bob.believe(ItemLocFact("ball"), InContainer("box2"), time=0)
    gaps = tom.knowledge_gaps(bob, keys=[ItemLocFact("ball")])
    assert gaps == [ItemLocFact("ball")], "she has no idea, and bob knows"

    tom.model.believe(ItemLocFact("ball"), InContainer("box2"), time=0)
    assert tom.knowledge_gaps(bob, keys=[ItemLocFact("ball")]) == []


def test_sees_what_i_see(env, pair):
    bob, tom = pair
    assert tom.sees_what_i_see(env.observe("bob"))
    for action in [Move(E)] * 5:  # (1,2) -> doorway -> room B
        run(env, bob, tom, alice_action=action)
    assert not tom.sees_what_i_see(env.observe("bob"))


def test_steps_since_seen_grows_once_she_is_gone(env, pair):
    bob, tom = pair
    assert tom.steps_since_seen(0) is None

    run(env, bob, tom, alice_action=Wait())
    assert tom.steps_since_seen(env.state.time) == 0, "just seen"

    for action in [Move(E)] * 5:
        run(env, bob, tom, alice_action=action)
    assert tom.steps_since_seen(env.state.time) == 1, "last seen in the doorway"

    run(env, bob, tom, alice_action=Wait())
    assert tom.steps_since_seen(env.state.time) == 2


def test_goal_prior_is_uniform(env, pair):
    from tommind.agents import Goal

    _, tom = pair
    tom.set_goal_prior([Goal("ball"), Goal("key")])
    assert set(tom.goal_posterior.values()) == {0.5}
    assert tom.most_likely_goal() in (Goal("ball"), Goal("key"))


def test_empty_goal_prior(env, pair):
    _, tom = pair
    tom.set_goal_prior([])
    assert tom.most_likely_goal() is None


def test_shared_prior_seeds_common_knowledge(env):
    """Scenarios often open with everyone having watched the same thing."""
    prior = belief_from_state("alice", env.state)
    tom = TheoryOfMind("bob", "alice", env.state.grid, {}, shared_prior=prior)
    assert tom.believes(ItemLocFact("ball")) == InContainer("box1")
    assert tom.model.owner == "alice"
    prior.believe(ItemLocFact("ball"), InContainer("box3"), time=9)
    assert tom.believes(ItemLocFact("ball")) == InContainer("box1"), "seeded by copy"


def test_describe_reads_as_knows_wants_falsely_believes(env, pair):
    from tommind.agents import Goal

    bob, tom = pair
    run(env, bob, tom, alice_action=Move(N))
    tom.set_goal_prior([Goal("ball")])
    tom.model.believe(ItemLocFact("ball"), InContainer("box1"), time=0)
    bob.believe(ItemLocFact("ball"), InContainer("box2"), time=0)

    text = tom.describe(bob)
    assert "bob's model of alice" in text
    assert "knows:" in text and "wants:" in text and "falsely believes:" in text
    assert "thinks in box1, actually in box2" in text


def test_describe_without_ego_belief_omits_the_error_section(env, pair):
    _, tom = pair
    assert "falsely believes" not in tom.describe()
