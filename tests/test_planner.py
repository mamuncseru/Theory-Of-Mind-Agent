"""Phase 4: planning inside a believed world, and acting on it."""

import math

import pytest

from tommind.agents import (
    ACT_COST,
    UNREACHABLE,
    BeliefDrivenActor,
    Goal,
    Planner,
    WorldBelief,
    empty_belief,
    most_likely,
)
from tommind.world import (
    AtCell,
    Close,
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
    Wait,
)

from .conftest import BOX1, BOX2, BOX3

N, S, E, W = Direction.NORTH, Direction.SOUTH, Direction.EAST, Direction.WEST
DROPOFF = Position(4, 1)


@pytest.fixture
def planner() -> Planner:
    return Planner()


@pytest.fixture
def belief(env) -> WorldBelief:
    """Alice, oriented in room A but with the boxes still shut."""
    b = empty_belief("alice", env.state)
    b.update(env.observe("alice"))
    return b


def drive(env, actor, limit=30):
    """Run one agent to completion, returning the actions it took."""
    trace = []
    for t in range(limit):
        action = actor.act(t)
        env.apply(actor.agent_id, action)
        actor.observe(env.observe(actor.agent_id))
        trace.append(action)
        if actor.believes_done():
            break
    return trace


# -- the cost model ------------------------------------------------------


def test_holding_the_item_with_no_dropoff_is_done(belief, planner):
    belief.believe(ItemLocFact("ball"), Held("alice"), time=0)
    assert planner.cost_to_go(belief.imagine(), "alice", Goal("ball")) == 0.0


def test_holding_the_item_still_costs_the_delivery(belief, planner):
    belief.believe(ItemLocFact("ball"), Held("alice"), time=0)
    cost = planner.cost_to_go(belief.imagine(), "alice", Goal("ball", DROPOFF))
    assert cost == belief.grid.distance(Position(1, 2), DROPOFF) + ACT_COST


def test_a_closed_box_costs_an_extra_open(belief, planner):
    belief.believe(ItemLocFact("ball"), InContainer("box1"), time=0)
    shut = planner.cost_to_go(belief.imagine(), "alice", Goal("ball"))
    belief.believe(ContainerOpenFact("box1"), True, time=0)
    opened = planner.cost_to_go(belief.imagine(), "alice", Goal("ball"))
    assert shut - opened == ACT_COST


def test_an_item_someone_else_holds_is_unreachable(belief, planner):
    belief.believe(ItemLocFact("ball"), Held("bob"), time=0)
    assert planner.cost_to_go(belief.imagine(), "alice", Goal("ball")) == UNREACHABLE


def test_unknown_location_costs_a_search(belief, planner):
    """No belief about the ball at all, so the cost is the expected sweep."""
    cost = planner.cost_to_go(belief.imagine(), "alice", Goal("ball"))
    assert 0 < cost < UNREACHABLE


def test_ruling_boxes_out_shortens_the_search(belief, planner):
    goal = Goal("ball")
    before = planner.cost_to_go(belief.imagine(), "alice", goal)
    after = planner.cost_to_go(belief.imagine(), "alice", goal, {InContainer("box3")})
    assert after < before, "one fewer place to look"


def test_ruling_every_box_out_makes_the_goal_hopeless(belief, planner):
    cost = planner.cost_to_go(
        belief.imagine(),
        "alice",
        Goal("ball"),
        {InContainer("box1"), InContainer("box2"), InContainer("box3")},
    )
    assert cost == UNREACHABLE


def test_a_finished_goal_costs_nothing(belief, planner):
    belief.believe(ItemLocFact("ball"), AtCell(DROPOFF), time=0)
    assert planner.cost_to_go(belief.imagine(), "alice", Goal("ball", DROPOFF)) == 0.0


def test_delivery_counts_whoever_made_it(belief, planner):
    """Cooperation depends on this: a partner's delivery finishes the job too."""
    belief.believe(ItemLocFact("ball"), AtCell(DROPOFF), time=0)
    assert planner.believes_satisfied(belief.imagine(), Goal("ball", DROPOFF), "alice")
    assert planner.believes_satisfied(belief.imagine(), Goal("ball", DROPOFF), "bob")


def test_a_bare_fetch_is_only_done_by_the_holder(belief, planner):
    belief.believe(ItemLocFact("ball"), Held("bob"), time=0)
    state = belief.imagine()
    assert not planner.believes_satisfied(state, Goal("ball"), "alice")
    assert planner.believes_satisfied(state, Goal("ball"), "bob")


# -- greedy behaviour ----------------------------------------------------


def test_walks_towards_the_box_it_believes_in(belief, planner):
    """Two shortest routes tie from here, so assert on progress, not compass."""
    belief.believe(ItemLocFact("ball"), InContainer("box2"), time=0)
    here = Position(1, 2)
    action = planner.next_action(belief, "alice", Goal("ball"))
    assert isinstance(action, Move)
    grid = belief.grid
    assert grid.distance(here.step(action.direction), BOX2) < grid.distance(here, BOX2)


def test_opens_the_box_once_it_arrives(env, belief, planner, walk):
    belief.believe(ItemLocFact("ball"), InContainer("box1"), time=0)
    walk(env, "alice", Move(N))
    belief.update(env.observe("alice"))
    assert planner.next_action(belief, "alice", Goal("ball")) == Open("box1")


def test_takes_the_item_from_an_open_box(env, belief, planner, walk):
    walk(env, "alice", Move(N), Open("box1"))
    belief.update(env.observe("alice"))
    assert planner.next_action(belief, "alice", Goal("ball")) == Take("ball")


def test_drops_the_item_at_the_dropoff(env, belief, planner, walk):
    walk(env, "alice", Move(N), Open("box1"), Take("ball"))
    belief.update(env.observe("alice"))
    goal = Goal("ball", dropoff=BOX1)
    assert planner.next_action(belief, "alice", goal) == Drop()


def test_carries_towards_a_distant_dropoff(env, belief, planner, walk):
    walk(env, "alice", Move(N), Open("box1"), Take("ball"))
    belief.update(env.observe("alice"))
    goal = Goal("ball", dropoff=Position(4, 1))
    assert planner.next_action(belief, "alice", goal) == Move(E)


def test_searches_the_nearest_box_when_lost(belief, planner):
    """No idea where the ball is, so head for the closest place to look."""
    action = planner.next_action(belief, "alice", Goal("ball"))
    assert action == Move(N), "box1 at (1,1) is one step away"


def test_looking_is_worth_more_than_waiting(env, belief, planner, walk):
    """The bug this cost model exists to avoid: an agent that will not open a box
    because opening it might disappoint."""
    walk(env, "alice", Move(N))
    belief.update(env.observe("alice"))
    values = planner.action_values(belief, "alice", Goal("ball"))
    assert values[Open("box1")] > values[Wait()]
    assert most_likely(planner.action_distribution(belief, "alice", Goal("ball"))) == Open("box1")


def test_value_of_looking_equals_the_budgeted_search_cost(env, belief, planner, walk):
    """Opening the nearest box should cost exactly what the search heuristic
    already assumed it would — otherwise the plan is inconsistent with itself."""
    walk(env, "alice", Move(N))
    belief.update(env.observe("alice"))
    budget = planner.cost_to_go(belief.imagine(), "alice", Goal("ball"))
    value = planner.action_values(belief, "alice", Goal("ball"))[Open("box1")]
    assert -value == pytest.approx(budget)


def test_never_proposes_an_action_it_believes_would_fail(belief, planner):
    actions = set(planner.action_values(belief, "alice", Goal("ball")))
    assert Move(W) not in actions, "there is a wall to the west"
    assert Take("ball") not in actions, "the ball is not believed to be here"


def test_ties_break_deterministically(belief, planner):
    first = planner.next_action(belief, "alice", Goal("ball"))
    assert all(planner.next_action(belief, "alice", Goal("ball")) == first for _ in range(5))


# -- the distribution ----------------------------------------------------


def test_distribution_is_normalised(belief, planner):
    dist = planner.action_distribution(belief, "alice", Goal("ball"))
    assert sum(dist.values()) == pytest.approx(1.0)
    assert all(p > 0 for p in dist.values())


def test_greedy_action_is_the_mode(belief, planner):
    goal = Goal("ball")
    assert most_likely(planner.action_distribution(belief, "alice", goal)) == planner.next_action(
        belief, "alice", goal
    )


def test_zero_rationality_is_uniform(belief):
    dist = Planner(rationality=0.0).action_distribution(belief, "alice", Goal("ball"))
    assert len(set(round(p, 9) for p in dist.values())) == 1


def test_higher_rationality_sharpens_the_distribution(belief):
    goal = Goal("ball")
    soft = Planner(rationality=0.5).action_distribution(belief, "alice", goal)
    sharp = Planner(rationality=5.0).action_distribution(belief, "alice", goal)
    assert max(sharp.values()) > max(soft.values())


def test_distribution_of_an_agent_that_is_not_there(belief, planner):
    assert planner.action_distribution(belief, "nobody", Goal("ball")) == {Wait(): 1.0}


# -- acting --------------------------------------------------------------


def test_true_belief_takes_the_direct_route(env, belief):
    env.state.items["ball"] = InContainer("box2")
    belief.believe(ItemLocFact("ball"), InContainer("box2"), time=0)
    actor = BeliefDrivenActor("alice", belief, Goal("ball"))
    trace = drive(env, actor)
    assert env.state.items["ball"] == Held("alice")
    assert Open("box1") not in trace
    assert len(trace) == 5


def test_false_belief_produces_a_detour_and_a_recovery(env, belief):
    """Nothing here is scripted. Alice is simply wrong, so she goes to the wrong
    box, finds it empty, and only then looks where the ball actually is."""
    env.state.items["ball"] = InContainer("box2")
    belief.believe(ItemLocFact("ball"), InContainer("box1"), time=0)
    actor = BeliefDrivenActor("alice", belief, Goal("ball"))
    trace = drive(env, actor)

    assert env.state.items["ball"] == Held("alice"), "she recovers"
    assert trace.index(Open("box1")) < trace.index(Open("box2")), "wrong box first"
    assert len(trace) > 5, "the false belief cost her steps"


def test_the_actor_stops_when_it_believes_it_is_done(env, belief):
    belief.believe(ItemLocFact("ball"), InContainer("box1"), time=0)
    actor = BeliefDrivenActor("alice", belief, Goal("ball"))
    drive(env, actor)
    assert actor.believes_done()


def test_actor_records_its_history(env, belief):
    actor = BeliefDrivenActor("alice", belief, Goal("ball"))
    drive(env, actor, limit=3)
    assert [r.time for r in actor.history] == [0, 1, 2]
    assert all(r.agent == "alice" for r in actor.history)


def test_sampling_actor_is_reproducible_under_a_seed(env, belief):
    import random

    def run(seed):
        b = belief.copy()
        actor = BeliefDrivenActor("alice", b, Goal("ball"), rng=random.Random(seed), sample=True)
        return [a.describe() for a in drive(env.copy(), actor, limit=8)]

    assert run(7) == run(7)


def test_sampling_actor_sometimes_departs_from_greedy(env, belief):
    import random

    actor = BeliefDrivenActor(
        "alice", belief, Goal("ball"), planner=Planner(rationality=0.4),
        rng=random.Random(3), sample=True,
    )
    greedy = Planner(rationality=0.4).next_action(belief, "alice", Goal("ball"))
    chosen = {actor.act(t) for t in range(25)}
    assert chosen != {greedy}, "a noisily rational agent should not be perfectly greedy"


def test_full_delivery_episode(env, belief):
    """Fetch from a shut box in room A and carry it to a cell in room B."""
    target = Position(7, 2)
    belief.believe(ItemLocFact("ball"), InContainer("box1"), time=0)
    actor = BeliefDrivenActor("alice", belief, Goal("ball", dropoff=target))
    drive(env, actor)
    assert env.state.items["ball"] == AtCell(target)
    assert actor.believes_done()


def test_actor_describes_itself(env, belief):
    actor = BeliefDrivenActor("alice", belief, Goal("ball", DROPOFF))
    text = actor.describe()
    assert "alice wants to fetch ball to (4,1)" in text
    assert "belief of alice" in text
