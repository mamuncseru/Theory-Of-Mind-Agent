"""Phase 6: inverse planning — reading goal and worldview back out of behaviour."""

import math

import pytest

from tommind.agents import (
    BeliefDrivenActor,
    Goal,
    Planner,
    empty_belief,
)
from tommind.tom import INFORMED, TRACKED, Hypothesis, InversePlanner, TheoryOfMind
from tommind.world import (
    AgentPosFact,
    AgentState,
    AtCell,
    Close,
    Container,
    Direction,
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
GOALS = [Goal("ball"), Goal("key")]


class Stage:
    """Bob (ego) watching Alice, with a key in box3 so goals are ambiguous."""

    def __init__(self, env):
        env.state.items["key"] = InContainer("box3")
        env.state.agents["bob"] = AgentState("bob", Position(2, 2))
        self.env = env
        boxes = {c: b.pos for c, b in env.state.containers.items()}

        self.alice_belief = empty_belief("alice", env.state)
        self.alice_belief.update(env.observe("alice"))
        self.bob = empty_belief("bob", env.state)
        self.bob.update(env.observe("bob"))

        self.tom = TheoryOfMind("bob", "alice", env.state.grid, boxes)
        self.inverse = InversePlanner(self.tom, GOALS)
        self.predictions: list[dict] = []

    def tick(self, alice_action=None, bob_action=None):
        self.inverse.sync(self.bob, self.env.observe("bob"), ego_action=bob_action)
        prediction = self.inverse.predict()
        self.predictions.append(prediction)

        actions = {k: v for k, v in (("alice", alice_action), ("bob", bob_action)) if v is not None}
        self.env.step(actions)
        self.alice_belief.update(self.env.observe("alice"))
        obs = self.env.observe("bob")
        self.bob.update(obs)
        self.inverse.record(alice_action, seen=AgentPosFact("alice") in obs.facts)
        return prediction

    def stage_false_belief(self):
        """Alice sees the ball in box1 and leaves; Bob moves it and shuts the lids.

        Closing box1 is what preserves the false belief: leave it gaping and she
        sees it is empty the moment she can see into the room, and there is
        nothing left to infer.
        """
        for action in (Move(N), Open("box1"), Move(S), Move(E), Move(E), Move(E), Move(E), Move(E)):
            self.tick(alice_action=action)
        for action in (
            Move(W), Move(N), Take("ball"), Close("box1"),
            Move(S), Move(S), Move(E), Move(E),
            Open("box2"), Put("box2"), Close("box2"),
        ):
            self.tick(bob_action=action)
        return self

    def walk_alice_back(self, goal=Goal("ball"), steps=7):
        """Alice returns as a real actor, choosing her own moves from her belief."""
        actor = BeliefDrivenActor("alice", self.alice_belief, goal)
        for t in range(steps):
            self.tick(alice_action=actor.act(t))
        return actor


@pytest.fixture
def stage(env) -> Stage:
    return Stage(env)


# -- the prior -----------------------------------------------------------


def test_prior_is_uniform_over_goals_and_stances(stage):
    posterior = stage.inverse.posterior()
    assert len(posterior) == 4
    assert all(p == pytest.approx(0.25) for p in posterior.values())


def test_posterior_always_normalises(stage):
    stage.stage_false_belief()
    assert sum(stage.inverse.posterior().values()) == pytest.approx(1.0)


def test_marginals_sum_to_one(stage):
    stage.stage_false_belief()
    assert sum(stage.inverse.goal_posterior().values()) == pytest.approx(1.0)
    assert sum(stage.inverse.stance_posterior().values()) == pytest.approx(1.0)


def test_no_goals_means_no_opinion(stage):
    barren = InversePlanner(stage.tom, [])
    assert barren.posterior() == {}
    assert barren.predict() == {Wait(): 1.0}
    assert barren.most_likely_goal() is None
    assert barren.map_hypothesis() is None


# -- evidence discipline -------------------------------------------------


def test_unwitnessed_actions_are_not_evidence(stage):
    before = dict(stage.inverse.log_posterior)
    stage.inverse.sync(stage.bob, stage.env.observe("bob"))
    stage.inverse.predict()
    stage.inverse.record(Move(N), seen=False)
    assert stage.inverse.log_posterior == before
    assert stage.inverse.evidence_count == 0


def test_a_missing_action_is_not_evidence(stage):
    stage.inverse.sync(stage.bob, stage.env.observe("bob"))
    stage.inverse.predict()
    stage.inverse.record(None, seen=True)
    assert stage.inverse.evidence_count == 0


def test_evidence_accumulates_only_while_she_is_visible(stage):
    stage.stage_false_belief()
    assert 0 < stage.inverse.evidence_count < 19, "she spent most of it out of the room"


def test_witnessed_actions_reach_the_mind_model(stage):
    stage.inverse.sync(stage.bob, stage.env.observe("bob"))
    stage.inverse.predict()
    stage.inverse.record(Move(N), seen=True)
    assert stage.tom.witnessed[-1][1] == Move(N)


# -- goal inference ------------------------------------------------------


def test_goal_posterior_resolves_towards_what_she_pursues(stage):
    stage.stage_false_belief()
    stage.walk_alice_back(goal=Goal("ball"))
    assert stage.inverse.most_likely_goal() == Goal("ball")
    assert stage.inverse.goal_posterior()[Goal("ball")] > 0.8


def test_a_different_goal_is_inferred_differently(stage):
    """Same machinery, same trace prefix — but she goes for the key instead."""
    stage.stage_false_belief()
    stage.walk_alice_back(goal=Goal("key"), steps=6)
    assert stage.inverse.goal_posterior()[Goal("key")] > stage.inverse.goal_posterior()[Goal("ball")]


# -- stance inference: the empirical false-belief test -------------------


def test_stance_is_undecided_before_she_acts(stage):
    """Deduction alone says she must be stale, but she has done nothing to show
    it, so the posterior stays at the prior. That is the correct answer."""
    stage.stage_false_belief()
    assert stage.inverse.stance_posterior()[TRACKED] == pytest.approx(0.5, abs=0.1)


def test_walking_to_the_wrong_box_reveals_the_false_belief(stage):
    """The headline of Phase 6. Alice heads for box1, which only makes sense if
    she still thinks the ball is there — so the stale-belief stance wins."""
    stage.stage_false_belief()
    stage.walk_alice_back()
    stance = stage.inverse.stance_posterior()
    assert stance[TRACKED] > 0.9
    assert stance[INFORMED] < 0.1
    assert stage.inverse.map_hypothesis() == Hypothesis(Goal("ball"), TRACKED)


def test_an_informed_partner_is_recognised_as_informed(stage):
    """Control: tell her where the ball really is, and the inference flips.

    Same trace, same code — only her knowledge differs, so a stance posterior
    that still said 'stale' would be measuring nothing.
    """
    stage.stage_false_belief()
    stage.alice_belief.believe(ItemLocFact("ball"), InContainer("box2"), time=stage.env.state.time)
    stage.walk_alice_back()
    assert stage.inverse.stance_posterior()[INFORMED] > 0.9


def test_the_predicted_belief_is_the_winning_hypothesis(stage):
    """Six steps brings her onto box1 but not yet into it, so she is still
    labouring under the false belief and the model should say so."""
    stage.stage_false_belief()
    stage.walk_alice_back(steps=6)
    predicted = stage.inverse.predicted_belief()
    assert predicted.item_location("ball") == InContainer("box1")
    assert predicted.item_location("ball") == stage.alice_belief.item_location("ball")


def test_the_model_follows_her_disillusionment(stage):
    """She opens box1 in full view of Bob and finds nothing. Bob watched, so his
    model of her has to give up on box1 too."""
    stage.stage_false_belief()
    stage.walk_alice_back(steps=7)  # ...the seventh action is Open(box1)
    assert stage.env.state.containers["box1"].is_open
    stage.inverse.sync(stage.bob, stage.env.observe("bob"))

    assert stage.alice_belief.item_location("ball") is None
    assert stage.tom.believes(ItemLocFact("ball")) is None
    assert stage.tom.model.is_ruled_out(ItemLocFact("ball"), InContainer("box1"))


# -- prediction ----------------------------------------------------------


def test_prediction_is_a_normalised_distribution(stage):
    stage.stage_false_belief()
    prediction = stage.tick(alice_action=Wait())
    assert sum(prediction.values()) == pytest.approx(1.0)
    assert all(p >= 0 for p in prediction.values())


def test_prediction_mixes_over_the_posterior(stage):
    """With the posterior collapsed onto one hypothesis, the mixture must equal
    that hypothesis' own distribution."""
    stage.stage_false_belief()
    stage.walk_alice_back()
    stage.inverse.sync(stage.bob, stage.env.observe("bob"))

    winner = stage.inverse.map_hypothesis()
    solo = Planner().action_distribution(
        stage.inverse._beliefs[winner.stance], "alice", winner.goal
    )
    mixture = stage.inverse.predict()
    top = max(mixture, key=mixture.get)
    assert top == max(solo, key=solo.get)


def test_the_two_stances_disagree_once_she_is_back_in_the_room(stage):
    """If they never diverged, the comparison in Phase 7 would be vacuous.

    They agree at first — box1 and box2 are through the same door, so the walk
    out of room B looks identical either way. The split comes once she is inside
    and has to pick a box, which is also the moment the evidence starts to bite.
    """
    stage.stage_false_belief()
    planner = Planner()
    disagreements = 0

    actor = BeliefDrivenActor("alice", stage.alice_belief, Goal("ball"))
    for t in range(7):
        stage.inverse.sync(stage.bob, stage.env.observe("bob"))
        stage.inverse.predict()
        tracked = planner.action_distribution(stage.inverse._beliefs[TRACKED], "alice", Goal("ball"))
        informed = planner.action_distribution(stage.inverse._beliefs[INFORMED], "alice", Goal("ball"))
        if max(tracked, key=tracked.get) != max(informed, key=informed.get):
            disagreements += 1
        stage.tick(alice_action=actor.act(t))

    assert disagreements > 0, "the two worldviews must recommend different moves somewhere"


def test_an_impossible_action_is_floored_not_fatal(stage):
    """One baffling action should batter a hypothesis, not delete it."""
    stage.inverse.sync(stage.bob, stage.env.observe("bob"))
    stage.inverse.predict()
    stage.inverse.record(Take("nonexistent"), seen=True)
    posterior = stage.inverse.posterior()
    assert all(math.isfinite(p) for p in posterior.values())
    assert sum(posterior.values()) == pytest.approx(1.0)


# -- the controlled comparison -------------------------------------------


def test_stance_restriction_is_the_only_difference_for_the_baseline(stage):
    """Phase 7 leans on this: a no-ToM predictor is this same object with the
    tracked stance removed, sharing planner, goals, and evidence rules."""
    baseline = InversePlanner(stage.tom, GOALS, stances=(INFORMED,))
    assert len(baseline.hypotheses) == 2
    assert all(h.stance == INFORMED for h in baseline.hypotheses)
    assert baseline.planner.rationality == stage.inverse.planner.rationality


def test_describe_ranks_the_explanations(stage):
    stage.stage_false_belief()
    stage.walk_alice_back()
    text = stage.inverse.describe()
    assert "posterior over explanations of alice" in text
    assert "fetch ball [tracked]" in text
