"""Phase 7: the four arms, and the controlled difference between the top two."""

import math

import pytest

from tommind.agents import BeliefDrivenActor, Goal, Planner, empty_belief
from tommind.tom import (
    INFORMED,
    TRACKED,
    FrequencyPredictor,
    NoToMPredictor,
    Predictor,
    TheoryOfMind,
    ToMPredictor,
    UniformPredictor,
    build_predictors,
)
from tommind.world import (
    AgentPosFact,
    AgentState,
    Close,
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

from .conftest import BOX1, BOX2

N, S, E, W = Direction.NORTH, Direction.SOUTH, Direction.EAST, Direction.WEST
GOALS = [Goal("ball"), Goal("key")]
ARMS = ["tom", "no_tom", "frequency", "uniform"]


class Arena:
    """Bob watches Alice, with all four arms predicting her in parallel.

    Each arm gets its own mind model so no inference can leak between them.
    """

    def __init__(self, env):
        env.state.items["key"] = InContainer("box3")
        env.state.agents["bob"] = AgentState("bob", Position(2, 2))
        self.env = env
        boxes = {c: b.pos for c, b in env.state.containers.items()}
        grid = env.state.grid

        self.alice_belief = empty_belief("alice", env.state)
        self.alice_belief.update(env.observe("alice"))
        self.bob = empty_belief("bob", env.state)
        self.bob.update(env.observe("bob"))

        self.arms = build_predictors(
            "bob", "alice", lambda: TheoryOfMind("bob", "alice", grid, boxes), GOALS
        )
        self.scored: dict[str, list[tuple[dict, object]]] = {name: [] for name in self.arms}

    def tick(self, alice_action=None, bob_action=None):
        obs = self.env.observe("bob")
        predictions = {}
        for name, arm in self.arms.items():
            arm.sync(self.bob, obs, ego_action=bob_action)
            predictions[name] = arm.predict()

        actions = {k: v for k, v in (("alice", alice_action), ("bob", bob_action)) if v is not None}
        self.env.step(actions)
        self.alice_belief.update(self.env.observe("alice"))
        after = self.env.observe("bob")
        self.bob.update(after)

        seen = AgentPosFact("alice") in after.facts
        for name, arm in self.arms.items():
            arm.record(alice_action, seen)
            if seen and alice_action is not None:
                self.scored[name].append((predictions[name], alice_action))
        return predictions

    def stage_false_belief(self):
        for action in (Move(N), Open("box1"), Move(S), Move(E), Move(E), Move(E), Move(E), Move(E)):
            self.tick(alice_action=action)
        for action in (
            Move(W), Move(N), Take("ball"), Close("box1"),
            Move(S), Move(S), Move(E), Move(E),
            Open("box2"), Put("box2"), Close("box2"),
        ):
            self.tick(bob_action=action)
        return self

    def walk_alice_back(self, steps=7):
        self.scored = {name: [] for name in self.arms}  # score only the return leg
        actor = BeliefDrivenActor("alice", self.alice_belief, Goal("ball"))
        for t in range(steps):
            self.tick(alice_action=actor.act(t))
        return actor

    def accuracy(self, name):
        rows = self.scored[name]
        if not rows:
            return 0.0
        hits = sum(1 for dist, actual in rows if dist and max(dist, key=dist.get) == actual)
        return hits / len(rows)

    def log_loss(self, name):
        rows = self.scored[name]
        if not rows:
            return float("inf")
        return -sum(math.log(max(dist.get(actual, 1e-9), 1e-9)) for dist, actual in rows) / len(rows)


@pytest.fixture
def arena(env) -> Arena:
    return Arena(env)


# -- the protocol --------------------------------------------------------


def test_every_arm_satisfies_the_protocol(arena):
    assert set(arena.arms) == set(ARMS)
    assert all(isinstance(arm, Predictor) for arm in arena.arms.values())


def test_every_arm_predicts_a_normalised_distribution(arena):
    arena.stage_false_belief()
    for name, prediction in arena.tick(alice_action=Wait()).items():
        assert sum(prediction.values()) == pytest.approx(1.0), name
        assert all(p >= 0 for p in prediction.values()), name


def test_arms_do_not_share_a_mind_model(arena):
    models = [id(arm.tom) for arm in arena.arms.values()]
    assert len(set(models)) == len(models)


# -- the control is a control -------------------------------------------


def test_the_two_modelling_arms_differ_only_in_stance(arena):
    tom, no_tom = arena.arms["tom"], arena.arms["no_tom"]
    assert {h.stance for h in tom.inverse.hypotheses} == {TRACKED, INFORMED}
    assert {h.stance for h in no_tom.inverse.hypotheses} == {INFORMED}
    assert {h.goal for h in tom.inverse.hypotheses} == {h.goal for h in no_tom.inverse.hypotheses}
    assert tom.inverse.planner.rationality == no_tom.inverse.planner.rationality
    assert tom.inverse.floor == no_tom.inverse.floor


def test_the_baseline_really_does_infer(arena):
    """It is not a straw man. It runs the same inverse planning and commits hard
    to a conclusion — its posterior moves a long way off the uniform prior."""
    arena.stage_false_belief()
    arena.walk_alice_back()
    posterior = arena.arms["no_tom"].goal_posterior()
    assert max(posterior.values()) > 0.9, "it is inferring, not shrugging"


def test_the_baseline_invents_a_wrong_goal_instead_of_a_wrong_belief(arena):
    """The characteristic no-ToM failure, and worth stating precisely.

    Alice walks to box1. Bob knows the ball is in box2, so under the baseline's
    only available stance that walk cannot be a trip for the ball — and rather
    than conclude she is misinformed, the one explanation it cannot represent, it
    concludes she must want something else entirely. It is confidently wrong,
    which is worse than uncertain.
    """
    arena.stage_false_belief()
    arena.walk_alice_back()

    baseline = arena.arms["no_tom"].goal_posterior()
    assert arena.arms["no_tom"].most_likely_goal() == Goal("key"), "the wrong goal"
    assert baseline[Goal("key")] > 0.9, "and it is sure of it"

    assert arena.arms["tom"].most_likely_goal() == Goal("ball"), "the real goal"
    assert arena.arms["tom"].stance_posterior()[TRACKED] > 0.9, "explained by stale news"


def test_the_baseline_believes_she_knows_what_bob_knows(arena):
    arena.stage_false_belief()
    arena.walk_alice_back(steps=3)
    projected = arena.arms["no_tom"].predicted_belief()
    assert projected.item_location("ball") == InContainer("box2"), "the true location"
    assert projected.item_location("ball") != arena.alice_belief.item_location("ball")


def test_the_tom_arm_tracks_her_actual_belief(arena):
    arena.stage_false_belief()
    arena.walk_alice_back(steps=3)
    modelled = arena.arms["tom"].predicted_belief()
    assert modelled.item_location("ball") == arena.alice_belief.item_location("ball")


# -- the headline --------------------------------------------------------


def test_tom_beats_the_baseline_on_a_false_belief_trace(arena):
    """The claim the whole project exists to test, at its sharpest.

    Scored on log-loss rather than top-1 accuracy, and deliberately so. This
    world is full of tied shortest paths — box1 and box2 are both west of her, so
    for most of the walk *every* hypothesis says "go west" and the argmax cannot
    tell them apart. The probability mass can. Top-1 is reported alongside in the
    harness, but it is the blunter instrument here and it is blunt for both arms
    equally.
    """
    arena.stage_false_belief()
    arena.walk_alice_back()

    assert arena.log_loss("tom") < arena.log_loss("no_tom")
    assert arena.accuracy("tom") >= arena.accuracy("no_tom")


def test_the_gap_is_widest_where_it_should_be(arena):
    """On the steps that actually discriminate — once she is in the room and has
    to choose a box — the baseline assigns her real move far less mass."""
    arena.stage_false_belief()
    arena.walk_alice_back()

    tom_rows = arena.scored["tom"]
    base_rows = arena.scored["no_tom"]
    gaps = [
        tom.get(actual, 0.0) - base.get(actual, 0.0)
        for (tom, actual), (base, _) in zip(tom_rows, base_rows)
    ]
    assert max(gaps) > 0.2, "somewhere the two arms disagree sharply"
    assert sum(gaps) > 0, "and the full model is ahead overall"


def test_both_modelling_arms_beat_the_floors(arena):
    arena.stage_false_belief()
    arena.walk_alice_back()
    for floor in ("frequency", "uniform"):
        assert arena.accuracy("tom") > arena.accuracy(floor)
        assert arena.log_loss("tom") < arena.log_loss(floor)


def test_no_advantage_when_there_is_nothing_to_be_wrong_about(arena):
    """The other side of the claim. With no information asymmetry the two arms
    should agree — if ToM won here too, it would be winning for some reason
    other than modelling a different mind."""
    arena.arms = {k: v for k, v in arena.arms.items() if k in ("tom", "no_tom")}
    arena.scored = {name: [] for name in arena.arms}
    actor = BeliefDrivenActor("alice", arena.alice_belief, Goal("ball"))
    for t in range(8):
        arena.tick(alice_action=actor.act(t))
    assert arena.accuracy("tom") == pytest.approx(arena.accuracy("no_tom"))


# -- floors --------------------------------------------------------------


def test_uniform_is_uniform(arena):
    prediction = arena.tick(alice_action=Wait())["uniform"]
    assert len(set(round(p, 9) for p in prediction.values())) == 1


def test_uniform_only_offers_available_actions(arena):
    prediction = arena.tick(alice_action=Wait())["uniform"]
    assert Move(W) not in prediction, "alice is against the west wall"
    assert Wait() in prediction


def test_frequency_leans_towards_habits(arena):
    arm = arena.arms["frequency"]
    for _ in range(6):
        arena.tick(alice_action=Move(S) if arena.env.state.agents["alice"].pos.y < 3 else Move(N))
    prediction = arena.tick(alice_action=Wait())["frequency"]
    moves = sum(p for a, p in prediction.items() if isinstance(a, Move))
    assert moves > prediction.get(Wait(), 0.0), "she has done nothing but move"


def test_frequency_ignores_unwitnessed_actions(arena):
    arm = arena.arms["frequency"]
    arm.record(Move(N), seen=False)
    assert sum(arm.counts.values()) == 0


def test_floors_offer_no_mental_state(arena):
    for name in ("frequency", "uniform"):
        assert arena.arms[name].predicted_belief() is None
        assert arena.arms[name].goal_posterior() == {}
        assert arena.arms[name].most_likely_goal() is None


def test_floors_cope_when_she_is_out_of_sight(arena):
    for action in [Move(E)] * 5:
        arena.tick(alice_action=action)
    for name in ("frequency", "uniform"):
        prediction = arena.arms[name].predict()
        assert sum(prediction.values()) == pytest.approx(1.0)
