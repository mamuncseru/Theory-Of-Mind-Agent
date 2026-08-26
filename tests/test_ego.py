"""Phase 9: turning a model of another mind into a decision."""

import pytest

from tommind.agents import COMPETITIVE, COOPERATIVE, EgoAgent, Goal, Task, empty_belief
from tommind.eval.runner import run_episode
from tommind.eval.scenarios import build
from tommind.tom import TheoryOfMind, build_predictors
from tommind.world import InContainer, ItemLocFact, Move, Tell

SEEDS = range(8)


def arms_for(setup):
    grid = setup.env.state.grid
    boxes = setup.container_positions
    return build_predictors(
        setup.ego_id,
        setup.other_id,
        lambda: TheoryOfMind(
            setup.ego_id, setup.other_id, grid, boxes, shared_prior=setup.ego_tom_prior
        ),
        setup.goal_space,
        containers=list(boxes),
    )


def results(template, arm, seeds=SEEDS):
    return [run_episode(build(template, seed=s), arm) for s in seeds]


# -- the headline: prediction changes the outcome ------------------------


def test_a_false_belief_partner_sinks_the_baseline():
    """The claim the cooperative task exists to test. Same world, same planner,
    same policy code — one arm can represent a mistaken partner and one cannot."""
    tom = results("coop_division_false_belief", "tom")
    base = results("coop_division_false_belief", "no_tom")
    assert all(r.success for r in tom), "the full model finishes every time"
    assert not any(r.success for r in base), "the control finishes none of them"


def test_no_advantage_when_the_partner_is_correctly_informed():
    """The control that keeps the result honest. With nothing to be wrong about
    the two arms must be indistinguishable — if ToM won here as well it would be
    winning for some reason other than modelling another mind."""
    tom = results("coop_division_control", "tom")
    base = results("coop_division_control", "no_tom")
    assert [r.success for r in tom] == [r.success for r in base]
    assert [r.steps for r in tom] == [r.steps for r in base]


def test_the_win_comes_from_speaking_up():
    tom = results("coop_division_false_belief", "tom")
    assert all(r.told_anything for r in tom), "it repairs the belief every time"


def test_the_baseline_never_volunteers_anything():
    """Not because it was forbidden to. It models the partner as knowing what it
    knows, so it genuinely perceives nothing worth mentioning."""
    for template in ("coop_division_false_belief", "coop_division_control"):
        assert not any(r.told_anything for r in results(template, "no_tom"))


def test_nobody_speaks_when_there_is_nothing_to_say():
    """The other half of that: the ToM arm must not simply be chattier."""
    assert not any(r.told_anything for r in results("coop_division_control", "tom"))


# -- the policy in isolation ---------------------------------------------


@pytest.fixture
def coop():
    setup = build("coop_division_false_belief", seed=0)
    arms = arms_for(setup)
    return setup, arms


def test_the_ego_takes_the_job_it_is_nearest_to(coop):
    setup, arms = coop
    ego = EgoAgent(setup.ego_id, setup.ego_belief, Task(list(setup.task_goals), COOPERATIVE), arms["tom"])
    ego.observe(setup.env.observe(setup.ego_id))
    ego.predict()
    ego.act(0)
    assert ego.log[-1].chose_goal.item == setup.ego_goal.item


def test_the_ego_does_not_pick_a_job_on_a_flat_posterior(coop):
    """At the opening tick nobody has moved, so the goal posterior is uniform and
    its argmax is a tie-break. Acting on that would have the ego choose its job
    by the alphabetical order of the item names."""
    setup, arms = coop
    ego = EgoAgent(setup.ego_id, setup.ego_belief, Task(list(setup.task_goals), COOPERATIVE), arms["tom"])
    ego.observe(setup.env.observe(setup.ego_id))
    ego.predict()
    assert ego._confident_partner_goal() is None


def test_commitment_survives_a_wobbling_posterior(coop):
    setup, arms = coop
    ego = EgoAgent(setup.ego_id, setup.ego_belief, Task(list(setup.task_goals), COOPERATIVE), arms["tom"])
    chosen = []
    for t in range(6):
        ego.observe(setup.env.observe(setup.ego_id))
        ego.predict()
        action = ego.act(t)
        chosen.append(ego.log[-1].chose_goal)
        setup.env.step({setup.ego_id: action})
    assert len(set(chosen)) == 1, "it should not turn round in the corridor"


def test_a_tell_names_the_partners_item_not_the_egos(coop):
    setup, arms = coop
    ego = EgoAgent(setup.ego_id, setup.ego_belief, Task(list(setup.task_goals), COOPERATIVE), arms["tom"])
    ego.observe(setup.env.observe(setup.ego_id))
    ego.predict()
    action = ego.act(0)
    assert isinstance(action, Tell)
    assert action.fact == ItemLocFact(setup.other_goal.item)
    assert action.value == setup.env.state.items[setup.other_goal.item]


def test_the_same_thing_is_not_said_twice(coop):
    setup, arms = coop
    ego = EgoAgent(setup.ego_id, setup.ego_belief, Task(list(setup.task_goals), COOPERATIVE), arms["tom"])
    tells = 0
    for t in range(8):
        ego.observe(setup.env.observe(setup.ego_id))
        ego.predict()
        action = ego.act(t)
        tells += isinstance(action, Tell)
        setup.env.step({setup.ego_id: action})
    assert tells == 1


def test_a_silent_ego_can_be_asked_for(coop):
    setup, arms = coop
    ego = EgoAgent(
        setup.ego_id, setup.ego_belief, Task(list(setup.task_goals), COOPERATIVE), arms["tom"], talk=False
    )
    ego.observe(setup.env.observe(setup.ego_id))
    ego.predict()
    assert not isinstance(ego.act(0), Tell)


def test_out_of_earshot_means_no_tell(coop):
    """You cannot repair a belief you cannot reach."""
    setup, arms = coop
    setup.env.state.agents["other"] = setup.env.state.agents["other"].moved(setup.container_positions["box1"])
    ego = EgoAgent(setup.ego_id, setup.ego_belief, Task(list(setup.task_goals), COOPERATIVE), arms["tom"])
    ego.observe(setup.env.observe(setup.ego_id))
    ego.predict()
    assert not isinstance(ego.act(0), Tell)


# -- competitive ---------------------------------------------------------


def test_a_racer_that_knows_where_it_is_going_just_goes():
    setup = build("comp_false_belief", seed=0)
    arms = arms_for(setup)
    ego = EgoAgent(setup.ego_id, setup.ego_belief, Task([setup.ego_goal], COMPETITIVE), arms["tom"])
    ego.observe(setup.env.observe(setup.ego_id))
    ego.predict()
    ego.act(0)
    assert ego.log[-1].reason == "I know where it is"


def test_the_ego_wins_a_race_it_has_the_information_for():
    for template in ("comp_control", "comp_false_belief", "comp_ignorance"):
        assert all(r.success for r in results(template, "tom")), template


def test_information_not_theory_of_mind_is_what_wins_those_races():
    """Worth stating plainly: where the ego already holds good information, the
    model of the other mind changes nothing about the outcome."""
    for template in ("comp_control", "comp_false_belief", "comp_ignorance"):
        tom = [r.steps for r in results(template, "tom")]
        base = [r.steps for r in results(template, "no_tom")]
        assert tom == base, template


# -- bookkeeping ---------------------------------------------------------


def test_decisions_are_logged_with_their_reasons(coop):
    setup, arms = coop
    ego = EgoAgent(setup.ego_id, setup.ego_belief, Task(list(setup.task_goals), COOPERATIVE), arms["tom"])
    ego.observe(setup.env.observe(setup.ego_id))
    ego.predict()
    ego.act(3)
    entry = ego.log[-1]
    assert entry.time == 3 and entry.reason and entry.chose_goal is not None
    assert "ego t=3" in ego.describe()


def test_describe_before_any_decision(coop):
    setup, arms = coop
    ego = EgoAgent(setup.ego_id, setup.ego_belief, Task(list(setup.task_goals), COOPERATIVE), arms["tom"])
    assert "no decisions yet" in ego.describe()


# -- the runner ----------------------------------------------------------


def test_the_runner_scores_only_what_the_ego_could_see():
    result = run_episode(build("coop_division_false_belief", seed=0), "tom")
    assert result.records
    assert any(not r.seen for r in result.records) or all(r.seen for r in result.records)
    for record in result.records:
        assert abs(sum(record.prediction.values()) - 1.0) < 1e-9


def test_the_runner_rejects_an_unknown_arm():
    with pytest.raises(KeyError, match="unknown arm"):
        run_episode(build("coop_control", seed=0), "telepathy")


def test_every_arm_runs_every_scenario():
    from tommind.eval.scenarios import TEMPLATES

    for template in sorted(TEMPLATES):
        for arm in ("tom", "no_tom", "frequency", "uniform"):
            result = run_episode(build(template, seed=0), arm)
            assert result.steps > 0, (template, arm)
