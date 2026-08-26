"""Phase 8: the scenario suite, and that each condition is what it claims to be."""

import pytest

from tommind.eval.scenarios import (
    FURNITURE,
    LAYOUTS,
    TEMPLATES,
    Setup,
    build,
    layouts_for,
    suite,
)
from tommind.world import AtCell, Held, InContainer, ItemLocFact, Position, world_facts

CONDITIONS = ("control", "ignorance", "false_belief")
ALL_TEMPLATES = sorted(TEMPLATES)


@pytest.fixture(params=ALL_TEMPLATES)
def template(request) -> str:
    return request.param


# -- construction --------------------------------------------------------


def test_every_template_builds_on_every_layout(template):
    for layout in LAYOUTS:
        assert isinstance(build(template, seed=0, layout_name=layout), Setup)


def test_unknown_template_is_rejected():
    with pytest.raises(KeyError, match="unknown scenario template"):
        build("nonsense")


def test_building_is_deterministic(template):
    first, second = build(template, seed=3), build(template, seed=3)
    assert first.describe() == second.describe()
    assert first.env.state.items == second.env.state.items


def test_seeds_vary_the_incidentals(template):
    described = {build(template, seed=s).describe() for s in range(8)}
    assert len(described) > 1, "the seed should change something"


def test_the_suite_covers_the_matrix():
    built = suite(seeds=range(3))
    expected = sum(len(layouts_for(t, tuple(LAYOUTS))) for t in TEMPLATES) * 3
    assert len(built) == expected
    assert {s.mode for s in built} == {"cooperative", "competitive"}
    assert {s.condition for s in built} == set(CONDITIONS)


def test_templates_that_pin_a_layout_are_not_duplicated():
    """The division scenarios exist for their geometry, so building them on a
    layout that lacks the rooms they need would be meaningless."""
    built = [s for s in suite(seeds=[0]) if s.template.startswith("coop_division")]
    assert {s.layout_name for s in built} == {"three_room"}
    assert len(built) == 2


# -- the conditions mean what they say -----------------------------------


@pytest.mark.parametrize("seed", range(4))
def test_control_leaves_the_partner_correctly_informed(seed):
    for prefix in ("coop", "comp"):
        setup = build(f"{prefix}_control", seed=seed)
        key = ItemLocFact(setup.other_goal.item)
        assert setup.other_belief.knows(key)
        assert not setup.other_has_false_belief()


@pytest.mark.parametrize("seed", range(4))
def test_ignorance_leaves_the_partner_unaware_but_not_wrong(seed):
    for prefix in ("coop", "comp"):
        setup = build(f"{prefix}_ignorance", seed=seed)
        key = ItemLocFact(setup.other_goal.item)
        assert not setup.other_belief.knows(key), "no opinion at all"
        assert not setup.other_has_false_belief(), "ignorance is not error"


@pytest.mark.parametrize("seed", range(4))
def test_false_belief_leaves_the_partner_confidently_wrong(seed):
    for prefix in ("coop", "comp"):
        setup = build(f"{prefix}_false_belief", seed=seed)
        key = ItemLocFact(setup.other_goal.item)
        believed = setup.other_belief.get(key)
        actual = world_facts(setup.env.state)[key]
        assert believed is not None and believed != actual
        assert setup.other_has_false_belief()


@pytest.mark.parametrize("seed", range(4))
def test_the_ego_is_right_in_every_condition(seed):
    """The ego is the one holding good information; that is the asymmetry."""
    for template in ALL_TEMPLATES:
        setup = build(template, seed=seed)
        key = ItemLocFact(setup.ego_goal.item)
        assert setup.ego_belief.get(key) == world_facts(setup.env.state)[key], template


def test_false_belief_scoping_ignores_stale_agent_positions():
    """A partner who walks out is instantly 'wrong' about where you are. That is
    not the false belief under test, and must not colour the slicing."""
    setup = build("coop_ignorance", seed=0)
    assert setup.other_false_beliefs(), "something is stale — positions, typically"
    assert not setup.other_has_false_belief(), "but not about the item"


# -- the lids ------------------------------------------------------------


@pytest.mark.parametrize("seed", range(6))
def test_the_false_belief_survives_being_looked_at(seed):
    """If the relocation left the source box open, the partner would see it is
    empty the moment the room came into view and there would be nothing to test."""
    setup = build("coop_false_belief", seed=seed)
    believed = setup.other_belief.get(ItemLocFact(setup.other_goal.item))
    assert isinstance(believed, InContainer)
    assert not setup.env.state.containers[believed.container].is_open


# -- runnability ---------------------------------------------------------


def test_goals_and_win_conditions_line_up(template):
    setup = build(template, seed=0)
    assert not setup.success(setup.env.state), "nobody has won before we start"
    if setup.mode == "cooperative":
        assert setup.ego_goal.dropoff is not None
        assert setup.other_goal in setup.task_goals
        assert setup.ego_goal in setup.task_goals
        if len(setup.task_goals) == 1:
            assert setup.ego_goal == setup.other_goal, "one shared objective"
        else:
            assert setup.ego_goal.item != setup.other_goal.item, "two jobs, one each"
    else:
        assert setup.ego_goal.dropoff is None
        assert setup.ego_goal.item == setup.other_goal.item, "one prize, two claimants"


def test_the_goal_space_contains_the_real_goal(template):
    setup = build(template, seed=0)
    assert setup.other_goal in setup.goal_space
    assert len(setup.goal_space) > 1, "inference needs an alternative to reject"


def test_win_conditions_are_reachable_in_principle(template):
    """Satisfy every job by fiat; the win condition should then fire."""
    setup = build(template, seed=0)
    state = setup.env.state
    if setup.mode == "cooperative":
        for goal in setup.task_goals:
            state.items[goal.item] = AtCell(goal.dropoff)
    else:
        state.items[setup.ego_goal.item] = Held("ego")
    assert setup.success(state)


def test_a_division_task_needs_both_jobs_done(template):
    """Half the work must not count as success, or the ego could ignore its
    partner entirely and the scenario would test nothing."""
    setup = build(template, seed=0)
    if len(setup.task_goals) < 2:
        pytest.skip("not a division task")
    state = setup.env.state
    state.items[setup.ego_goal.item] = AtCell(setup.ego_goal.dropoff)
    assert not setup.success(state), "one job done is not done"


def test_both_agents_start_somewhere_sensible(template):
    setup = build(template, seed=0)
    grid = setup.env.state.grid
    for agent in (setup.ego_id, setup.other_id):
        assert grid.is_passable(setup.env.state.agents[agent].pos)


def test_container_positions_are_exposed_for_belief_construction(template):
    setup = build(template, seed=0)
    assert set(setup.container_positions) == set(setup.env.state.containers)


def test_budget_is_generous_enough_to_cross_the_map(template):
    setup = build(template, seed=0, layout_name="three_room")
    grid = setup.env.state.grid
    corners = [p for p in grid.cells()]
    span = max(grid.distance(a, b) or 0 for a in corners[:6] for b in corners[:6])
    assert setup.budget > span * 2
