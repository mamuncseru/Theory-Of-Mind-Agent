"""Scenarios: the situations in which a theory of mind is supposed to pay off.

Every scenario is built by *playing a prologue* rather than by writing beliefs
into agents' heads. Alice walks to the box, opens it, and sees the ball; the
simulator delivers her that observation and her belief updates like anyone
else's. Then she leaves and the ball moves. Her false belief at the moment the
episode proper begins is a consequence of where she was standing, and the same
is true of everything else the agents do or do not know.

This costs a few lines per scenario and is worth every one of them. A suite that
sets `alice.believes(ball, box1)` directly would be testing the ToM model against
a fiction the experimenter invented; this tests it against a mind that was
actually misled.

Two axes span the suite:

* **cooperative vs competitive** — whether predicting the other agent tells you
  how to help them or how to beat them.
* **what the other agent is missing** — nothing (the control), a fact they never
  learned (ignorance), or a fact they learned and which then changed behind their
  back (false belief). Only the third is a true false-belief case, and the
  control matters most: if the ToM arm wins there too, it is winning for some
  reason other than modelling another mind.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

from ..agents import Goal, WorldBelief, empty_belief
from ..tom import TheoryOfMind
from ..world import (
    Action,
    AgentState,
    AtCell,
    Close,
    Container,
    Environment,
    GridMap,
    Held,
    InContainer,
    ItemLocFact,
    Move,
    Open,
    Position,
    Put,
    Take,
    WorldState,
    world_facts,
)

# --------------------------------------------------------------------------
# layouts
# --------------------------------------------------------------------------

TWO_ROOM = """
##########
#AAAA#BBB#
#AAAA+BBB#
#AAAA#BBB#
##########
"""

THREE_ROOM = """
##############
#AAAA#BBBB#CC#
#AAAA+BBBB+CC#
#AAAA#BBBB#CC#
##############
"""

LAYOUTS = {"two_room": TWO_ROOM, "three_room": THREE_ROOM}

#: Where the boxes live in each layout, and a delivery cell well away from them.
FURNITURE = {
    "two_room": {
        "boxes": {"box1": Position(1, 1), "box2": Position(3, 3), "box3": Position(7, 1)},
        "dropoff": Position(7, 3),
        "starts": {"A": Position(2, 2), "B": Position(6, 2)},
    },
    "three_room": {
        "boxes": {"box1": Position(1, 1), "box2": Position(3, 3), "box3": Position(8, 1), "box4": Position(11, 3)},
        "dropoff": Position(12, 1),
        "starts": {"A": Position(2, 2), "B": Position(7, 2)},
    },
}


# --------------------------------------------------------------------------
# a built scenario
# --------------------------------------------------------------------------


@dataclass
class Setup:
    """A scenario built and ready to run: a world, two minds, and a win condition."""

    name: str
    template: str
    mode: str  # "cooperative" | "competitive"
    env: Environment
    ego_id: str
    other_id: str
    ego_goal: Goal
    other_goal: Goal
    goal_space: list[Goal]
    ego_belief: WorldBelief
    other_belief: WorldBelief
    budget: int
    success: Callable[[WorldState], bool]
    condition: str  # "control" | "ignorance" | "false_belief"
    seed: int = 0
    tags: tuple[str, ...] = ()
    #: What the ego had worked out about the partner by the time the episode
    #: opens — the joint history, not a blank slate.
    ego_tom_prior: WorldBelief | None = None
    #: Everything that must be achieved by somebody. One entry for a race; two
    #: for a division-of-labour task, where taking the wrong job means the other
    #: is never done.
    task_goals: list[Goal] = field(default_factory=list)

    @property
    def layout_name(self) -> str:
        return next((tag for tag in self.tags if tag.endswith("room")), "two_room")

    @property
    def container_positions(self) -> dict[str, Position]:
        return {cid: box.pos for cid, box in self.env.state.containers.items()}

    def other_false_beliefs(self) -> dict:
        """Every fact the other agent is currently wrong about. Scorer only."""
        return self.other_belief.divergence(world_facts(self.env.state))

    def other_has_false_belief(self) -> bool:
        """Is the other agent wrong *about the thing this episode turns on*?

        Scoped to the goal item deliberately. Beliefs about where the other agent
        is standing go stale constantly and for uninteresting reasons — anyone
        who leaves the room is instantly "wrong" about their partner's position.
        Counting that as false belief would put nearly every episode in the
        false-belief bucket and wash the contrast out of the report.
        """
        key = ItemLocFact(self.other_goal.item)
        return key in self.other_false_beliefs()

    def __post_init__(self) -> None:
        if not self.task_goals:
            self.task_goals = [self.ego_goal]

    def describe(self) -> str:
        return (
            f"{self.name} [{self.mode}/{self.condition}] "
            f"{self.ego_id} wants {self.ego_goal.describe()}, "
            f"{self.other_id} wants {self.other_goal.describe()}"
        )


# --------------------------------------------------------------------------
# prologue helpers — everything an agent learns, it learns by looking
# --------------------------------------------------------------------------


class _Stage:
    """Scratch space for building a scenario by acting it out."""

    def __init__(self, layout: str, boxes: dict[str, Position], items: dict, agents: dict[str, Position]):
        grid = GridMap.from_ascii(layout)
        state = WorldState(
            grid=grid,
            items=dict(items),
            containers={cid: Container(cid, pos) for cid, pos in boxes.items()},
            agents={aid: AgentState(aid, pos) for aid, pos in agents.items()},
        )
        self.env = Environment(state, turn_order=tuple(sorted(agents)))
        self.beliefs = {aid: empty_belief(aid, state) for aid in agents}
        # The ego's model of the partner is built during the prologue too, not
        # conjured at the starting whistle. Whatever the two of them watched
        # together is common ground by the time the episode opens, and an ego
        # that began with a blank model would spend the first move telling its
        # partner something they had both just seen.
        self.tom = (
            TheoryOfMind("ego", "other", state.grid, {c: b.pos for c, b in state.containers.items()})
            if {"ego", "other"} <= set(agents)
            else None
        )
        self.observe_all()

    def observe_all(self, ego_action: Action | None = None) -> None:
        for aid, belief in self.beliefs.items():
            belief.update(self.env.observe(aid))
        if self.tom is not None:
            self.tom.update(self.beliefs["ego"], self.env.observe("ego"), ego_action=ego_action)

    def do(self, agent: str, action: Action) -> None:
        result = self.env.apply(agent, action)
        if not result.ok:
            raise RuntimeError(f"prologue is not playable: {agent} could not {action.describe()} ({result.reason})")
        self.observe_all(ego_action=action if agent == "ego" else None)

    def goto(self, agent: str, target: Position, limit: int = 60) -> None:
        grid = self.env.state.grid
        for _ in range(limit):
            here = self.env.state.agents[agent].pos
            if here == target:
                return
            direction = grid.step_towards(here, target)
            if direction is None:
                raise RuntimeError(f"prologue is not playable: {agent} cannot reach {target}")
            self.do(agent, Move(direction))
        raise RuntimeError(f"prologue is not playable: {agent} never reached {target}")

    def show(self, agent: str, container: str) -> None:
        """Walk an agent to a box and open it, so it learns what is inside."""
        self.goto(agent, self.env.state.containers[container].pos)
        self.do(agent, Open(container))

    def relocate(self, agent: str, item: str, source: str, target: str, tidy: bool = True) -> None:
        """Move an item between boxes, optionally shutting the lids afterwards.

        ``tidy`` matters more than it looks. Leave the source box gaping and the
        misled agent sees it is empty the moment the room comes into view, the
        false belief evaporates before it can drive any behaviour, and the
        scenario quietly stops testing what it claims to test.
        """
        boxes = self.env.state.containers
        self.goto(agent, boxes[source].pos)
        if not boxes[source].is_open:
            self.do(agent, Open(source))
        self.do(agent, Take(item))
        if tidy:
            self.do(agent, Close(source))
        self.goto(agent, boxes[target].pos)
        if not self.env.state.containers[target].is_open:
            self.do(agent, Open(target))
        self.do(agent, Put(target))
        if tidy:
            self.do(agent, Close(target))


# --------------------------------------------------------------------------
# win conditions
# --------------------------------------------------------------------------


def _delivered(item: str, where: Position) -> Callable[[WorldState], bool]:
    def check(state: WorldState) -> bool:
        return state.items.get(item) == AtCell(where)

    return check


def _held_by(item: str, who: str) -> Callable[[WorldState], bool]:
    def check(state: WorldState) -> bool:
        return state.items.get(item) == Held(who)

    return check


# --------------------------------------------------------------------------
# templates
# --------------------------------------------------------------------------


def _furniture(layout_name: str, rng: random.Random):
    spec = FURNITURE[layout_name]
    boxes = dict(spec["boxes"])
    return LAYOUTS[layout_name], boxes, spec["dropoff"], spec["starts"]


def _pick_boxes(boxes: dict[str, Position], grid_room: str, rng: random.Random) -> tuple[str, str]:
    """Two distinct boxes in the *same* room, so relocation is plausible."""
    grid = GridMap.from_ascii(LAYOUTS[grid_room])
    in_a = [cid for cid, pos in boxes.items() if "A" in grid.rooms_at(pos)]
    rng.shuffle(in_a)
    return in_a[0], in_a[1]


def build(
    template: str,
    seed: int = 0,
    layout_name: str = "two_room",
) -> Setup:
    """Build one scenario instance. ``seed`` varies the incidentals only."""
    if template not in TEMPLATES:
        raise KeyError(f"unknown scenario template {template!r}; have {sorted(TEMPLATES)}")
    rng = random.Random(f"{template}:{seed}:{layout_name}")
    return TEMPLATES[template](rng, seed, layout_name)


# -- cooperative ---------------------------------------------------------


def _coop_common(rng, seed, layout_name, condition):
    """Shared skeleton: ego and other must get ``item`` to the dropoff together."""
    layout, boxes, dropoff, starts = _furniture(layout_name, rng)
    source, target = _pick_boxes(boxes, layout_name, rng)
    item = rng.choice(["ball", "gem", "spanner"])
    decoy = "coin"

    stage = _Stage(
        layout,
        boxes,
        {item: InContainer(source), decoy: InContainer(_other_box(boxes, source, target))},
        {"ego": starts["A"], "other": starts["A"]},
    )

    if condition == "control":
        # Both watch the item go in, and it stays put. Nobody is misinformed.
        stage.show("other", source)
        stage.goto("ego", boxes[source])
    elif condition == "ignorance":
        # The ego looks; the partner never does, and simply has no idea.
        stage.goto("other", starts.get("B", starts["A"]))
        stage.show("ego", source)
    else:  # false_belief
        stage.show("other", source)
        stage.do("other", Close(source))
        stage.goto("other", starts.get("B", starts["A"]))
        stage.relocate("ego", item, source, target)

    # Everyone back to a neutral cell. Without this the mover ends the prologue
    # standing on the box it just used, and the episode is over in two moves —
    # too short to say anything about predicting behaviour.
    stage.goto("ego", starts["A"])
    stage.goto("other", starts.get("B", starts["A"]))

    goal = Goal(item, dropoff=dropoff)
    return Setup(
        name=f"coop_{condition}_{seed}",
        template=f"coop_{condition}",
        mode="cooperative",
        env=stage.env,
        ego_id="ego",
        other_id="other",
        ego_goal=goal,
        other_goal=goal,
        goal_space=[goal, Goal(decoy, dropoff=dropoff)],
        ego_belief=stage.beliefs["ego"],
        other_belief=stage.beliefs["other"],
        ego_tom_prior=stage.tom.model if stage.tom else None,
        budget=40,
        success=_delivered(item, dropoff),
        condition=condition,
        seed=seed,
        tags=("cooperative", condition, layout_name),
    )


def _other_box(boxes: dict[str, Position], *used: str) -> str:
    for cid in boxes:
        if cid not in used:
            return cid
    return next(iter(boxes))


# -- competitive ---------------------------------------------------------


def _comp_common(rng, seed, layout_name, condition):
    """Both agents want the same prize; only one can hold it."""
    layout, boxes, dropoff, starts = _furniture(layout_name, rng)
    source, target = _pick_boxes(boxes, layout_name, rng)
    item = rng.choice(["ball", "gem", "spanner"])
    decoy = "coin"

    stage = _Stage(
        layout,
        boxes,
        {item: InContainer(source), decoy: InContainer(_other_box(boxes, source, target))},
        {"ego": starts["A"], "other": starts["A"]},
    )

    if condition == "control":
        stage.show("other", source)
        stage.goto("ego", boxes[source])
    elif condition == "ignorance":
        stage.goto("other", starts.get("B", starts["A"]))
        stage.show("ego", source)
    else:  # false_belief
        stage.show("other", source)
        stage.do("other", Close(source))
        stage.goto("other", starts.get("B", starts["A"]))
        stage.relocate("ego", item, source, target)

    stage.goto("ego", starts["A"])
    stage.goto("other", starts.get("B", starts["A"]))

    return Setup(
        name=f"comp_{condition}_{seed}",
        template=f"comp_{condition}",
        mode="competitive",
        env=stage.env,
        ego_id="ego",
        other_id="other",
        ego_goal=Goal(item),
        other_goal=Goal(item),
        goal_space=[Goal(item), Goal(decoy)],
        ego_belief=stage.beliefs["ego"],
        other_belief=stage.beliefs["other"],
        ego_tom_prior=stage.tom.model if stage.tom else None,
        budget=40,
        success=_held_by(item, "ego"),
        condition=condition,
        seed=seed,
        tags=("competitive", condition, layout_name),
    )


def _coop_division(rng, seed, layout_name, condition):
    """Two jobs, a shared dropoff, and a budget with no slack in it.

    The ego's item is across the map; the partner's is two steps from where they
    both start. Neither agent can do both jobs and finish in time, so the episode
    turns entirely on the partner going to the right box.

    Under ``false_belief`` it will not. It watched its item go into the far box
    in room C, and while it was away in room A the ego brought the item back and
    hid it in the box practically under their feet. Left alone the partner walks
    the length of the map, opens an empty box, and comes back too late.

    The ego cannot rescue that by doing the job itself — the arithmetic does not
    fit. What it can do is spend its very first action saying where the thing
    actually is; the two of them start on the same cell, so a word costs one
    turn. That is the whole test. Telling somebody something is worth doing
    exactly when you believe they do not already know it, so an agent that models
    its partner as sharing its own knowledge sees nothing worth mentioning and
    watches them go.

    Under ``control`` the partner is correctly informed, there is nothing to say,
    and both arms should simply get on with it — which is the check that the ToM
    arm is winning by modelling a mind and not by being chattier.
    """
    layout = THREE_ROOM
    boxes = {
        "box1": Position(1, 1),    # room A — far west, and where the partner will go
        "box2": Position(3, 3),    # room A
        "box3": Position(8, 1),    # room B — the ego's job, two steps from the depot
        "box4": Position(11, 3),   # room C — far east
        "box5": Position(9, 3),    # room B — where the partner's item really is
    }
    depot = Position(7, 2)          # both start here, and deliver here
    theirs, mine = rng.sample(["ball", "gem", "spanner", "coin"], 2)
    decoy_far, truth, ego_box = "box1", "box5", "box3"

    stage = _Stage(
        layout, boxes,
        {theirs: InContainer(decoy_far if condition == "false_belief" else truth),
         mine: InContainer(ego_box)},
        {"ego": depot, "other": depot},
    )

    # The ego learns where its own item is.
    stage.show("ego", ego_box)
    stage.do("ego", Close(ego_box))
    stage.goto("ego", depot)

    if condition == "false_belief":
        # Both walk out to room A and watch the partner's item go into box1.
        stage.goto("other", boxes[decoy_far])
        stage.goto("ego", boxes[decoy_far])
        stage.do("other", Open(decoy_far))
        stage.do("other", Close(decoy_far))
        # The partner carries on east to room C. Room B is not visible from room
        # C, so when the ego brings the item back and hides it in box5, no
        # observation of that ever reaches the partner.
        stage.goto("other", Position(11, 2))
        stage.relocate("ego", theirs, decoy_far, truth)
    else:
        # Nothing to be wrong about: both watch it go into the box it stays in.
        stage.goto("other", boxes[truth])
        stage.goto("ego", boxes[truth])
        stage.do("other", Open(truth))
        stage.do("other", Close(truth))

    stage.goto("ego", depot)
    stage.goto("other", depot)

    their_goal = Goal(theirs, dropoff=depot)
    my_goal = Goal(mine, dropoff=depot)

    def both_delivered(state: WorldState) -> bool:
        return all(state.items.get(i) == AtCell(depot) for i in (theirs, mine))

    return Setup(
        name=f"coop_division_{condition}_{seed}",
        template=f"coop_division_{condition}",
        mode="cooperative",
        env=stage.env,
        ego_id="ego",
        other_id="other",
        ego_goal=my_goal,
        other_goal=their_goal,
        goal_space=[their_goal, my_goal],
        task_goals=[their_goal, my_goal],
        ego_belief=stage.beliefs["ego"],
        other_belief=stage.beliefs["other"],
        ego_tom_prior=stage.tom.model if stage.tom else None,
        budget=13,
        success=both_delivered,
        condition=condition,
        seed=seed,
        tags=("cooperative", "division", condition, "three_room"),
    )


# A "follow the better-informed rival to the prize" scenario was built here and
# then removed. It could not be made to work, and the reason is a real property
# of this world rather than a tuning failure: sight is room-scoped, so an agent
# tracking a rival loses sight of them at the doorway — which is exactly the
# moment their trajectory stops being generic and starts naming a box. By the
# time the rival is visibly committed they are also nearly there. Reading intent
# to steal a march needs either continuous observation or a much larger arena,
# and a scenario no arm can solve contributes noise rather than signal.


TEMPLATES: dict[str, Callable] = {
    "coop_division_control": lambda rng, s, l: _coop_division(rng, s, l, "control"),
    "coop_division_false_belief": lambda rng, s, l: _coop_division(rng, s, l, "false_belief"),
    "coop_control": lambda rng, s, l: _coop_common(rng, s, l, "control"),
    "coop_ignorance": lambda rng, s, l: _coop_common(rng, s, l, "ignorance"),
    "coop_false_belief": lambda rng, s, l: _coop_common(rng, s, l, "false_belief"),
    "comp_control": lambda rng, s, l: _comp_common(rng, s, l, "control"),
    "comp_ignorance": lambda rng, s, l: _comp_common(rng, s, l, "ignorance"),
    "comp_false_belief": lambda rng, s, l: _comp_common(rng, s, l, "false_belief"),
}


#: Templates that pin their own layout, because their geometry is the point.
TEMPLATE_LAYOUTS: dict[str, tuple[str, ...]] = {
    "coop_division_control": ("three_room",),
    "coop_division_false_belief": ("three_room",),
}


def layouts_for(template: str, available: Sequence[str]) -> tuple[str, ...]:
    return TEMPLATE_LAYOUTS.get(template, tuple(available))


def suite(
    seeds: Iterable[int] = range(8),
    templates: Sequence[str] | None = None,
    layouts: Sequence[str] = ("two_room", "three_room"),
) -> list[Setup]:
    """The full run matrix: every template, on every layout, at every seed."""
    chosen = list(templates) if templates is not None else sorted(TEMPLATES)
    return [
        build(template, seed=seed, layout_name=layout)
        for template in chosen
        for layout in layouts_for(template, layouts)
        for seed in seeds
    ]
