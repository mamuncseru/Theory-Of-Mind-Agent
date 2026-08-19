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
        self.observe_all()

    def observe_all(self) -> None:
        for aid, belief in self.beliefs.items():
            belief.update(self.env.observe(aid))

    def do(self, agent: str, action: Action) -> None:
        result = self.env.apply(agent, action)
        if not result.ok:
            raise RuntimeError(f"prologue is not playable: {agent} could not {action.describe()} ({result.reason})")
        self.observe_all()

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
        budget=40,
        success=_held_by(item, "ego"),
        condition=condition,
        seed=seed,
        tags=("competitive", condition, layout_name),
    )


TEMPLATES: dict[str, Callable] = {
    "coop_control": lambda rng, s, l: _coop_common(rng, s, l, "control"),
    "coop_ignorance": lambda rng, s, l: _coop_common(rng, s, l, "ignorance"),
    "coop_false_belief": lambda rng, s, l: _coop_common(rng, s, l, "false_belief"),
    "comp_control": lambda rng, s, l: _comp_common(rng, s, l, "control"),
    "comp_ignorance": lambda rng, s, l: _comp_common(rng, s, l, "ignorance"),
    "comp_false_belief": lambda rng, s, l: _comp_common(rng, s, l, "false_belief"),
}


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
        for layout in layouts
        for seed in seeds
    ]
