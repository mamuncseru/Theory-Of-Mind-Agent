"""Phase 1: the action grammar."""

from tommind.world import (
    ActionResult,
    Close,
    Direction,
    Drop,
    InContainer,
    ItemLocFact,
    Move,
    Open,
    Position,
    Put,
    Take,
    Tell,
    Wait,
    action_label,
)


def test_actions_compare_structurally():
    assert Move(Direction.NORTH) == Move(Direction.NORTH)
    assert Move(Direction.NORTH) != Move(Direction.SOUTH)
    assert Take("ball") != Take("key")
    assert Open("box1") != Close("box1")


def test_actions_are_hashable():
    assert len({Move(Direction.NORTH), Move(Direction.NORTH), Take("ball")}) == 2


def test_tell_carries_a_fact_and_value():
    told = Tell("alice", ItemLocFact("ball"), InContainer("box2"))
    assert told.listener == "alice"
    assert told.describe() == "tell alice: location of ball is in box2"


def test_descriptions_are_human_readable():
    assert Move(Direction.EAST).describe() == "move east"
    assert Put("box1").describe() == "put held item in box1"
    assert Drop().describe() == "drop held item"
    assert Wait().describe() == "wait"


def test_action_labels_group_by_kind():
    assert action_label(Move(Direction.EAST)) == "move"
    assert action_label(Take("ball")) == "take"
    assert action_label(Tell("a", ItemLocFact("b"), Position(0, 0))) == "tell"


def test_action_result_helpers():
    assert ActionResult.success().ok
    failed = ActionResult.failure("no such container")
    assert not failed.ok and failed.reason == "no such container"
