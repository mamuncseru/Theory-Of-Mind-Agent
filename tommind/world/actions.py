"""The action grammar.

Actions are frozen dataclasses, so equality is structural — which is what makes
"did we predict the other agent's next action?" a one-liner in the scorer.

``Tell`` is the action that only makes sense with a theory of mind: you tell
someone a fact because you believe they do not already know it.
"""

from __future__ import annotations

from dataclasses import dataclass

from .types import Direction, FactKey, FactValue, describe_value


@dataclass(frozen=True)
class Move:
    direction: Direction

    def describe(self) -> str:
        return f"move {self.direction.value}"


@dataclass(frozen=True)
class Open:
    container: str

    def describe(self) -> str:
        return f"open {self.container}"


@dataclass(frozen=True)
class Close:
    container: str

    def describe(self) -> str:
        return f"close {self.container}"


@dataclass(frozen=True)
class Take:
    item: str

    def describe(self) -> str:
        return f"take {self.item}"


@dataclass(frozen=True)
class Put:
    """Place the held item into a container at the agent's cell."""

    container: str

    def describe(self) -> str:
        return f"put held item in {self.container}"


@dataclass(frozen=True)
class Drop:
    """Place the held item on the floor at the agent's cell."""

    def describe(self) -> str:
        return "drop held item"


@dataclass(frozen=True)
class Tell:
    """Assert a fact to another agent in the same room."""

    listener: str
    fact: FactKey
    value: FactValue

    def describe(self) -> str:
        return f"tell {self.listener}: {self.fact.describe()} is {describe_value(self.value)}"


@dataclass(frozen=True)
class Wait:
    def describe(self) -> str:
        return "wait"


Action = Move | Open | Close | Take | Put | Drop | Tell | Wait


def action_label(action: Action) -> str:
    """Short canonical label, used for grouping in reports."""
    return type(action).__name__.lower()


@dataclass(frozen=True)
class ActionResult:
    """Outcome of applying an action. Illegal actions are not exceptions — an
    agent reasoning from a false belief will routinely try impossible things
    (opening a box that is not there), and that failure is itself informative."""

    ok: bool
    reason: str = ""

    @staticmethod
    def success() -> "ActionResult":
        return ActionResult(True)

    @staticmethod
    def failure(reason: str) -> "ActionResult":
        return ActionResult(False, reason)
